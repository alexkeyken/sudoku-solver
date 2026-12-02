#!/usr/bin/env python3
"""
Solve the sudoku in an image following:
find the grid outline -> warp it to a square -> cut out the digit cells ->
classify each cell with the trained DigitCNN (0 = blank, 1-9) -> solve -> print
(and optionally draw the solution onto the image).

Usage:
    python solve_sudoku_image.py path/to/sudoku.png
    python solve_sudoku_image.py sudoku.png --output solved.png
    python solve_sudoku_image.py sudoku.png --logdir logs    # save every step

Requires: opencv-python, numpy, torch, and a CNN checkpoint
from digit_recognition_CNN.ipynb.

02/12/26 - Written by Alex Keyken with Claude Code review.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# before importing torch
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
import torch
from torch import nn

# ------------- #
# Configuration #
# ------------- #

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "123_15_digitCNN.pt"

# Sudoku Board Settings
BOX = 3                     # box side length
GRID = BOX * BOX            # 9x9 board

# Resolution Settings
CELL_PIX = 100              # pixels per cell in warped image
CNN_PIX = 28                # CNN input size

# Grid Detection Settings
MAX_DETECT_SIDE = 1000      # max img size for grid detection (smaller images reduce runtime)
ADAPTIVE_THRESH_N = 11      # neighbour pixels contributing to the adaptive threshold
MIN_AREA_FRAC = 0.10        # ignore contours smaller than this fraction of the image
CELL_MARGIN = 0.10          # fraction trimmed from each cell side to remove most grid lines
LOW_CONFIDENCE = 0.90       # cells the CNN is less sure about than this get reported

class SudokuError(Exception):
    """A user-side problem (bad image, missing model, unreadable grid)."""

def save_debug(logdir: Path | None, name: str, image: np.ndarray) -> None:
    if logdir is not None:
        logdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(logdir / f"{name}.png"), image)

# --------------------------------- #
# Grid Detection and Cell Retrieval #
# --------------------------------- #

def sort_corners(vertices: np.ndarray) -> np.ndarray:
    """Return a clockwise-sorted list of box vertices starting from the top left corner."""
    vertices = vertices.reshape(4, 2)
    s = vertices.sum(axis=1)
    diff = np.diff(vertices, axis=1)

    top_left = vertices[np.argmin(s)]
    bottom_right = vertices[np.argmax(s)]
    top_right = vertices[np.argmin(diff)]
    bottom_left = vertices[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)

def find_grid_corners(image: np.ndarray, logdir: Path | None = None) -> np.ndarray:
    """Find the corners (in original-image pixels) of the largest convex quadrilateral outline."""
    
    # resize image to max setting to speed up processing
    h, w = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image

    # img processing then apply adaptive threshold to turn pixels black or white for cleaner contours
    gray_img = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred_img = cv2.GaussianBlur(gray_img, (7, 7), 0)
    thresh_img = cv2.adaptiveThreshold(blurred_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, ADAPTIVE_THRESH_N, 2)
    save_debug(logdir, "01_threshold", thresh_img)

    # find largest outer contour
    contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = MIN_AREA_FRAC * small.shape[0] * small.shape[1]
    largest_quad, largest_area = None, 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area <= largest_area:
            continue
        perimeter = cv2.arcLength(cnt, True)

        # test range of polygon-approximation tolerances for tightest tolerance that gives a 4-sided shape
        approx_epsilons = (0.02, 0.03, 0.05, 0.08, 0.10)
        for epsilon in approx_epsilons:
            approx = cv2.approxPolyDP(cnt, epsilon * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                largest_quad, largest_area = approx, area
                break

    if largest_quad is None:
        raise SudokuError("Could not find a sudoku grid outline in the image."
                          "(check that the whole grid is visible with a clear border)")

    # convert to original-image coordinates
    corners = (sort_corners(largest_quad) / scale).astype(np.float32)

    if logdir is not None:
        contour_img = image.copy()
        # max arg scales line thickness within [2, img_size//200] for contour visibility
        cv2.polylines(contour_img, [corners.astype(np.int32)], True, (0, 0, 255), max(2, max(h, w) // 200))
        save_debug(logdir, "02_detected_grid", contour_img)

    return corners

def warp_grid(image: np.ndarray, corners: np.ndarray,
              logdir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Warp the quadrilateral to a square. Returns (warped image, original-to-warped transform)."""
    pix_per_side = GRID * CELL_PIX
    target = np.array([
                    [0, 0],
                    [pix_per_side - 1, 0],
                    [pix_per_side - 1, pix_per_side - 1],
                    [0, pix_per_side - 1]
                    ], dtype=np.float32)
    
    transform = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(image, transform, (pix_per_side, pix_per_side))
    save_debug(logdir, "03_warped_grid", warped)

    return warped, transform

def extract_cells(warped: np.ndarray, logdir: Path | None = None) -> np.ndarray:
    """
    Return uint8 array (81, 28, 28), row by row, one grayscale image per cell.
    Process image cells to look like the CNN training images.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    margin = int(CELL_PIX * CELL_MARGIN)

    # store cropped and resized cells in flattened arr
    cells = np.empty((GRID * GRID, CNN_PIX, CNN_PIX), dtype=np.uint8)
    for row in range(GRID):
        for col in range(GRID):
            # find top-left corner to crop
            y1, x1 = row * CELL_PIX + margin, col * CELL_PIX + margin
            cell = gray[y1:y1 + CELL_PIX - 2 * margin, x1:x1 + CELL_PIX - 2 * margin]
            cells[row * GRID + col] = cv2.resize(cell, (CNN_PIX, CNN_PIX), interpolation=cv2.INTER_AREA)

    if logdir is not None:
        # convert flattened arr to grid of [(cells_row, pixels), (cells_col, pixels)]
        montage = cells.reshape(GRID, GRID, CNN_PIX, CNN_PIX).transpose(0, 2, 1, 3)
        save_debug(logdir, "04_cnn_input", montage.reshape(GRID * CNN_PIX, GRID * CNN_PIX))
    
    return cells

# -------------------- #
# Digit Classification #
# -------------------- #

def to_tensor(images: np.ndarray) -> torch.Tensor:
    """Convert uint8 (N, H, W) to a normalised float tensor (N, 1, H, W)."""
    x = torch.from_numpy(images).float().div(255.0)

    return (2 * x - 1).unsqueeze(1)

class DigitCNN(nn.Module):
    """
    Identical to the model in digit_recognition_CNN.ipynb (needed to load the weights).
    Model consists of two convolutional layers and a small classifier.
    """
    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

def pick_device() -> torch.device:
    """Set device to move model and data to as GPU if available, CPU otherwise."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    
    return torch.device("cpu")

def load_model(path: Path, device: torch.device) -> DigitCNN:
    """Load a model checkpoint."""
    if not path.is_file():
        raise SudokuError(f"Model checkpoint not found at {path}\n"
                          "Train it with digit_recognition_CNN.ipynb or pass --model PATH.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = DigitCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model

@torch.no_grad()
def classify(model: DigitCNN, cells: np.ndarray,
              device: torch.device) -> tuple[list[list[int]], np.ndarray]:
    """Classify the cells. Return (9x9 board of labels with 0 = blank, 9x9 confidences)."""
    probabilities = torch.softmax(model(to_tensor(cells).to(device)), dim=1)
    confidence, label = probabilities.max(dim=1)
    board_labels = label.cpu().numpy().reshape(GRID, GRID).tolist() # GPU tensor to CPU tensor to numpy
    board_confidences = confidence.cpu().numpy().reshape(GRID, GRID)

    return board_labels, board_confidences

# ------------ #
# Solve Sudoku #
# ------------ #

def print_board(board: list[list[int]]) -> None:
    """Visualise board with box divider lines."""
    for i, row in enumerate(board):
        if i % BOX == 0 and i != 0:
            print("- " * (GRID + BOX - 1))
        print(" ".join(("| " if j % BOX == 0 and j != 0 else "") + (str(d) if d else ".")
                       for j, d in enumerate(row)))

def get_box_digits(board: list[list[int]], cell: tuple[int, int]) -> list[int]:
    """Retrieves a list containing all digits inside the box that the cell belongs to."""
    row, col = cell
    r_offset, c_offset = row - row % BOX, col - col % BOX
    box_digits = [board[r][c] for r in range(r_offset, r_offset + BOX) for c in range(c_offset, c_offset + BOX)]
    
    return box_digits

def compute_cell_candidates(board: list[list[int]], cell: tuple[int, int]) -> list[int]:
    """Computes candidates (digits that would break rules) for a cell."""
    row, col = cell
    cell_candidates = set([x for x in range(1, GRID+1)])
    cell_candidates -= set(board[row])
    cell_candidates -= set([board[row_i][col] for row_i in range(len(board))])
    cell_candidates -= set(get_box_digits(board, cell))

    return list(cell_candidates)

def compute_board_candidates(board: list[list[int]]) -> dict[tuple[int, int], list[int]]:
    """
    Creates a dictionary containing a list of candidates per cell on the board.
    Indexed by the cell coordinates such that: dict[(row,col)] = [list of digits].
    """
    return {(r, c): compute_cell_candidates(board, (r, c))
            for r in range(GRID) for c in range(GRID) if board[r][c] == 0}

def fill_singletons(board: list[list[int]]) -> None:
    """Fill cells that have exactly one candidate, repeating until nothing changes."""
    made_changes = True
    while made_changes:
        made_changes = False
        for cell, candidates in compute_board_candidates(board).items():
            if len(candidates) == 1:
                # the board changed during this sweep, so re-check the candidate is still legal
                if candidates[0] not in compute_cell_candidates(board, cell):
                    continue
                board[cell[0]][cell[1]] = candidates[0]
                made_changes = True

def check_solved_board(board: list[list[int]]) -> bool:
    """Check board for repeated digits within each row, column and box."""
    for row in board:
        row = [d for d in row if d != 0]
        if len(row) != len(set(row)):
            return False
        
    transposed_board = list(map(list, zip( * board)))
    for col in transposed_board:
        col = [d for d in col if d != 0]
        if len(col) != len(set(col)):
            return False

    for r in range(0, GRID, BOX):
        for c in range(0, GRID, BOX):
            box = get_box_digits(board, (r, c))
            box = [d for d in box if d != 0]
            if len(box) != len(set(box)):
                return False
                
    return True

def find_conflicts(board: list[list[int]]) -> list[str]:
    """Describe digits repeated within a row, column or box."""
    units = []
    for i in range(GRID):
        units.append((f"row {i + 1}", board[i]))
        units.append((f"column {i + 1}", [board[r][i] for r in range(GRID)]))
    for r in range(0, GRID, BOX):
        for c in range(0, GRID, BOX):
            units.append((f"box at row {r + 1}, column {c + 1}", get_box_digits(board, (r, c))))
    
    conflicts = []
    for name, digits in units:
        filled = [d for d in digits if d != 0]
        repeated = sorted({d for d in filled if filled.count(d) > 1})
        if repeated:
            conflicts.append(f"{name}: repeated {repeated}")
    return conflicts

def solve(board: list[list[int]]) -> bool:
    """Solve in place: fill single candidate cells, otherwise guess on the most constrained cell."""
    fill_singletons(board)

    # check filled board
    candidates = compute_board_candidates(board)
    if not candidates:
        return check_solved_board(board)

    # find most constrained cell then fill with guess and continue
    row, col = min(candidates, key=lambda cell: len(candidates[cell]))
    for digit in candidates[(row, col)]:
        trial = [r[:] for r in board]
        trial[row][col] = digit

        if solve(trial):
            board[:] = trial
            return True

    return False

def draw_solution(image: np.ndarray, transform: np.ndarray,
                  unsolved: list[list[int]], solved: list[list[int]]) -> np.ndarray:
    """Write the filled-in digits into the blank cells of the original photo."""
    font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4

    mask = np.zeros((GRID * CELL_PIX, GRID * CELL_PIX), dtype=np.uint8)
    for r in range(GRID):
        for c in range(GRID):
            if unsolved[r][c] == 0:
                text = str(solved[r][c])
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                x, y = c * CELL_PIX + (CELL_PIX - tw) // 2, r * CELL_PIX + (CELL_PIX + th) // 2
                cv2.putText(mask, text, (x, y), font, font_scale, 255, thickness, cv2.LINE_AA)

    h, w = image.shape[:2]
    # transform maps photo -> warped grid
    alpha = cv2.warpPerspective(mask, transform, (w, h),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    alpha = (alpha.astype(np.float32) / 255.0)[..., None] # prepare mask for color image
    ink = np.array((0, 140, 0), dtype=np.float32)  # dark green
    filled_img = (image * (1 - alpha) + ink * alpha).astype(np.uint8)

    return filled_img

# ------------ #
# Command Line #
# ------------ #

def run(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image))
    if image is None:
        raise SudokuError(f"Could not read an image from {args.image}.")

    # extract cells from grid in image
    corners = find_grid_corners(image, args.logdir)
    warped, transform = warp_grid(image, corners, args.logdir)
    cells = extract_cells(warped, args.logdir)

    # classify cells using CNN
    device = pick_device()
    model = load_model(args.model, device)
    unsolved, confidence = classify(model, cells, device)
    print("Recognised board:")
    print_board(unsolved)

    # handle digits that the CNN is unsure of
    unsure = [(r, c) for r in range(GRID) for c in range(GRID) if confidence[r, c] < LOW_CONFIDENCE]
    if unsure:
        listing = ", ".join(f"(row {r + 1}, col {c + 1}) read as {unsolved[r][c] or 'blank'} "
                            f"[{confidence[r, c]:.0%}]" for r, c in unsure)
        print(f"\nLow-confidence cells, worth checking: {listing}")

    # handle unsolvable sudokus
    conflicts = find_conflicts(unsolved)
    if conflicts:
        raise SudokuError("The recognised board breaks the sudoku rules. "
                          "At least one digit was misread:\n  " + "\n  ".join(conflicts))

    # solve sudoku
    solved = [row[:] for row in unsolved]
    start = time.perf_counter()
    is_solved = solve(solved)
    elapsed = time.perf_counter() - start
    if not is_solved:
        raise SudokuError("No solution exists for the recognised board, "
                        "so at least one digit was misread.")

    # visualise result
    print(f"\nSolved in {elapsed:.3f}s:")
    print_board(solved)
    if args.output:
        cv2.imwrite(str(args.output), draw_solution(image, transform, unsolved, solved))
        print(f"\nSaved annotated image to {args.output}")
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Solve the sudoku in an image.")
    parser.add_argument("image", type=Path,
                        help="path to a photo/screenshot containing a sudoku grid")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"trained CNN checkpoint (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", type=Path,
                        help="save the photo with the solution written into the blank cells")
    parser.add_argument("--logdir", type=Path,
                        help="save the intermediate processing images to this directory")
    
    try:
        return run(parser.parse_args(argv))
    except SudokuError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())