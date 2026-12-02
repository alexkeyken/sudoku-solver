### PROJECT UNDER CONSTRUCTION ###

# SUDOKU IMAGE SOLVER

A travel project that resulted in a sudoku image solver involving a CNN for digit recognition.

## Usage:

Please ensure the page containing the sudoku grid is straight with a singular grid in upright orientation. Poor image quality will affect digit cropping and therefore digit recognition. To solve, run:

    ```
    python solve_sudoku_image.py path/to/sudoku.png
    python solve_sudoku_image.py sudoku.png --output solved.png
    python solve_sudoku_image.py sudoku.png --debug-dir logs # save each step
    ```

## Requirements:

Scripts use `opencv-python`, `numpy` and `torch`.
A pre-trained CNN has been provided in the _models_ dir. To learn how I trained the CNN and generated the training and validation datasets, see _digit_dataset_generator.ipynb_ and _digit_recognition_CNN.ipynb_.

## Method:

Find the grid outline -> warp it to a square -> cut out the 81 cells -> classify each cell with the CNN (0 = blank, 1-9) -> solve -> print (and optionally draw the solution onto the photo).

## Limitations:

Upright grids, CNN has 97% accuracy,

### To do list:

1. Write solve_sudoku_image.py
2. Finish limitations section in readme