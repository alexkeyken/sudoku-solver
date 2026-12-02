# SUDOKU IMAGE SOLVER

A travel project that resulted in a sudoku image solver involving a CNN for digit recognition. The script steps include: find the grid outline in image, warp it to a square, cut out the 81 digit cells, classify each cell with the CNN (0 = blank, 1-9), solve the sudoku and print solution (or optionally draw the solution onto the image).

## Usage:

```
python solve_sudoku_image.py path/to/sudoku.png
python solve_sudoku_image.py sudoku.png --output solved.png
python solve_sudoku_image.py sudoku.png --debug-dir logs # save each step
```

[!CAUTION]
Please ensure the page containing the sudoku grid is straight with a singular grid in upright orientation. Poor image quality will affect digit cropping and therefore digit recognition.

## Requirements:

Scripts use `opencv-python`, `numpy` and `torch`.
A pre-trained CNN has been provided in the _models_ dir. To learn how I trained the CNN and generated the training and validation datasets, see _digit_dataset_generator.ipynb_ and _digit_recognition_CNN.ipynb_.

## Limitations:

The grid extraction algorithm assumes upright, straight grids with a clear background and fails otherwise. Furthermore, the 15 cycle CNN has 97% accuracy on the validation set and likely performs worse on real images (remains to be tested with a large enough sample).