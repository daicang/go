"""Small convolutional network for Go move prediction (chapter 7).

PyTorch port of the book's Keras original. Each Keras ZeroPadding2D + Conv2D
pair folds into a single nn.Conv2d with `padding=`, since PyTorch pads inside
the convolution. The padding is sized to preserve the board: a 19x19 input
stays 19x19 through every layer, so no edge or corner point is ever dropped.

`layers()` returns the feature extractor only, exactly as the Keras version
did. Callers append their own classification head:

    model = nn.Sequential(*small.layers(shape), nn.Linear(512, num_classes))
"""

import torch.nn as nn


def layers(input_shape):
    """input_shape is (planes, height, width), channels-first."""
    num_planes, height, width = input_shape
    return [
        nn.Conv2d(num_planes, 48, kernel_size=7, padding=3), nn.ReLU(),
        nn.Conv2d(48, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * height * width, 512), nn.ReLU(),
    ]
