"""Medium convolutional network for Go move prediction (chapter 7).

PyTorch port of the book's Keras original. See small.py for the padding
convention; the board size is preserved through every layer.

    model = nn.Sequential(*medium.layers(shape), nn.Linear(512, num_classes))
"""

import torch.nn as nn


def layers(input_shape):
    """input_shape is (planes, height, width), channels-first."""
    num_planes, height, width = input_shape
    return [
        nn.Conv2d(num_planes, 64, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * height * width, 512), nn.ReLU(),
    ]
