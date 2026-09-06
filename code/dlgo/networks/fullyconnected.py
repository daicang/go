"""Dense-only network, no convolutions (chapter 7 baseline).

PyTorch port of the book's Keras original. Both frameworks apply a dense layer
to the *last* axis of a multi-dimensional input, so the first two layers here
transform the width axis of each (planes, height, width) board in place,
leaving the plane and row axes untouched until the flatten.

    model = nn.Sequential(*fullyconnected.layers(shape),
                          nn.Linear(128, num_classes))
"""

import torch.nn as nn


def layers(input_shape):
    """input_shape is (planes, height, width), channels-first."""
    num_planes, height, width = input_shape
    return [
        nn.Linear(width, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(num_planes * height * 128, 128), nn.ReLU(),
    ]
