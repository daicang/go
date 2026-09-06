"""Large convolutional network for Go move prediction (chapter 7).

PyTorch port of the book's Keras original. See small.py for the padding
convention; the board size is preserved through every layer.

This is the architecture behind the pretrained `agents/betago.hdf5`, whose
stored model_config is exactly these seven convolutions (64, 64, 64, 48, 48,
32, 32) plus Dense(1024) and a Dense(361) softmax head. That makes it the one
network whose port can be checked numerically against real trained weights.

    model = nn.Sequential(*large.layers(shape), nn.Linear(1024, num_classes))
"""

import torch.nn as nn


def layers(input_shape):
    """input_shape is (planes, height, width), channels-first."""
    num_planes, height, width = input_shape
    return [
        nn.Conv2d(num_planes, 64, kernel_size=7, padding=3), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(64, 48, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(48, 48, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(48, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=5, padding=2), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * height * width, 1024), nn.ReLU(),
    ]
