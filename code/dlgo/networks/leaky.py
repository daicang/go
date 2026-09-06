"""Large network with leaky ReLU activations (chapter 7).

PyTorch port of the book's Keras original. Same shape as large.py, with
LeakyReLU in place of ReLU.

Note the explicit negative_slope: Keras' LeakyReLU defaults to alpha=0.3,
while PyTorch's nn.LeakyReLU defaults to 0.01. Leaving it unset would silently
give a thirtyfold weaker leak than the book's network.

    model = nn.Sequential(*leaky.layers(shape), nn.Linear(1024, num_classes))
"""

import torch.nn as nn

LEAK = 0.3  # Keras LeakyReLU default alpha.


def layers(input_shape):
    """input_shape is (planes, height, width), channels-first."""
    num_planes, height, width = input_shape
    return [
        nn.Conv2d(num_planes, 64, kernel_size=7, padding=3), nn.LeakyReLU(LEAK),
        nn.Conv2d(64, 64, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Conv2d(64, 64, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Conv2d(64, 48, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Conv2d(48, 48, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Conv2d(48, 32, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Conv2d(32, 32, kernel_size=5, padding=2), nn.LeakyReLU(LEAK),
        nn.Flatten(),
        nn.Linear(32 * height * width, 1024), nn.LeakyReLU(LEAK),
    ]
