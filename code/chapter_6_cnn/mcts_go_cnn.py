"""Chapter 6: the improved convolutional network for Go move prediction.

PyTorch port of the book's Keras original, which this file replaces. This is
the model that fixes the flaws in mcts_go_cnn_simple.py -- ReLU instead of
sigmoid, softmax with cross-entropy instead of sigmoid with mean-squared error,
plus max-pooling and dropout for regularization.

Deviations from the Keras original, all forced by the framework:

  * Input is reshaped to NCHW (samples, 1, 9, 9) rather than Keras' NHWC
    (samples, 9, 9, 1), and cast to float32 -- nn.Conv2d rejects float64.
  * The network emits raw logits; the softmax lives inside the loss function.
    See build_model() for why.
  * Data files are resolved relative to this file, so the script runs from any
    working directory. The original required being run from chapter_6_cnn/.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BOARD_SIZE = 9
TRAIN_SAMPLES = 10000
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.01
DROPOUT_RATE = 0.6

DATA_DIR = Path(__file__).resolve().parent.parent / 'generated_games'


def pick_device():
    """Prefer Apple GPU, then CUDA, else CPU.

    `mps` is Metal Performance Shaders -- the integrated **GPU**. Apple's Neural
    Engine is not reachable from PyTorch at all; it is a Core ML-only target.
    Measured on this workload, mps runs ~4.6x faster than cpu, so long as the
    data lives on the device too (see main()).
    """
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


DEVICE = pick_device()


def load_data(name='200'):
    """Load encoded boards and one-hot next-move labels.

    Features are (samples, 9, 9) in the `oneplane` encoding: +1 for a stone of
    the player to move, -1 for an opponent stone, 0 for empty. Labels are
    (samples, 81) one-hot over board points.
    """
    x = np.load(DATA_DIR / f'features-{name}.npy').astype('float32')
    y = np.load(DATA_DIR / f'labels-{name}.npy').astype('float32')
    x = x.reshape(x.shape[0], 1, BOARD_SIZE, BOARD_SIZE)
    return torch.from_numpy(x), torch.from_numpy(y)


class GoCNN(nn.Module):
    """Conv(32) -> Conv(64) -> MaxPool -> Dense(128) -> Dense(81) -> softmax.

    Shapes: 9x9 -> 7x7 -> 5x5 -> pool -> 2x2, so 64 * 2 * 2 = 256 features
    reach the first dense layer. The pooling is what makes this model nearly
    four times smaller than the sigmoid version despite being more capable.

    Softmax is the final step, as in the book -- but it must not be applied
    twice. nn.CrossEntropyLoss folds log-softmax into itself for numerical
    stability, so training reads the pre-softmax scores through logits() while
    everything else calls the module normally and gets probabilities.

    Note nn.Dropout, not nn.Dropout2d: Keras' Dropout zeroes individual
    activations even after a convolution, whereas Dropout2d would zero entire
    feature maps.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3), nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(DROPOUT_RATE),
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 128), nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, BOARD_SIZE * BOARD_SIZE),
        )

    def logits(self, x):
        """Raw scores, before softmax. For nn.CrossEntropyLoss only."""
        return self.layers(x)

    def forward(self, x):
        """Move probabilities over the 81 board points."""
        return torch.softmax(self.logits(x), dim=1)


def build_model():
    return GoCNN()


def accuracy(scores, targets):
    """Categorical accuracy: does the top-scoring point match the played move?

    Keras resolves metrics=['accuracy'] to categorical_accuracy here, comparing
    argmaxes. Softmax is monotonic, so this gives the same answer whether it is
    handed logits or probabilities.
    """
    return (scores.argmax(dim=1) == targets.argmax(dim=1)).float().mean().item()


def train(model, x_train, y_train, x_test, y_test, epochs=EPOCHS, verbose=True):
    # CrossEntropyLoss takes class indices; the one-hot labels collapse to the
    # index of the move that was played.
    loader = DataLoader(TensorDataset(x_train, y_train.argmax(dim=1)),
                        batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for boards, moves in loader:
            optimizer.zero_grad()
            # logits(), not the module itself: CrossEntropyLoss applies
            # log-softmax internally, so passing probabilities would apply it
            # twice and flatten the gradients.
            loss = loss_fn(model.logits(boards), moves)
            loss.backward()
            optimizer.step()

        if verbose:
            test_loss, test_acc = evaluate(model, x_test, y_test)
            print(f'epoch {epoch + 1}/{epochs}  '
                  f'test loss {test_loss:.5f}  accuracy {test_acc:.4f}')
    return model


def evaluate(model, x, y):
    model.eval()  # Disables the three dropout layers -- essential here.
    with torch.no_grad():
        logits = model.logits(x)
        loss = nn.CrossEntropyLoss()(logits, y.argmax(dim=1)).item()
        return loss, accuracy(logits, y)


def main():
    torch.manual_seed(123)
    np.random.seed(123)

    x, y = load_data()
    # Move the whole dataset to the device once, rather than per batch. It is
    # only ~8 MB, and per-batch transfers would cost more than the compute they
    # feed -- which is what makes the GPU a win at this small scale.
    x, y = x.to(DEVICE), y.to(DEVICE)
    x_train, x_test = x[:TRAIN_SAMPLES], x[TRAIN_SAMPLES:]
    y_train, y_test = y[:TRAIN_SAMPLES], y[TRAIN_SAMPLES:]

    model = build_model().to(DEVICE)
    print(f'device: {DEVICE}')
    print(model)
    print(f'trainable parameters: '
          f'{sum(p.numel() for p in model.parameters() if p.requires_grad)}')

    train(model, x_train, y_train, x_test, y_test)

    test_loss, test_acc = evaluate(model, x_test, y_test)
    print('Test loss:', test_loss)
    print('Test accuracy:', test_acc)
    print(f'(random-guess accuracy: {1 / 81:.5f})')


if __name__ == '__main__':
    main()
