"""Chapter 6: a first convolutional network for Go move prediction.

PyTorch port of the book's Keras original, which this file replaces. A faithful
port, not an improved one: the book's deliberately naive baseline -- sigmoid
activations throughout and mean-squared error -- is preserved exactly, because
the rest of the chapter is built on improving it. See mcts_go_cnn.py for the
version with ReLU, dropout, pooling, and cross-entropy.

Deviations from the Keras original, all forced by the framework:

  * Input is reshaped to NCHW (samples, 1, 9, 9) rather than Keras' NHWC
    (samples, 9, 9, 1), and cast to float32 -- nn.Conv2d rejects float64.
  * Data files are resolved relative to this file, so the script runs from any
    working directory. The original required being run from chapter_6_cnn/.
  * Keras' metrics=['accuracy'] resolves to categorical accuracy (argmax match)
    for this loss and output shape; see accuracy() below.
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
LEARNING_RATE = 0.01  # Keras' SGD default: lr=0.01, no momentum.

DATA_DIR = Path(__file__).resolve().parent.parent / 'generated_games'

def pick_device():
    """Prefer Apple GPU, then CUDA, else CPU.

    `mps` is Metal Performance Shaders -- the integrated **GPU**. Apple's Neural
    Engine is not reachable from PyTorch at all; it is a Core ML-only target.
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
    # NCHW, not Keras' NHWC. This is the one line whose meaning silently
    # differs between the two frameworks.
    x = x.reshape(x.shape[0], 1, BOARD_SIZE, BOARD_SIZE)
    return torch.from_numpy(x), torch.from_numpy(y)


def build_model():
    """Conv(32) -> Conv(64) -> Flatten -> Dense(128) -> Dense(81), all sigmoid.

    No padding, so the board shrinks 9x9 -> 7x7 -> 5x5, leaving 64 * 5 * 5 =
    1600 features to flatten. The later Go networks pad to avoid this, since
    shrinking discards exactly the edge and corner points that matter most.
    """
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3), nn.Sigmoid(),
        nn.Conv2d(32, 64, kernel_size=3), nn.Sigmoid(),
        nn.Flatten(),
        nn.Linear(64 * 5 * 5, 128), nn.Sigmoid(),
        nn.Linear(128, BOARD_SIZE * BOARD_SIZE), nn.Sigmoid(),
    )


def accuracy(predictions, targets):
    """Categorical accuracy: does the top-scoring point match the played move?

    Keras resolves metrics=['accuracy'] against the loss and output shape. With
    mean-squared error and 81 outputs it falls through to categorical_accuracy,
    which compares argmaxes -- not elementwise closeness. Getting this wrong
    yields a plausible-looking number that means something else entirely.
    """
    return (predictions.argmax(dim=1) == targets.argmax(dim=1)).float().mean().item()


def train(model, x_train, y_train, x_test, y_test, epochs=EPOCHS, verbose=True):
    loader = DataLoader(TensorDataset(x_train, y_train),
                        batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for boards, moves in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(boards), moves)
            loss.backward()
            optimizer.step()

        if verbose:
            test_loss, test_acc = evaluate(model, x_test, y_test)
            print(f'epoch {epoch + 1}/{epochs}  '
                  f'test loss {test_loss:.5f}  accuracy {test_acc:.4f}')
    return model


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        predictions = model(x)
        return nn.MSELoss()(predictions, y).item(), accuracy(predictions, y)


def main():
    torch.manual_seed(123)
    np.random.seed(123)

    x, y = load_data()
    # Move the whole dataset to the device once, rather than per batch: at this
    # scale the transfers would cost more than the compute they feed.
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

    # Context for that accuracy number, which chapter 6 goes on to address:
    # one-hot labels make "predict all zeros" an MSE of 1/81 without learning
    # anything, and random guessing scores 1/81 on accuracy.
    print(f'(all-zeros MSE baseline: {1 / 81:.5f}, '
          f'random-guess accuracy: {1 / 81:.5f})')


if __name__ == '__main__':
    main()
