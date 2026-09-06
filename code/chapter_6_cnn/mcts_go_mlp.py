"""Chapter 6: a dense network for Go move prediction, with no convolutions.

PyTorch port of the book's Keras original, which this file replaces. This is
the baseline the convolutional models are argued against: same data, same
task, same training budget, but the board is flattened to a plain 81-vector
before the network sees it.

That flatten is the whole point. From the first layer on, this model has no
notion that two board points are adjacent -- point 0 and point 1 are neighbours
on the board but merely "features 0 and 1" here. It would train identically on
a consistently shuffled board. A pattern it learns in one corner teaches it
nothing about the same pattern elsewhere, so it must relearn it position by
position; see mcts_go_cnn.py, which does the same job with 2.5x fewer weights
because its kernels are shared across every position at once.

Like mcts_go_cnn_simple.py this keeps the book's naive sigmoid-plus-MSE
choices, which have a degenerate minimum: predicting all zeros scores MSE 1/81
without learning anything. Watch accuracy, not loss.

Deviations from the Keras original, all forced by the framework:

  * Features are cast to float32 -- nn.Linear rejects float64.
  * Data files are resolved relative to this file, so the script runs from any
    working directory. The original required being run from chapter_6_cnn/.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BOARD_SIZE = 9
NUM_POINTS = BOARD_SIZE * BOARD_SIZE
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
    """Load encoded boards and one-hot next-move labels, both flattened.

    Features arrive as (samples, 9, 9) in the `oneplane` encoding: +1 for a
    stone of the player to move, -1 for an opponent stone, 0 for empty. They
    are flattened to (samples, 81) here -- this is the line that discards the
    board's geometry. Labels are already (samples, 81) one-hot.
    """
    x = torch.from_numpy(
        np.load(DATA_DIR / f'features-{name}.npy').astype('float32'))
    y = torch.from_numpy(
        np.load(DATA_DIR / f'labels-{name}.npy').astype('float32'))
    # start_dim=1 merges rows and columns while leaving the sample axis alone.
    # This is the line that discards the board's geometry.
    return x.flatten(start_dim=1), y


def build_model():
    """81 -> 200 -> 300 -> 200 -> 81, sigmoid throughout.

    Every layer is fully connected, so the first layer alone spends 16400
    weights learning one coefficient per (board point, hidden unit) pair.
    """
    return nn.Sequential(
        nn.Linear(NUM_POINTS, 200), nn.Sigmoid(),
        nn.Linear(200, 300), nn.Sigmoid(),
        nn.Linear(300, 200), nn.Sigmoid(),
        nn.Linear(200, NUM_POINTS), nn.Sigmoid(),
    )


def accuracy(predictions, targets):
    """Categorical accuracy: does the top-scoring point match the played move?

    Keras resolves metrics=['accuracy'] against the loss and output shape. With
    mean-squared error and 81 outputs it falls through to categorical_accuracy,
    which compares argmaxes -- not elementwise closeness.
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
    print(f'(all-zeros MSE baseline: {1 / 81:.5f}, '
          f'random-guess accuracy: {1 / 81:.5f})')


if __name__ == '__main__':
    main()
