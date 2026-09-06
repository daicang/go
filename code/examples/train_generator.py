"""Train a move-prediction network on KGS games, streaming from disk (chapter 7).

PyTorch port of the book's Keras original, which this file replaces.

NOTE: the first run downloads the KGS game archives (gigabytes) into `data/`
and encodes them, which takes a long time. Both steps cache, so later runs are
much faster.

Keras' fit_generator() has no PyTorch equivalent, so the loop is written out.
Three things it used to hide:

  * DataGenerator.generate() yields batches forever -- it is a `while True`
    around the files. Nothing signals the end of an epoch, which is why Keras
    needed `steps_per_epoch`; here we count batches ourselves.
  * The ModelCheckpoint callback becomes an explicit serialize() call.
  * Batches arrive as numpy arrays, so each one is converted to tensors and
    moved to the training device by hand.
"""

from pathlib import Path

import h5py
import torch
import torch.nn as nn

from dlgo.agent.predict import DeepLearningAgent
from dlgo.data.parallel_processor import GoDataProcessor
from dlgo.encoders.oneplane import OnePlaneEncoder
from dlgo import torchutil

BOARD_SIZE = 19
NUM_GAMES = 100
NETWORK = 'small'
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.01  # Keras' SGD default.

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / 'checkpoints'


def pick_device():
    """`mps` is the Apple GPU; the Neural Engine is not reachable from PyTorch."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def run_epoch(model, batches, steps, optimizer, loss_fn, device):
    """One pass of `steps` batches pulled from an endless generator."""
    model.train()
    total_loss = 0.0
    for _ in range(steps):
        x, y = next(batches)
        boards = torch.from_numpy(x).to(device)
        # Labels are already class indices; CrossEntropyLoss wants exactly that.
        moves = torch.from_numpy(y).to(device)

        optimizer.zero_grad()
        loss = loss_fn(model(boards), moves)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / steps


def evaluate(model, batches, steps, loss_fn, device):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    with torch.no_grad():
        for _ in range(steps):
            x, y = next(batches)
            boards = torch.from_numpy(x).to(device)
            moves = torch.from_numpy(y).to(device)
            logits = model(boards)
            total_loss += loss_fn(logits, moves).item()
            correct += (logits.argmax(dim=1) == moves).sum().item()
            seen += moves.numel()
    return total_loss / steps, correct / seen


def main():
    device = pick_device()
    encoder = OnePlaneEncoder((BOARD_SIZE, BOARD_SIZE))
    processor = GoDataProcessor(encoder=encoder.name())

    generator = processor.load_go_data('train', NUM_GAMES, use_generator=True)
    test_generator = processor.load_go_data('test', NUM_GAMES, use_generator=True)

    model = torchutil.build_network(
        NETWORK, encoder.shape(), encoder.num_points()).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    # generate() never stops, so an "epoch" is however many batches cover the
    # data once. This is what Keras called steps_per_epoch.
    train_steps = generator.get_num_samples() // BATCH_SIZE
    test_steps = test_generator.get_num_samples() // BATCH_SIZE
    train_batches = generator.generate(BATCH_SIZE)
    test_batches = test_generator.generate(BATCH_SIZE)

    print(f'device: {device}  network: {NETWORK}  '
          f'{train_steps} train / {test_steps} test batches per epoch')

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model, train_batches, train_steps, optimizer, loss_fn, device)
        test_loss, test_acc = evaluate(
            model, test_batches, test_steps, loss_fn, device)
        print(f'epoch {epoch}/{EPOCHS}  train loss {train_loss:.5f}  '
              f'test loss {test_loss:.5f}  accuracy {test_acc:.4f}')

        # What ModelCheckpoint used to do. Saving the agent rather than bare
        # weights keeps the encoder name with the model, so the checkpoint can
        # be loaded and played directly.
        checkpoint = CHECKPOINT_DIR / f'{NETWORK}_model_epoch_{epoch}.h5'
        with h5py.File(checkpoint, 'w') as f:
            DeepLearningAgent(model, encoder, NETWORK).serialize(f)

    print(f'random-guess accuracy for reference: {1 / encoder.num_points():.5f}')


if __name__ == '__main__':
    main()
