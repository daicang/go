"""A bot that picks moves with a trained policy network (chapter 7).

PyTorch port of the book's Keras original, which this file replaces.

Two things differ from the Keras version, both consequences of how PyTorch
handles models rather than choices about Go:

  * The network emits raw logits, because dlgo.networks builds no softmax
    layer -- nn.CrossEntropyLoss applies log-softmax internally during
    training, so a softmax layer would be applied twice. predict() therefore
    applies softmax itself, since select_move() needs a real probability
    distribution to sample from.
  * The agent carries the *name* of its network. A Keras .h5 embeds the whole
    layer graph, so a model can be rebuilt from the file alone; a PyTorch
    state_dict is weights only, so the file must record which architecture to
    reconstruct. See dlgo/torchutil.py.
"""

import numpy as np
import torch

from dlgo.agent.base import Agent
from dlgo.agent.helpers import is_point_an_eye
from dlgo import encoders
from dlgo import goboard
from dlgo import torchutil

__all__ = [
    'DeepLearningAgent',
    'load_prediction_agent',
]


class DeepLearningAgent(Agent):
    def __init__(self, model, encoder, network_name):
        """`network_name` selects a module under dlgo.networks, e.g. 'large'.

        It is needed only to serialize the agent, but is required up front so
        an agent can never be built that cannot be saved.
        """
        Agent.__init__(self)
        self.model = model
        self.encoder = encoder
        self.network_name = network_name

    def predict(self, game_state):
        """Move probabilities over every point on the board."""
        encoded_state = self.encoder.encode(game_state)
        device = next(self.model.parameters()).device
        # unsqueeze(0) adds the batch dimension: (planes, h, w) -> (1, planes, h, w).
        input_tensor = torch.from_numpy(
            encoded_state.astype('float32')).unsqueeze(0).to(device)

        self.model.eval()  # Disable dropout, if the chosen network has any.
        with torch.no_grad():  # No gradients needed to pick a move.
            logits = self.model(input_tensor)
            # The softmax the Keras architecture used to include.
            probabilities = torch.softmax(logits, dim=1)
        return probabilities[0].cpu().numpy()

    def select_move(self, game_state):
        num_moves = self.encoder.board_width * self.encoder.board_height
        move_probs = self.predict(game_state)

        move_probs = move_probs ** 3  # Widen the gap between likely and unlikely moves.
        eps = 1e-6
        move_probs = np.clip(move_probs, eps, 1 - eps)  # Never exactly 0 or 1.
        move_probs = move_probs / np.sum(move_probs)  # Renormalize to a distribution.

        # Sample a ranked list of candidates, then play the best legal one that
        # does not fill in our own eye.
        candidates = np.arange(num_moves)
        ranked_moves = np.random.choice(
            candidates, num_moves, replace=False, p=move_probs)
        for point_idx in ranked_moves:
            point = self.encoder.decode_point_index(point_idx)
            if game_state.is_valid_move(goboard.Move.play(point)) and \
                    not is_point_an_eye(game_state.board, point, game_state.next_player):
                return goboard.Move.play(point)
        return goboard.Move.pass_turn()  # Nothing legal and useful left.

    def serialize(self, h5file):
        h5file.create_group('encoder')
        h5file['encoder'].attrs['name'] = self.encoder.name()
        h5file['encoder'].attrs['board_width'] = self.encoder.board_width
        h5file['encoder'].attrs['board_height'] = self.encoder.board_height
        h5file.create_group('model')
        torchutil.save_model_to_hdf5_group(
            self.model, h5file['model'], self.network_name,
            self.encoder.shape(), self.encoder.num_points())


def load_prediction_agent(h5file):
    model = torchutil.load_model_from_hdf5_group(h5file['model'])

    encoder_name = h5file['encoder'].attrs['name']
    if not isinstance(encoder_name, str):
        encoder_name = encoder_name.decode('ascii')
    board_width = h5file['encoder'].attrs['board_width']
    board_height = h5file['encoder'].attrs['board_height']
    encoder = encoders.get_encoder_by_name(
        encoder_name, (board_width, board_height))

    # Nothing else checks that the encoder matches the weights. load_state_dict
    # validates the weights against the architecture, but the encoder is stored
    # separately, so a file naming the wrong one would otherwise load cleanly
    # and fail much later -- at the first move, inside a game.
    expected_planes = int(h5file['model'].attrs['num_planes'])
    if encoder.num_planes != expected_planes:
        raise ValueError(
            'encoder %r produces %d planes but the model expects %d' % (
                encoder_name, encoder.num_planes, expected_planes))
    expected_size = (int(h5file['model'].attrs['board_height']),
                     int(h5file['model'].attrs['board_width']))
    if (encoder.board_height, encoder.board_width) != expected_size:
        raise ValueError(
            'encoder is %dx%d but the model expects %dx%d' % (
                encoder.board_height, encoder.board_width,
                expected_size[0], expected_size[1]))

    network_name = h5file['model'].attrs['network']
    if not isinstance(network_name, str):
        network_name = network_name.decode('ascii')
    return DeepLearningAgent(model, encoder, network_name)
