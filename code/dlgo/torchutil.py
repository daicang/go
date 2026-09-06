"""Persistence for PyTorch models inside HDF5 agent files.

PyTorch port of kerasutil.py. HDF5 is kept as the container so agent files stay
readable with h5py alone, without PyTorch installed -- which is how the
pretrained `agents/betago.hdf5` can still be inspected today.

The important difference from Keras: a Keras .h5 embeds the whole layer graph
as JSON, so load_model() can rebuild a network from the file by itself. A
PyTorch state_dict holds only parameter tensors -- no layer types, no kernel
sizes, no ordering. So the file must additionally record *how to rebuild* the
architecture, the same way it already records how to rebuild the encoder:

    agent.h5
    |-- encoder/   attrs: name, board_width, board_height
    `-- model/     attrs: network, num_planes, board_size, num_classes
                   datasets: one per state_dict entry

Reconstruction then mirrors the encoder convention -- a stored name is resolved
back to the module that builds it. load_state_dict() validates every shape on
the way in, so a file whose metadata disagrees with its weights fails loudly
instead of loading a silently wrong model.
"""

import importlib

import torch
import torch.nn as nn

__all__ = [
    'build_network',
    'save_model_to_hdf5_group',
    'load_model_from_hdf5_group',
]

# Width of the feature vector each network hands to the classification head.
NETWORK_HEAD_WIDTH = {
    'small': 512,
    'medium': 512,
    'large': 1024,
    'leaky': 1024,
    'fullyconnected': 128,
}


def build_network(network_name, input_shape, num_classes):
    """Rebuild a network by name, the way encoders are rebuilt by name.

    `network_name` selects a module under dlgo.networks, which must expose a
    `layers(input_shape)` function. The classification head is appended here
    because the network modules deliberately stop at the feature vector, just
    as they did in the Keras original.
    """
    module = importlib.import_module('dlgo.networks.' + network_name)
    head_width = NETWORK_HEAD_WIDTH[network_name]
    return nn.Sequential(
        *module.layers(input_shape),
        nn.Linear(head_width, num_classes),
    )


def save_model_to_hdf5_group(model, f, network_name, input_shape, num_classes):
    """Write a model's weights and its rebuild recipe into an HDF5 group."""
    f.attrs['network'] = network_name
    f.attrs['num_planes'] = input_shape[0]
    f.attrs['board_height'] = input_shape[1]
    f.attrs['board_width'] = input_shape[2]
    f.attrs['num_classes'] = num_classes

    weights = f.create_group('weights')
    for name, tensor in model.state_dict().items():
        # Detach and move to CPU: a tensor on the GPU cannot be handed to numpy,
        # and stored weights should not carry a device with them.
        weights.create_dataset(name, data=tensor.detach().cpu().numpy())


def load_model_from_hdf5_group(f):
    """Rebuild a model from an HDF5 group written by save_model_to_hdf5_group."""
    network_name = f.attrs['network']
    if isinstance(network_name, bytes):  # h5py may return bytes for strings
        network_name = network_name.decode('ascii')
    input_shape = (
        int(f.attrs['num_planes']),
        int(f.attrs['board_height']),
        int(f.attrs['board_width']),
    )
    model = build_network(network_name, input_shape, int(f.attrs['num_classes']))

    state_dict = {name: torch.from_numpy(dataset[()])
                  for name, dataset in f['weights'].items()}
    # Raises on any missing, unexpected, or mis-shaped tensor.
    model.load_state_dict(state_dict)
    model.eval()
    return model
