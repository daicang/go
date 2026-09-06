"""Agents: everything that can play a move.

This package used to import every submodule eagerly, which meant that
`import dlgo.agent` pulled in Keras through alphago.py -> kerasutil.py. Since
dlgo.mcts and the web frontend both import this package, that made tree search
and the browser demo depend on a neural network library they never use.

Ported modules are imported eagerly below. The two that still require Keras are
resolved on first attribute access instead, so importing this package costs
nothing until someone actually asks for one of them.
"""

import importlib

from .base import *
from .naive import *
from .naive_fast import *
from .predict import *
from .termination import *

# Symbol -> module, for submodules not yet ported to PyTorch. Importing any of
# these raises ModuleNotFoundError for keras, which is the honest answer: that
# agent does not work yet.
_UNPORTED = {
    'AlphaGoNode': 'alphago',
    'AlphaGoMCTS': 'alphago',
    'PolicyAgent': 'pg',
    'load_policy_agent': 'pg',
    'policy_gradient_loss': 'pg',
}


def __getattr__(name):  # PEP 562: called only when normal lookup fails.
    module_name = _UNPORTED.get(name)
    if module_name is None:
        raise AttributeError(
            'module %r has no attribute %r' % (__name__, name))
    module = importlib.import_module('dlgo.agent.' + module_name)
    return getattr(module, name)
