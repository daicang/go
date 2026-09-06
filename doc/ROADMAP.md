# Roadmap

Three goals, in the order the dependencies actually allow:

1. **Get the project running** — partly possible today, partly blocked on goal 3.
2. **Web UI for gameplay** — a server already exists; it needs a live dependency and a frontend.
3. **Replace TensorFlow with PyTorch** — the gate on everything neural.

## Starting position (verified 2026-08-29)

Measured on this machine, not assumed:

| Fact | Detail |
| --- | --- |
| Interpreter | Python 3.14.3, numpy 2.5.1 |
| Installed | Neither `tensorflow`, `torch`, `keras`, `h5py`, nor `flask` |
| Board/scoring tests | **16 pass, clean** (`goboard_test`, `goboard_fast_test`, `scoring_test`) |
| Blocked tests | `agent.helpers_test` — errors on import, not on logic |
| TF/Keras surface | 50 files import `keras` or `tensorflow` |

**The pinned stack cannot be installed.** `setup.py` requires `numpy<=1.14.5`, `keras==2.2.2`, `tensorflow>=1.10.1` — a TF 1.x-era combination with no wheels for Python 3.14, and TF 1.x will not build against numpy 2.x. Recreating the original environment would mean pinning Python back to ~3.7 in a separate env. That is a dead end worth naming up front: it is the reason the PyTorch port is not optional polish but the actual unblocker.

The good news is that the game engine is pure Python and already works on a modern interpreter. Roughly half the library — rules, scoring, tree search, GTP, SGF — has no ML dependency at all.

## Phase 0 — Decouple the pure-Python half

The single highest-leverage fix. `dlgo/agent/__init__.py` eagerly re-exports everything:

```python
from .alphago import *   # -> dlgo.kerasutil -> h5py, keras, tensorflow
from .base import *
from .naive import *
```

So importing *any* agent drags in the entire ML stack. This is why `MCTSAgent` fails today: `dlgo.mcts.mcts` does `from dlgo import agent`, which detonates on `import h5py` — even though MCTS needs no neural network whatsoever. Same pattern in `dlgo/rl/__init__.py`.

- [ ] Make the neural re-exports in `dlgo/agent/__init__.py` and `dlgo/rl/__init__.py` lazy (module `__getattr__`, PEP 562) or drop them so callers import submodules directly.
- [ ] Confirm `MCTSAgent`, `RandomBot`, minimax, and the GTP frontend then run with zero ML dependencies installed.
- [ ] Get `agent.helpers_test` passing again — it is pure Point/liberty logic and should never have needed TF.
- [ ] Split requirements: a core set (numpy only) and an `[ml]` extra.

Touching `__init__.py` re-exports does not alter any `# tag::` region, so the book text stays accurate.

**Exit:** `bot_v_bot.py`, `human_v_bot.py`, and the MCTS bots run on Python 3.14 with only numpy installed.

## Phase 1 — Run it

- [ ] Modernize `setup.py`: drop the three legacy pins, declare `python_requires`, move ML deps into the extra.
- [ ] Replace `nosetests` with `pytest` — `nose` is dead and does not run on Python 3.14. The tests are plain `unittest`, so pytest collects them unchanged.
- [ ] Replace `.travis.yml` (the service is gone) with a GitHub Actions workflow running the core suite on a current Python.
- [ ] Fix incompatibilities the suite surfaces once more of it executes — numpy 2.x removed several aliases the older code may use.

**Exit:** `pytest` is green on the non-ML suite in CI.

## Phase 2 — Web UI

Broken out in detail in [WEB_UI_MILESTONES.md](WEB_UI_MILESTONES.md).

`dlgo/httpfrontend/server.py` already implements the hard part: a Flask app exposing `POST /select-move/<bot_name>` that replays the move list into a `GameState`, asks the agent, and returns the reply. `web_demo.py` wires bots into it. The bundled frontend is jgoboard with per-bot static HTML (`play_mcts_55.html`, `play_predict_19.html`, ...).

Because Phase 0 frees MCTS from the ML stack, **a playable UI ships before any PyTorch work** — MCTS and random bots are enough for a real game.

- [ ] Install Flask; bring the existing server up against an MCTS bot and confirm a full game in the browser.
- [ ] Make bot registration dynamic rather than one hard-coded HTML file per bot.
- [ ] Add the gameplay affordances the current page lacks: move history, captured-stone counts, pass/resign, final score via `scoring.compute_game_result`.
- [ ] Decide whether to keep jgoboard or move to a modern frontend.
- [ ] Revisit `Dockerfile` — its `ENTRYPOINT` hard-codes `web_demo.py` with agent paths that assume the Keras artifacts.

**Exit:** a browser game against MCTS, end to end, on a current interpreter.

## Phase 3 — TensorFlow to PyTorch

Broken out in detail in [PYTORCH_PORT.md](PYTORCH_PORT.md).

Port in dependency order; each step is independently testable.

**3a. Persistence.** `dlgo/kerasutil.py` is the load-bearing piece — it embeds a serialized Keras model inside the agent's HDF5 file, and every agent's `serialize`/`load_*_agent` pair goes through it. Replace with a torch equivalent and keep the *outer* convention (encoder name + board dimensions alongside the weights) so the agent-loading contract described in CLAUDE.md survives.

**3b. Networks.** `dlgo/networks/*.py` return bare lists of Keras layers (`small`, `medium`, `large`, `leaky`, `fullyconnected`, `alphago`, `alphago_zero`). These become `nn.Module` subclasses. The port is mechanical, and one detail is already in our favor: the convolutions specify `data_format='channels_first'`, which is PyTorch's native NCHW — encoder output tensors need no transposing.

**3c. Agents.** `agent/predict.py`, `agent/pg.py`, `rl/{q,value,ac,ac_pass}.py`, `agent/alphago.py`, `zero/agent.py`. Each needs its `train()` rewritten to an explicit PyTorch optimizer loop. The `select_move` interface does not change, so ported agents drop straight into the web UI and GTP frontend.

**3d. Data.** `dlgo/data/generator.py` implements a Keras `Sequence`; becomes a `Dataset`/`DataLoader`. `processor.py` and `parallel_processor.py` write `.npy` and are mostly framework-agnostic.

**3e. Training loops.** `play_train_eval*.py` and `train*.py`, plus `kerasutil.set_gpu_memory_target` — the TF 1.x GPU-fraction hack has no PyTorch equivalent and should simply be deleted.

- [ ] 3a persistence → 3b networks → 3c agents → 3d data → 3e loops
- [ ] Port `dlgo/nn/` only if wanted — it is a from-scratch numpy network for chapter 5 and depends on Keras solely to fetch MNIST.

### Decision: the pretrained weights

`agents/betago.hdf5` and `test_alphago_*.h5` hold Keras models, which PyTorch cannot load directly. But inspection shows the weights are stored as **plain float32 HDF5 datasets, readable with h5py alone** — no TensorFlow and no legacy Python environment required. `betago.hdf5` additionally carries a `model_config` attribute describing its full layer stack.

So convert *and* retrain. Training from scratch is the goal; the converted model serves as a numerical fixture that proves the port is correct independently of whether a given training run has converged. Details and the transposition rules are in [PYTORCH_PORT.md](PYTORCH_PORT.md).

## Sequencing

```
Phase 0  decouple ──┬─> Phase 1  run + CI
                    └─> Phase 2  web UI (MCTS bot)
                              └─> Phase 3  PyTorch port ──> neural bots return to the UI
```

Phases 1 and 2 are independent once Phase 0 lands. Phase 3 is the long pole and reconnects to the UI at the end.

## Constraints carried from the repo

- Source files carry `# tag::name[]` markers delimiting snippets printed in the book. A PyTorch port necessarily invalidates the TF listings inside them — expect this work to target the `improvements` branch, not `master`, which is reserved for staying in sync with the printed book.
- `book/README.md` currently claims chapters 7–14 are "not started" and the encoder work is barely begun. That does not describe this repository, whose `code/` tree implements the whole book through AlphaGo Zero. Correct or delete that table so it does not mislead later work.
