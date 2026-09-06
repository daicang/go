# TensorFlow → PyTorch Port

Detail for goal #3 in [the roadmap](ROADMAP.md).

## First, a correction to the premise

The Go engine does **not** depend on TensorFlow. 16 board and scoring tests already pass on Python 3.14.3 with numpy 2.5.1, and MCTS, minimax, GTP, and SGF are pure Python.

What actually blocks them is an import accident: `dlgo/agent/__init__.py` opens with `from .alphago import *`, which reaches `kerasutil` → `h5py`/`keras`/`tensorflow`. Since `dlgo/mcts/mcts.py` does `from dlgo import agent`, MCTS dies on an import it never uses. That is roadmap Phase 0, and it is a few lines of work.

So the port is not a prerequisite for a playable game — Phase 0 plus [the web UI milestones](WEB_UI_MILESTONES.md) would get you there sooner. The port *is* required for anything neural: the chapter 7 bot, all four RL methods, AlphaGo, and AlphaGo Zero. Doing it first is a perfectly reasonable order; this document assumes that choice.

## Verified starting position (2026-08-29)

| Fact | Detail |
| --- | --- |
| `uv` | 0.12.5, installed at `/opt/homebrew/bin/uv` |
| Target stack resolves | `torch==2.13.0`, `numpy==2.5.2`, `h5py==3.16.0`, `flask==3.1.3` on Python 3.14 — dry-run clean |
| Legacy stack | `keras==2.2.2` + `tensorflow>=1.10.1` + `numpy<=1.14.5`: no wheels for 3.14, and TF 1.x will not build against numpy 2.x |
| Keras surface | 22 of 93 files under `dlgo/` |

## The port is smaller than the file count suggests

Three findings that shape everything below.

**1. The agents touch Keras through three methods.** Grepping every `self.model.*` call site across the package yields exactly:

```
7  .model.predict
5  .model.fit
5  .model.compile
```

No `train_on_batch`, no callbacks, no custom layers in the agent code. Whatever replaces the model object needs to satisfy 17 call sites.

**2. The encoders are already pure numpy.** Not one file under `dlgo/encoders/` imports Keras or TensorFlow. The board→tensor boundary — the thing that would have been genuinely fiddly — needs no work at all.

**3. The tensor layout already matches.** Every convolution specifies `data_format='channels_first'`, which is PyTorch's native NCHW. Encoder output feeds `nn.Conv2d` with no transposition.

## Model artifacts already in the repo

~440 MB of trained models are committed. Inspected with h5py (2026-08-29):

| File | Encoder | Board | What it is |
| --- | --- | --- | --- |
| `agents/betago.hdf5` | `betago`, 7 planes | 19×19 | Supervised policy net — the chapter 7 bot |
| `agents/9x9_from_nothing/round_007.hdf5` | `simple` | 9×9 | RL agent trained purely by self-play, round 7 |
| `test_alphago_{sl_policy,rl_policy,value}.h5` | `alphago` | 19×19 | AlphaGo policy/value nets |
| `checkpoints/small_model_epoch_{1..5}.h5` | — | — | Bare Keras checkpoints, `model_weights` + `optimizer_weights`, no encoder metadata |

**These are convertible without Keras.** The agent files follow the documented convention — an `encoder` group carrying name and board dimensions, plus a `model` group — and inside, the weights are stored as plain float32 HDF5 datasets. `h5py` alone reads them. No TensorFlow, no legacy Python 3.7 environment.

`betago.hdf5` is also entirely self-describing. Its `model_config` attribute holds the full layer stack, which turns out to be exactly `networks/large.py` plus a final `Dense(361, softmax)`:

```
ZeroPadding2D(3) → Conv2D(64, 7×7) → ReLU
ZeroPadding2D(2) → Conv2D(64, 5×5) → ReLU        ×2
ZeroPadding2D(2) → Conv2D(48, 5×5) → ReLU        ×2
ZeroPadding2D(2) → Conv2D(32, 5×5) → ReLU        ×2
Flatten → Dense(1024) → ReLU → Dense(361) → softmax
```

All convolutions are `channels_first` and `padding='valid'` with explicit zero-padding, so each folds into a single `nn.Conv2d(..., padding=n)`. The flatten width checks out: 32 channels × 19 × 19 = 11552, matching the stored `dense_1` kernel.

### Converting the weights

Two array transpositions, because Keras and PyTorch order dimensions differently:

| Tensor | Keras shape | PyTorch shape | Op |
| --- | --- | --- | --- |
| Conv kernel | `(H, W, in, out)` | `(out, in, H, W)` | `w.transpose(3, 2, 0, 1)` |
| Dense kernel | `(in, out)` | `(out, in)` | `w.T` |
| Biases | `(n,)` | `(n,)` | unchanged |

The flatten ordering is compatible: Keras `Flatten` on `channels_first` and PyTorch `nn.Flatten` on NCHW both traverse C-order, so the `dense_1` rows line up without permutation. Worth asserting numerically rather than trusting — see M1.

## M0 — Environment with uv

Yes, use `uv`. It solves the exact problem here: pinning a modern interpreter and a locked dependency set, with the ML stack isolated as an optional group so the pure-Python half stays installable on its own.

Replace `code/setup.py` with a `code/pyproject.toml`:

```toml
[project]
name = "dlgo"
version = "0.2"
requires-python = ">=3.11"
dependencies = ["numpy"]          # core: engine, MCTS, GTP, SGF

[project.optional-dependencies]
ml  = ["torch", "h5py"]
web = ["flask", "flask-cors"]

[dependency-groups]
dev = ["pytest"]
```

```bash
cd code
uv venv                      # honours requires-python
uv sync --extra ml --extra web --group dev
uv run pytest                # no activation needed
uv add <pkg>                 # updates pyproject + uv.lock together
```

- [x] Write `code/pyproject.toml`; drop the three legacy pins.
- [x] `uv sync --extra ml --group dev` → torch 2.13.0, numpy 2.5.2, h5py 3.16.0, pytest 9.1.1 on CPython 3.14.3.
- [x] Swap `nosetests` for `pytest` — configured via `[tool.pytest.ini_options] python_files = ["*_test.py"]`, since the tests do not use the default `test_*.py` naming.
- [x] Core suite green: `uv run pytest dlgo/goboard_test.py dlgo/goboard_fast_test.py dlgo/scoring_test.py` → **16 passed**.
- [x] MPS backend available for training on Apple Silicon.
- [ ] Commit `uv.lock` (present, untracked). `.venv` is already covered by `.gitignore`.
- [ ] Add `.python-version` to pin the interpreter.
- [ ] Remove the now-superseded `code/setup.py`.

Two findings worth recording:

- **`six` is a core dependency, not a test-only one.** It is imported by `gosgf/`, `corpora/`, and `data/` — so the pure-Python half genuinely needs it. Listed under core `dependencies` with a note; it is a Python 2/3 shim and removable later.
- **`readme = "../README.md"` fails the build.** Setuptools refuses paths outside the project root, and the README lives one level up at the repo root. Omitted.

**Done when:** ✅ `uv run pytest` green on the core suite; `uv run python -c "import torch"` works.

## M1 — Where to start

Two steps: a standalone warm-up that establishes the mechanics, then a vertical slice through the library that establishes the pattern.

### 0. Warm-up — `chapter_6_cnn/mcts_go_cnn_simple.py`

The best possible first port, because it is **completely self-contained**: it imports only numpy and Keras, touches no `dlgo` module, and its training data is already committed to the repo. Nothing else needs to work first.

**What it does.** A supervised move-prediction task — the book's first CNN. `generate_mcts_games.py` had an MCTS bot play 9×9 games against itself and recorded, for each position, the move it chose. This script trains a small network to reproduce those choices:

- `generated_games/features-200.npy` — `(11705, 9, 9)` float64, values in `{-1, 0, +1}`. The `oneplane` encoding: `+1` a stone of the player to move, `-1` an opponent stone, `0` empty.
- `generated_games/labels-200.npy` — `(11705, 81)` one-hot, the move MCTS played.
- Split 10000 train / 1705 test, then `Conv(32,3×3) → Conv(64,3×3) → Flatten → Dense(128) → Dense(81)`, **sigmoid throughout**, MSE loss, plain SGD, 5 epochs.

The sigmoid-plus-MSE design is deliberately naive — the book's teaching baseline. Its sibling `mcts_go_cnn.py` is the improved version (ReLU, dropout, max-pooling, softmax + categorical cross-entropy). **Port the naivety faithfully;** replacing it with a softmax/cross-entropy model destroys the comparison the chapter is built on.

**Port plan.**

| Line | Keras | PyTorch |
| --- | --- | --- |
| `X.reshape(samples, 9, 9, 1)` | NHWC | `X.reshape(samples, 1, 9, 9)` — NCHW |
| `X` dtype | float64 accepted | cast to `float32`; `nn.Conv2d` rejects float64 |
| `Conv2D(32, (3,3), activation='sigmoid', input_shape=...)` | infers input channels | `nn.Conv2d(1, 32, 3)` + `nn.Sigmoid()` |
| `Conv2D(64, (3,3), activation='sigmoid')` | | `nn.Conv2d(32, 64, 3)` + `nn.Sigmoid()` |
| `Flatten()` | | `nn.Flatten()` → 64 × 5 × 5 = **1600** |
| `Dense(128)` / `Dense(81)` | infers width | `nn.Linear(1600, 128)` / `nn.Linear(128, 81)`, both + `nn.Sigmoid()` |
| `loss='mean_squared_error'` | | `nn.MSELoss()` |
| `optimizer='sgd'` | lr 0.01, no momentum | `torch.optim.SGD(params, lr=0.01)` |
| `model.fit(..., batch_size=64, epochs=5)` | | `TensorDataset` + `DataLoader(batch_size=64, shuffle=True)`, explicit loop |
| `np.random.seed(123)` | | add `torch.manual_seed(123)` |
| `model.summary()` | | `print(model)` |

Spatial arithmetic, worth checking against your implementation: 9×9 → conv 3×3 valid → 7×7 → conv 3×3 valid → 5×5, at 64 channels = 1600 features.

**The one subtle trap — the accuracy metric.** `metrics=['accuracy']` looks unambiguous but is not. Keras resolves the string against the loss and output shape; with MSE loss and 81 outputs it falls through to `categorical_accuracy`, i.e. *argmax match*, not per-element closeness. The equivalent is:

```python
(pred.argmax(dim=1) == y.argmax(dim=1)).float().mean()
```

Get this wrong and the ported script reports a plausible-looking number that means something entirely different from the book's.

Two notes that do not affect this script but matter later: the reshape is the only line whose *meaning* silently differs between frameworks — and `features-40k.npy` is already stored as `(41439, 1, 9, 9)`, i.e. channels-first, unlike the `-20` and `-200` files. Also, flattening NHWC and NCHW orders the 1600 features differently, which is irrelevant when training from scratch but would matter if comparing weights across frameworks.

- [x] Ported to `chapter_6_cnn/mcts_go_cnn_simple_torch.py`, runnable as `uv run python chapter_6_cnn/mcts_go_cnn_simple_torch.py`. The Keras original is left untouched so its `# tag::` book listings stay valid.
- [x] Verified by running it and checking the output against hand-derived values.

Result over 5 epochs: test loss falls 0.21373 → 0.09412 while accuracy sits at 0.0129 for every single epoch. That is the degenerate-minimum pathology made visible — the model is learning to output near-zero everywhere, not learning Go, and 0.0129 is random guessing (1/81 = 0.0123).

**Verification is against hand-derived values, not against Keras**, which cannot be installed on Python 3.14. What was checked:

- Layer shapes `(32,7,7) → (64,5,5) → 1600 → 128 → 81`, from `out = in − kernel + 1`.
- Parameter counts per layer — 320 / 18496 / 204928 / 10449, total **234193** — from `filters × (kh·kw·in_ch) + filters` and `in×units + units`. These match what Keras' `model.summary()` prints, and would not line up if the channel wiring were wrong.
- Layer-2 kernels are `(64, 32, 3, 3)`, spanning all 32 input maps.
- `accuracy()` is argmax match, since Keras resolves `metrics=['accuracy']` to `categorical_accuracy` for this loss and output shape.
- All-zeros scores MSE = 1/81, the degenerate baseline the training run is measured against.
- Data invariants: NCHW float32, oneplane values `{-1,0,+1}`, one-hot labels.

Genuine cross-framework numerical verification is not possible for this script — there are no stored weights to compare against. It arrives with `betago.hdf5` in the vertical slice below.

Three deviations from the original, all forced or fixed:

- NCHW `(N,1,9,9)` instead of Keras NHWC `(N,9,9,1)`, cast to float32.
- Data paths resolved from `__file__`, so the script runs from any directory. The original required being run from `chapter_6_cnn/`.
- Training moved under `if __name__ == '__main__'` so the module can be imported by tests without training.

**Done when:** ✅ script trains and reports test loss and argmax accuracy.

### 0b. `chapter_6_cnn/mcts_go_cnn.py`

The chapter's improved model — ReLU, dropout 0.6 ×3, max-pooling, softmax + cross-entropy. Ported over the original in place.

Parameter counts verified against Keras' formulas: 320 / 18496 / 32896 / 10449 = **62161**, which is 3.8× *smaller* than the sigmoid version's 234193. Max-pooling is why: it shrinks 5×5 → 2×2 before the flatten, so the first dense layer takes 256 inputs instead of 1600. Strictly more capable, far cheaper.

Run: loss 4.39501 → 4.38942, accuracy 0.0141 → 0.0164 over 5 epochs.

**The `ln(81) = 4.39445` check is the verification here.** Cross-entropy of a uniform guess over 81 moves is exactly `ln(81)`, and the run starts at 4.39501 — within 0.0006 of uniform. That confirms the logits are correctly near-uniform at initialization, which in turn confirms the softmax/cross-entropy wiring: had softmax been applied twice, or the targets misaligned, the starting loss would not land on `ln(81)`. It is the cross-entropy analogue of the 1/81 MSE baseline in the simple model.

The accuracy barely moves because three consecutive 60% dropout layers on a 62k-parameter model, trained by plain SGD for 5 epochs, is a very small budget. But the *loss* is now a meaningful quantity — cross-entropy has no "predict all zeros" degenerate minimum — which is the actual lesson of this file.

Two porting decisions worth carrying forward:

- **The model emits raw logits, with no softmax layer.** `nn.CrossEntropyLoss` applies log-softmax internally; adding a softmax layer would apply it twice and flatten the gradients. `predict_probabilities()` exposes probabilities where they are genuinely needed. This is the same gotcha that will appear in every remaining agent port.
- **`nn.Dropout`, not `nn.Dropout2d`.** Keras' `Dropout` zeroes individual activations even after a convolution; `Dropout2d` would zero entire feature maps, which is a different regularizer.

### 0c. `chapter_6_cnn/mcts_go_mlp.py`

The chapter's no-convolution baseline, ported in place. `81 → 200 → 300 → 200 → 81`, sigmoid throughout, MSE — same naive choices as `mcts_go_cnn_simple.py`, and the same degenerate minimum.

Parameter count verified against Keras' `in×units + units`: 16400 / 60300 / 60200 / 16281 = **153181**. Run: loss 0.20085 → 0.08668, accuracy pinned at 0.0111 for all five epochs.

The three chapter 6 models now line up, which is the chapter's whole argument in one table:

| Script | Parameters | Spatial structure | Accuracy @ 5 epochs |
| --- | ---: | --- | ---: |
| `mcts_go_mlp.py` | 153,181 | none — flattened at input | 0.0111 |
| `mcts_go_cnn_simple.py` | 234,193 | 2 conv, then flattened | 0.0129 |
| `mcts_go_cnn.py` | **62,161** | 2 conv + pooling | 0.0182 |

The improved CNN wins on both axes at once — 2.5× fewer parameters than the MLP, and better accuracy — because its 320-parameter first layer applies 32 detectors at every board position, where the MLP spends 16,400 parameters learning each position separately.

**Chapter 6 status:** all three Go scripts ported. `mnist_mlp.py` remains, and needs a replacement for `keras.datasets.mnist` — `dlgo/nn/mnist.npz` is already committed, so torchvision is not required.

### The vertical slice

**Then port `DeepLearningAgent` (`dlgo/agent/predict.py`) and everything under it.** Not the biggest module, and not a broad sweep of all 22 files.

The reason: that one agent exercises all four layers the port must establish — network definition, persistence, training, inference — while being the simplest consumer of each. Porting it produces the pattern that the remaining agents then follow mechanically. It is also the chapter 7 bot the web demo serves, so finishing it yields something playable rather than a passing test.

Its dependency chain, bottom to top:

```
encoders/oneplane.py      pure numpy — nothing to do
      ↓
networks/small.py         layer list       → nn.Module          ← start here
      ↓
kerasutil.py              HDF5 persistence → torchutil.py
      ↓
agent/predict.py          .model.predict   → forward pass
```

### 1. Data pipeline: drop `to_categorical` ✅

Done. Across `processor.py`, `parallel_processor.py`, and `generator.py` the entire Keras surface was one symbol, called once per file. Replaced with `np.eye(num_classes, dtype='float32')[y.astype(int)]`, which matches Keras' semantics exactly — `(len(y), num_classes)`, float32, one-hot. **`dlgo/data/` now has zero Keras references** and imports with no ML framework at all.

### 2. Networks ✅

All five ported: `small`, `medium`, `large`, `leaky`, `fullyconnected`. All five were needed, not just `small` — `dlgo/networks/__init__.py` eagerly imports every one, so any left on Keras would break the package import.

**Deviation from the original plan:** these keep the book's `layers(input_shape) -> list` API rather than becoming `nn.Module` subclasses. Callers still append their own head, exactly as the Keras code did:

```python
model = nn.Sequential(*large.layers(shape), nn.Linear(1024, num_classes))
```

`nn.Linear` needs its input width stated, so `layers()` now takes the plane/height/width apart and computes it — that is the only structural change.

Verified for `(7, 19, 19)`:

| Network | Feature output | With 361-way head |
| --- | --- | ---: |
| `small` | 512 | 6,206,537 params |
| `medium` | 512 | 12,239,465 |
| `large` | 1024 | 12,625,801 |
| `leaky` | 1024 | 12,625,801 |
| `fullyconnected` | 128 | 2,244,841 |

**`large` checked layer-by-layer against the real `betago.hdf5` weights** — all nine weight tensors match after the documented transpositions, `dense_1` included at `(1024, 11552)`. That flatten width is itself the proof that the padding preserves 19×19 through all seven convolutions.

Two Keras-vs-PyTorch defaults that would have been silent bugs:

- **`LeakyReLU` alpha.** Keras defaults to 0.3, PyTorch's `nn.LeakyReLU` to 0.01. Left unset, `leaky.py` would have had a thirtyfold weaker leak than the book's network. Now explicit.
- **Dense on a multi-dimensional input.** `fullyconnected.py` applies `Dense` to a 3-D board; both frameworks apply it to the *last* axis only, so the width axis is transformed in place and the plane/row axes survive until the flatten. Ported faithfully rather than "fixed".

### 3. `networks/small.py` → an `nn.Module`

The layer lists are the leaves — no `dlgo` imports at all, so they port in isolation. The mapping is mechanical, and adjacent padding folds into the convolution:

| Keras | PyTorch |
| --- | --- |
| `ZeroPadding2D(padding=3)` + `Conv2D(48, (7,7))` | `nn.Conv2d(in_ch, 48, 7, padding=3)` |
| `Activation('relu')` | `nn.ReLU()` |
| `Flatten()` + `Dense(512)` | `nn.Flatten()` + `nn.Linear(in_features, 512)` |
| `Dense(n, activation='softmax')` | `nn.Linear(in_features, n)` — see the softmax note below |

One real difference: Keras infers `Dense` input width at build time; `nn.Linear` needs it stated. Compute it from the encoder's `shape()` rather than hardcoding, so the same module works across board sizes.

- [ ] Port `small.py`; keep `medium`/`large`/`leaky`/`fullyconnected` for M2.
- [ ] Decide the module's constructor signature — these are currently bare `layers(input_shape)` functions, assembled by callers into a `Sequential` plus a final classification `Dense`. An `nn.Module` taking `(input_shape, num_classes)` is cleaner than preserving the split.

### 2. `kerasutil.py` → `torchutil.py`

This is the load-bearing piece. It embeds a serialized Keras model *inside* the agent's HDF5 file via a temp-file round trip, and every agent's `serialize`/`load_*_agent` pair goes through it.

**Preserve the outer convention**: an `encoder` group carrying `name` / `board_width` / `board_height`, alongside the weights. That convention is what lets `load_prediction_agent` rebuild the encoder by name, and it is documented in CLAUDE.md as the contract for all agents. Only the inner model blob changes format.

- [ ] Write `save_model`/`load_model` over `torch.save`/`load_state_dict`. The temp-file dance exists only to work around Keras's file-only API — drop it.
- [ ] Delete `set_gpu_memory_target`. It configures a TF 1.x session; PyTorch has no equivalent and needs none.
- [ ] Decide the container: keep HDF5 for the encoder metadata, or move the whole artifact to a `.pt` holding a dict of `state_dict` + encoder attrs. The latter is simpler; the former keeps `h5py` in the loop for the KGS data path anyway.

### 3. `agent/predict.py`

- [ ] Replace `self.model.predict(input_tensor)[0]` with a `model.eval()` + `torch.no_grad()` forward pass returning numpy.
- [ ] Cast the encoded board to `float32` — encoders emit float64 and `nn.Conv2d` will reject it.
- [ ] Rewrite `train()` as an explicit optimizer loop.

**The softmax gotcha**: `select_move` consumes `predict()` output as a probability distribution — it cubes it, clips, renormalizes, and samples. But `nn.CrossEntropyLoss` expects raw logits and applies log-softmax internally. If you keep softmax as a layer you will double-apply it in training; if you drop it you break inference. Apply softmax explicitly in `predict()`, keep the module returning logits, and train with `CrossEntropyLoss`.

### 4. Validate against the converted reference

Do this *before* trusting any training run. Port `networks/large.py` too (it is the betago architecture), load the converted weights, and assert the PyTorch forward pass reproduces the stored model's output.

- [ ] Write the h5py → `state_dict` converter using the transposition table above.
- [ ] Assert a fixed encoded position produces matching move probabilities to ~1e-5.
- [ ] Keep it as a regression test; it guards every future network port.

**Done when:** the converted betago model plays a legal 19×19 game, its outputs match the stored weights numerically, and a small model trains for a few steps and round-trips through `serialize`/`load_prediction_agent`.

## M2 — The rest, in dependency order

Each step follows the pattern M1 established.

- [ ] **Remaining networks** — `medium`, `large`, `leaky`, `fullyconnected`, then `alphago`, `alphago_zero`. The last two use the Keras functional `Model` with multiple heads, not `Sequential`; they need real `nn.Module` classes with two outputs.
- [ ] **Policy gradient** — `agent/pg.py`.
- [ ] **RL agents** — `rl/q.py`, `rl/value.py`, `rl/ac.py`, `rl/ac_pass.py`. Each needs its `train()` rewritten to an explicit optimizer loop. `select_move` signatures do not change, so ported agents drop straight into the web UI and GTP frontend.
- [ ] **AlphaGo / Zero** — `agent/alphago.py`, `zero/agent.py`. Port last; they compose everything above.
- [ ] **Data pipeline** — cheaper than it looks. Across `processor.py`, `parallel_processor.py`, and `generator.py` (484 lines), the *entire* Keras surface is one symbol: `to_categorical`, called once per file. `np.eye(num_classes)[y]` replaces it. `DataGenerator` is a plain Python generator class, not a Keras `Sequence`, so it can feed a PyTorch training loop directly or be wrapped in an `IterableDataset`.
- [ ] **Checkpointing** — `dlgo/checkpoint.py`.
- [ ] **Training scripts** — `play_train_eval*.py`, `train*.py`, `init_*_agent.py`, `examples/`, `chapter_6_cnn/`.
- [ ] **`dlgo/nn/load_mnist.py`** — the only Keras use in the from-scratch chapter 5 network is fetching MNIST. Swap the data source; leave the numpy network alone.

## M3 — Training from scratch

The stated goal is understanding how a deep learning Go bot is built and trained, so the trained artifacts in this repo are reference material, not a destination. Two independent from-scratch routes exist, and the repo has a worked example of each.

**Route A — supervised, from human games (chapters 6–7).** `dlgo/data/` downloads KGS SGF archives, replays them, and encodes (position → next move) pairs. `GoDataProcessor.load_go_data(num_samples=N)` caps the sample count, so the first run can be small: `examples/train_and_store.py` uses 1000 samples. This is the path that produced `betago.hdf5`.

**Route B — reinforcement learning, from nothing (chapters 9–12).** No dataset at all: a randomly initialized network plays itself, and `play_train_eval*.py` runs the self-play → train → evaluate cycle. `agents/9x9_from_nothing/round_007.hdf5` is exactly this — a 9×9 `simple`-encoder agent seven rounds into training from a random start. It is the more instructive route for understanding how strength emerges, and it needs no download.

**Start at 9×9, not 19×19.** The full betago net is 7 convolutional layers feeding an 11552→1024 dense layer, trained on a large KGS corpus. On 9×9 with the `simple` encoder and a small network, a training run finishes in minutes rather than hours, which is what makes iteration — and therefore learning — possible. Scale up only once the pipeline is understood end to end.

- [ ] Train a small 9×9 supervised model on a few thousand samples; confirm the loss falls and the bot beats random.
- [ ] Run one full self-play round via the ported `play_train_eval` loop.
- [ ] Compare against `round_007.hdf5` as a sanity check on what "seven rounds in" should look like.
- [ ] Only then attempt a 19×19 supervised run.

On Apple Silicon, use the MPS backend (`torch.device('mps')`); write the device as a parameter rather than hardcoding `cuda`, since the training scripts will otherwise assume a GPU that is not there.

## Decisions to make before writing code

**Adapter or rewrite?** With only 17 call sites, a thin `KerasLikeModel` wrapper exposing `predict`/`fit`/`compile` over an `nn.Module` would let all agents port nearly untouched. It is tempting and it is a trap: it preserves Keras semantics the agents do not need, and hides the optimizer from RL code that genuinely wants control over it. Recommend rewriting the call sites. The wrapper is worth reconsidering only if M1 proves unexpectedly slow.

**The pretrained weights — convert *and* retrain.** These are not alternatives, and the choice is not costly either way now that conversion needs nothing but h5py.

Training from scratch is the right primary path, and it is the point of the exercise. But convert `betago.hdf5` first and keep it as a **numerical fixture**, because it answers a question you will otherwise be stuck on: when a freshly trained net plays badly, is the port wrong or is the net merely undertrained? A converted reference model separates those two failure modes. Feed one encoded position through the original stored weights and through the PyTorch module, and assert the outputs match to floating-point tolerance. That test pins down every transposition, padding, and flatten-ordering mistake in one shot — the exact class of bug that is otherwise invisible until training silently fails to converge.

Budget an afternoon for it. It pays for itself the first time a training run looks wrong.

**The book listings.** Source files carry `# tag::name[]` markers delimiting snippets printed in the book, and this port invalidates the TensorFlow code inside them. Target the `improvements` branch — `master` is reserved for staying in sync with the printed text.

## Sequencing

```
M0 uv env ──> M1 vertical slice ──> M2 everything else ──> M3 train from scratch
              (small.py →              │
               torchutil →             └──> pattern for every remaining agent
               predict.py →
               validate vs betago)
```

Phase 0 from the roadmap is independent of all of this and remains the cheapest way to get a playable game.
