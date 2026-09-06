# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repo layout

The repo root is the book's Jekyll GitHub Pages site (`_config.yml`, `README.md`, images). **All code lives under `code/`** — including `setup.py` and `requirements.txt`. The Python package is `dlgo`, rooted at `code/dlgo/`.

`book/` holds a per-chapter UTF-8 text extraction of `book/Deep_learning_and_the_game_of_Go.pdf`, so book-aligned work can search and read only the relevant chapter (`book/03-implementing-your-first-go-bot.txt`, etc.) instead of the whole PDF. The `.txt` files are generated; the PDF stays authoritative for figures and any layout that did not survive extraction. `interactive/` is the standalone JGO-based HTML demos (ladders, life-and-death, ko) used by the site — unrelated to the `dlgo` package.

## Commands

All commands run from `code/`:

```bash
pip install -e .                      # install the package locally
nosetests . --with-coverage           # full test suite (what CI runs)
python -m unittest dlgo.goboard_test  # single test module
```

Tests are plain `unittest` files named `*_test.py`, colocated with the code they cover (`dlgo/goboard_test.py`, `dlgo/agent/helpers_test.py`, `dlgo/rl/experience_test.py`, ...). `code/zero_test.py` is a smoke script, not a unit test.

Entry-point scripts sit directly in `code/` and are run as ordinary scripts (no console entry points):

```bash
python bot_v_bot.py
python human_v_bot.py
python web_demo.py --predict-agent agents/betago.hdf5   # Flask demo on :5000
python play_train_eval.py --help                        # RL self-play pipeline
```

`code/package.json` + `gtp2ogs.js` are a Node wrapper for Online-Go.com; no tests.

## Dependencies

`setup.py` pins a legacy stack: `numpy<=1.14.5`, `keras==2.2.2`, `tensorflow>=1.10.1` (TF 1.x / standalone Keras). CI builds a Conda env on Python 3.4. Modern Python/TensorFlow will not work without porting; assume TF1-era Keras idioms when reading or writing model code.

## Architecture

The library is layered so each book chapter adds one tier on top of the previous. Understanding these five seams covers most of the codebase:

**1. Game rules — `dlgo/goboard*.py`.** Three interchangeable implementations of the same `Board`/`GameState`/`Move`/`GoString` API, differing only in performance: `goboard_slow.py` (chapter 3, mutable strings), `goboard.py` (adds Zobrist hashing from `zobrist.py`, immutable `GoString` with `frozenset`), and `goboard_fast.py` (adds precomputed neighbor/corner tables). Prefer `goboard_fast` in new code and scripts; the slower ones exist for pedagogy. `gotypes.py` defines `Player`/`Point`; `scoring.py` computes area scoring; `dlgo/ttt/` mirrors the same shape for tic-tac-toe.

**2. Agents — `dlgo/agent/base.py`.** Everything that plays implements one method: `Agent.select_move(game_state) -> Move`. Implementations span the whole book: `naive.py`/`naive_fast.py` (random), `dlgo/minimax/` (minimax, alpha-beta, depth-pruned), `dlgo/mcts/mcts.py`, `predict.py` (supervised policy net), `pg.py` (policy gradient), `dlgo/rl/{q,value,ac}.py`, `alphago.py`, and `dlgo/zero/agent.py`. Because the interface is this narrow, any agent can be dropped into any driver script, the GTP frontend, or the web demo.

**3. Encoders — `dlgo/encoders/base.py`.** Board → numpy tensor. Encoders are resolved *by name at runtime* via `get_encoder_by_name(name, board_size)`, which imports `dlgo.encoders.<name>` and calls its module-level `create(board_size)` function. Any new encoder must provide that `create` function. Planes range from `oneplane` (chapter 6) through `sevenplane`, `simple`, `betago`, to `alphago`.

**4. Model persistence — `dlgo/kerasutil.py`.** Every trainable agent serializes to a single HDF5 file holding both the Keras model *and* the encoder name/board dimensions, via the same paired convention: `agent.serialize(h5file)` writes `encoder` attrs + a `model` group; a module-level `load_*_agent(h5file)` (e.g. `load_prediction_agent`, `load_policy_agent`, `rl.load_q_agent`, `rl.load_ac_agent`, `rl.load_value_agent`) reconstructs the agent by re-instantiating the encoder from its stored name. Follow this pattern for any new agent type. Pretrained artifacts live in `code/agents/` and `code/checkpoints/`.

**5. Reinforcement learning loop — `dlgo/rl/experience.py`.** `ExperienceCollector` records `(state, action, reward, advantage)` per episode; `combine_experience()` merges collectors from parallel workers into an `ExperienceBuffer` that serializes to HDF5 and is consumed by `agent.train(experience, ...)`. `dlgo/zero/experience.py` is the AlphaGo-Zero analogue (stores visit counts instead of actions). The `code/play_train_eval*.py` scripts implement the full self-play → train → evaluate cycle with `multiprocessing`, one variant per RL method (`_q`, `_value`, `_ac`, `_ac_with_passing`); `init_*_agent.py` scripts bootstrap a fresh agent for those loops.

**Supporting pieces:** `dlgo/data/` builds training data from KGS SGF archives (`index_processor.py` downloads, `processor.py`/`parallel_processor.py` encode to `.npy`, `generator.py` streams batches to Keras); `dlgo/gosgf/` is the SGF parser. `dlgo/networks/` holds bare Keras layer-list factories (`small`, `medium`, `large`, `alphago`, `alphago_zero`) kept separate from agents. `dlgo/gtp/` speaks the Go Text Protocol so any agent can face GNU Go or OGS; `dlgo/httpfrontend/` is the Flask + JS board used by `web_demo.py`. `dlgo/nn/` is a from-scratch NumPy neural network for chapter 5 only — unrelated to the Keras path.

## Conventions

- Source files carry `# tag::name[]` / `# end::name[]` markers and numbered `# <1>` callout comments. These delimit the exact snippets included in the printed book — **do not remove or reorder them**, and keep edits inside a tagged region minimal so the book text stays accurate.
- `master` is reserved for bug fixes that keep the code in sync with the printed book. Performance improvements, simplifications, or new functionality that would change the book text target the `improvements` branch. Per-chapter branches (`chapter_3`, ...) publish code samples; `code/sync_code.sh` is the maintainer script that pushes to them (requires unpublished `DLGO_HOME`/`DLGO_SECRET_HOME`).
- Large `.hdf5`/`.h5` model files are tracked in Git (`agents/betago.hdf5`, `test_alphago_*.h5`). Check `.gitignore` before adding new binaries.
- `code/Dockerfile` builds the web demo; its `ENTRYPOINT` hard-codes `web_demo.py` with specific agent paths.
