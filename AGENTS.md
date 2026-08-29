# AGENTS.md — Deep Learning and the Game of Go

## Repo layout
- The root is the book’s GitHub Pages site (`_config.yml` for Jekyll).  
- All library code, examples, and runnable scripts live under `code/`.
- The Python package is `dlgo`, rooted at `code/dlgo/`.

## Working in `code/`
- `setup.py` and `requirements.txt` are inside `code/`, not at the repo root.  
  To install the package locally: `cd code && pip install -e .`
- Many entry-point scripts sit directly in `code/` (e.g. `train.py`, `web_demo.py`, `human_v_bot.py`, `mcts_go.py`). They are run as ordinary Python scripts, not via installed console entry points.
- `code/package.json` and `gtp2ogs.js` are a Node wrapper for Online-Go.com. There are no tests for it.

## Tests
- Tests are plain `unittest` files named `*_test.py` (e.g. `dlgo/goboard_test.py`, `dlgo/goboard_fast_test.py`, `dlgo/scoring_test.py`).
- CI (`.travis.yml`) runs them from inside `code/` with:
  ```bash
  cd code
  nosetests . --with-coverage
  ```
- You can also run a single test module with:
  ```bash
  cd code
  python -m unittest dlgo.goboard_test
  ```

## Dependencies & environment
- `setup.py` pins a legacy stack:
  - `numpy <= 1.14.5`
  - `keras == 2.2.2`
  - `tensorflow >= 1.10.1`
- The Travis config creates a Conda environment with Python 3.4 and installs those deps before running `python setup.py install`.  
  Expect modern Python/TensorFlow versions to be incompatible.

## Branches & PRs
- `master` is reserved for bug fixes that must stay in sync with the printed book.
- `improvements` is the target branch for performance improvements, simplifications, or new functionality that would alter the book text.
- There are also per-chapter branches (e.g. `chapter_3`, `chapter_4`) used to publish code samples.  
  `code/sync_code.sh` is the maintainer script that pushes selective files to those branches; it depends on unpublished env vars (`DLGO_HOME`, `DLGO_SECRET_HOME`).

## Gotchas
- Large `.hdf5` model files (e.g. `agents/betago.hdf5`, `test_alphago_*.h5`) are tracked in Git. Do not commit new large binaries without checking `.gitignore`.
- `code/zero_test.py` is a quick smoke script, not a unit test.
- `code/Dockerfile` builds the web demo; its `ENTRYPOINT` hard-codes `web_demo.py` with specific agent paths.
