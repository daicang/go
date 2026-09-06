# Web UI Milestones

Detail for goal #2 in [the roadmap](ROADMAP.md). Four milestones, ordered so each one runs before the next begins.

The backend is in better shape than the frontend. `dlgo/httpfrontend/server.py` is 67 lines exposing one endpoint, `POST /select-move/<bot_name>`, and it is **stateless**: every request rebuilds the game by replaying the client's full move list into a fresh `GameState`. Keep that design — it makes the server cheap to reason about, and every milestone below fits inside it.

Nearly everything these milestones need already exists in `dlgo` and is simply never called from the web path:

| Need | Already available |
| --- | --- |
| Reject an illegal move | `GameState.is_valid_move(move)` |
| Detect game end | `GameState.is_over()` — two passes, or a resignation |
| Score a finished game | `scoring.compute_game_result(game_state)` → `GameResult` |
| Render the result | `str(GameResult)` → `'B+7.5'`; also `.winner`, `.winning_margin` |

## M1 — Fix the broken files

Nothing else can be tested until the no-ML server actually starts. Two independent faults block it.

**Fault 1 — wrong argument type.** `web_mcts.py` passes a bare agent where a dict is expected:

```python
bot = mcts.MCTSAgent(700, temperature=1.4)
web_app = httpfrontend.get_web_app(bot)     # get_web_app does bot_map[bot_name]
```

`MCTSAgent` has no `__getitem__`, so the first move request raises `TypeError`. `web_random_bot.py` and `web_demo.py` both pass `{'name': agent}` correctly; `web_mcts.py` is the odd one out.

**Fault 2 — the import chain.** `web_mcts.py` imports `dlgo.mcts`, which does `from dlgo import agent`, whose `__init__.py` starts with `from .alphago import *` → `kerasutil` → `h5py`/`keras`/`tensorflow`. None of that installs on Python 3.14, and MCTS needs none of it. This is Phase 0 in the roadmap — **M1 depends on it**.

- [ ] Land roadmap Phase 0 (lazy re-exports in `dlgo/agent/__init__.py`) so `dlgo.mcts` imports without the ML stack.
- [ ] Fix `web_mcts.py` to pass `{'mcts': bot}`.
- [ ] Install Flask; confirm `web_mcts.py` serves a full human-vs-MCTS game on 5x5 in the browser.
- [ ] Check `web_random_bot.py` — it builds the app at module scope with no `main()`, so confirm how it is meant to be launched.
- [ ] Collapse the five near-identical static pages into one parameterized page. Diffing `play_mcts_55.html` against `play_predict_19.html`, the only real differences are a CSS transform, a label, `BOARD_SIZE`, `colnames`, and the hardcoded `fetch('/select-move/mcts')`. Five copies of 266 lines means every later milestone otherwise has to be written five times.

**Done when:** `python web_mcts.py` serves a playable game, from a single static page, with no ML dependencies installed.

## M2 — Player can resign

The wire protocol already carries `'resign'`, and the server already translates it back into `Move.resign()` during replay. The bot can resign. The human has no way to, because the only input on the page is a canvas click.

- [ ] Add a resign control to the shared page.
- [ ] On click, append `'resign'` to the move record and stop accepting board input.
- [ ] Show the outcome and offer a new game. `resetGame()` already exists and clears the record.
- [ ] Decide whether resignation needs a server round trip at all. It does not, strictly — the client knows the game is over. But posting it keeps the server's replayed state truthful, which M4 will depend on.

**Done when:** the human can resign, the board locks, and the result is displayed.

## M3 — Game end and scores

**A pass control is a prerequisite.** `is_over()` returns true on a resignation or *two consecutive passes* — so without a pass button, a human can never reach a scored ending. This milestone therefore includes pass, even though only resignation was called out.

- [ ] Add a pass control alongside resign; append `'pass'` to the record.
- [ ] Have the server report game state in its response: add `game_over`, and when over, the result string and per-player scores from `compute_game_result`.
- [ ] Lock the board and show the final score when the game ends.
- [ ] Display the running capture counts. The client already tallies them in `node.info.captures` and never shows them.
- [ ] Add a move history panel from the existing `record` array.

### Caveat: the scorer does not remove dead stones

`evaluate_territory` says so in its own docstring — it counts any region surrounded by one color as that color's territory and *"makes no attempt to identify even trivially dead groups."* Every dead stone still on the board counts as a live stone for its owner, and the territory it sits in is scored as neutral rather than the opponent's.

Consequence: scores are correct only if both players clean up before passing. Against MCTS on 5x5 that is mostly tolerable; on a real board it will produce visibly wrong results. Options, in increasing cost: display the score with an explicit "no dead-stone removal" caveat; let players mark dead stones in the UI before scoring; or implement dead-group detection. Pick one deliberately rather than shipping a silently wrong number.

Also note `compute_game_result` hardcodes `komi=7.5`. Fine as a default; make it a parameter if the UI ever offers board-size or ruleset choices.

**Done when:** a game reaches a natural end by two passes, and the UI shows a final score with the dead-stone limitation handled explicitly.

## M4 — Server-side move validation

Today the server trusts the client completely. It replays whatever move list arrives and never asks whether any of it was legal. Rules are enforced entirely in the browser by `jboard.playMove()` — **JGO's rules engine, not dlgo's**. Two independent rule implementations govern one game, and the authoritative one is the one running on the client.

The stateless design makes the fix natural: the server already replays every move on every request, so validation is a check inside a loop it is already running.

- [ ] Call `is_valid_move` on each move during replay; reject the request on the first invalid one.
- [ ] Define an error response. The endpoint currently always returns 200 with `{bot_move, diagnostics}`; it needs a failure shape carrying which move index was rejected and why.
- [ ] Handle that response on the client — roll back the rejected stone and restore the turn.
- [ ] Reject moves arriving after `is_over()` is true.

### Expect the two rule engines to disagree

This is the interesting part of M4, not an edge case. `dlgo` enforces **full board-state superko** — `does_move_violate_ko` hashes the resulting position with Zobrist and checks it against every previous state in the game. JGO enforces simple ko. So there are positions JGO permits that dlgo will reject, and the client will suddenly start getting errors for moves it believed were fine.

Decide which engine is authoritative. Making the server authoritative is the right call — it is the one whose rules the bots actually play by — but it means the client must be able to take back a move it already rendered, which is why the rollback task above is not optional.

- [ ] Optionally, expose `legal_moves()` so the client can gray out illegal points instead of discovering them by rejection.

**Done when:** a hand-crafted request containing an illegal move is rejected with a useful error, and the browser recovers cleanly.

## Sequencing

```
Phase 0 (roadmap) ──> M1 fix ──> M2 resign ──> M3 end + scores ──> M4 validation
```

M2 and M3 are frontend-led with small server additions; M4 is the one that changes where authority lives, so it goes last — by then there is a working game to regression-test it against.
