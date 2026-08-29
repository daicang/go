# Deep Learning and the Game of Go - text index

This directory is a UTF-8, layout-preserving text extraction of the repository's `Deep_learning_and_the_game_of_Go.pdf`. Each chapter is separate so book-aligned implementation work can search and read only the relevant chapter.

The `.txt` files are generated reference material. Preserve the PDF as the authoritative source for figures and any layout that did not survive text extraction.

## Current project position

| Book section | Repository status |
| --- | --- |
| Chapter 3 - Go engine | Implemented; remaining rule and hash hardening is in progress |
| Chapter 4 - MCTS | Implemented but needs focused tests and benchmarking |
| Chapter 5 - scratch neural network | Partially implemented |
| Chapter 6 - Go neural network | One-plane encoder started; PyTorch pipeline not started |
| Chapters 7-14 | Not started |
| Web UI | Additional project track; see the main roadmap |

For the implementation plan and checked TODOs, see [the project roadmap](../doc/ROADMAP.md).

## Chapters

| Chapter | Text file | Main implementation focus |
| --- | --- | --- |
| 1. Toward deep learning | [01-toward-deep-learning.txt](01-toward-deep-learning.txt) | Machine-learning foundations |
| 2. Go as a machine-learning problem | [02-go-as-a-machine-learning-problem.txt](02-go-as-a-machine-learning-problem.txt) | Go rules, scoring, and AI framing |
| 3. Implementing your first Go bot | [03-implementing-your-first-go-bot.txt](03-implementing-your-first-go-bot.txt) | Board, strings, captures, ko, random bot, Zobrist hashing |
| 4. Playing games with tree search | [04-playing-games-with-tree-search.txt](04-playing-games-with-tree-search.txt) | Minimax and MCTS |
| 5. Getting started with neural networks | [05-getting-started-with-neural-networks.txt](05-getting-started-with-neural-networks.txt) | NumPy neural network and MNIST |
| 6. Designing a neural network for Go data | [06-designing-a-neural-network-for-go-data.txt](06-designing-a-neural-network-for-go-data.txt) | Encoders, generated data, dense and convolutional policies |
| 7. Learning from data | [07-learning-from-data.txt](07-learning-from-data.txt) | SGF processing and supervised policy learning |
| 8. Deploying bots in the wild | [08-deploying-bots-in-the-wild.txt](08-deploying-bots-in-the-wild.txt) | Prediction agent, web frontend, and GTP |
| 9. Learning by practice | [09-learning-by-practice.txt](09-learning-by-practice.txt) | Experience collection and self-play |
| 10. Policy gradients | [10-policy-gradients.txt](10-policy-gradients.txt) | Policy-gradient reinforcement learning |
| 11. Value methods | [11-value-methods.txt](11-value-methods.txt) | Q-learning |
| 12. Actor-critic methods | [12-actor-critic-methods.txt](12-actor-critic-methods.txt) | Advantage and actor-critic learning |
| 13. AlphaGo | [13-alphago.txt](13-alphago.txt) | Policy/value networks combined with tree search |
| 14. AlphaGo Zero | [14-alphago-zero.txt](14-alphago-zero.txt) | PUCT, residual policy/value network, and self-play |

## Other sections

- [Front matter and table of contents](00-front-matter.txt)
- [Part 1 - Foundations](part-1-foundations.txt)
- [Part 2 - Machine learning and game AI](part-2-machine-learning-and-game-ai.txt)
- [Part 3 - Greater than the sum of its parts](part-3-greater-than-the-sum-of-its-parts.txt)
- [Appendix A - Mathematical foundations](appendix-a-mathematical-foundations.txt)
- [Appendix B - Backpropagation](appendix-b-backpropagation.txt)
- [Appendix C - Go programs and servers](appendix-c-go-programs-and-servers.txt)
- [Appendix D - AWS](appendix-d-aws.txt)
- [Appendix E - Online Go Server](appendix-e-online-go-server.txt)
- [Index](index.txt)

## How to use the text

Search one chapter when the current task is known:

```bash
rg -n -C 4 "compute_game_result|area scoring" book_text/02-go-as-a-machine-learning-problem.txt
rg -n -C 4 "Monte Carlo tree search|UCT" book_text/04-playing-games-with-tree-search.txt
```

Search the complete book when the location is unknown:

```bash
rg -n -C 3 "experience collector" book_text/*.txt
```

Text was extracted with Poppler's `pdftotext` using UTF-8, `-layout`, and `-nopgbrk`. The layout option retains code indentation and tables where possible; figures remain available only in the source PDF.
