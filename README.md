# AlphaZero for Janggi

An AlphaZero-style program for Janggi (Korean chess): C++ rules and search, batched self-play on GPU, training in PyTorch.

| Path | Content |
|---|---|
| `cpp/position.hpp` | Rules: bitboards, line-attack tables, legal moves, repetitions, scoring |
| `cpp/mcts.hpp` | Batched PUCT search, thread pool, self-play and match pools |
| `azero/` | Network, GPU evaluator, self-play worker, learner, arena, terminal play, benchmark |
| `slurm/` | Job scripts for the cluster |
| `janggi/` | The original pure-Python rules: slow, kept as a reference for the tests |
| `data/` | 53k real games and the scripts that produced them |

## Install

[uv](https://docs.astral.sh/uv/) and a C++20 compiler are needed.

```bash
uv sync --extra cpu     # laptop
uv sync --extra gpu     # machine with an NVIDIA GPU
uv run --no-sync pytest -n 8
```

`uv sync` rebuilds the engine when `cpp/` changes. In jobs, use `uv run --no-sync`, so that several jobs never modify the shared environment at once.

## Train

A run is a directory `runs/<name>`. The learner publishes networks in `nets/`; self-play workers load the latest one and write positions in `selfplay/`. All processes can be killed and restarted at any time, and workers can be added while the run is in progress.

Training starts from a network trained on the human games, then uses self-play only (see "Why start from human games"). On the cluster:

```bash
slurm/setup.sh                                                                                  # once
sbatch --job-name=janggi-bench --gres=gpu:nvidia_h100_nvl:1 slurm/bench.slurm                   # speed and duration

uv run --no-sync python -m azero.human_games                                                    # once, on CPU
sbatch --job-name=janggi-pretrain --gres=gpu:nvidia_l4:1 slurm/pretrain.slurm                   # runs/human/net.pt

# once the pretraining is finished:
mkdir -p runs/main/{nets,selfplay,games}  # before submitting: NFS clients can miss a directory created later
sbatch --job-name=janggi-main-learner --gres=gpu:nvidia_h100_nvl:1 slurm/learner.slurm main --init runs/human/net.pt
sbatch --job-name=janggi-main-play --gres=gpu:nvidia_l4:1 --array=1-4 slurm/selfplay.slurm main # more workers
sbatch --job-name=janggi-main-ladder --gres=gpu:nvidia_l4:1 slurm/ladder.slurm main             # Elo curve
```

To extend a finished run, submit the learner again with a larger `--positions`, then the workers: `slurm/learner.slurm main --positions 100e6`. The learning rate goes back up to its place on the longer schedule, so the strength may dip at first.

To continue with a bigger network, train it on the last games of a run, then start a new run from it:

```bash
mkdir -p runs/big/{nets,selfplay,games}
sbatch --job-name=janggi-big-init --gres=gpu:nvidia_h100_nvl:1 --mem=40G slurm/pretrain.slurm \
  --selfplay runs/main --blocks 15 --channels 192 --out runs/big/init.pt
# once it is finished:
sbatch --job-name=janggi-big-learner --gres=gpu:nvidia_h100_nvl:1 slurm/learner.slurm big --init runs/big/init.pt
```

The first network of the run is the supervised one, so the ladder shows the progress over human play. Without `--init`, training starts from zero. The network size is chosen at pretraining (`--blocks`, `--channels`).

Progress: `grep "^train" outputs/slurm/janggi-main-learner_*.out`, also in `runs/main/train.jsonl`.

On a single machine, `python -m azero.train --run runs/small --solo` alternates self-play and training.

## Evaluate and play

```bash
uv run --no-sync python -m azero.arena runs/main/nets/A.pt runs/main/nets/B.pt --games 200
uv run --no-sync python -m azero.arena runs/main/nets/A.pt material       # baseline: search on material only
uv run --no-sync python -m azero.play runs/main/nets/A.pt --color blue     # in the terminal
uv run --no-sync python -m azero.web runs/main/nets/A.pt                   # in the browser
```

On the cluster, `sbatch --job-name=janggi-web --gres=gpu:nvidia_l4:1 slurm/web.slurm runs/main/nets/A.pt` starts the web board. Its log gives the SSH tunnel to open and the address, which contains a secret key.

Against [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) with its Janggi network, at several strengths (positions searched per move):

```bash
slurm/setup_fish.sh    # once: builds it in engines/
sbatch --job-name=janggi-fish --gres=gpu:nvidia_l4:1 slurm/fish.slurm runs/main/nets/A.pt --nodes 1000 10000 100000
```

It applies bikjang whatever the points, unlike our rules, so it plays its `janggimodern` variant (no bikjang) until both sides have fewer than 30 points, then `janggi`.

## How the GPU is kept busy

Games are split into groups (3 by default). While the GPU evaluates the batches of some groups, C++ threads advance the trees of another one, reading and writing pinned memory directly. There is one process per GPU and no serialization. Positions are sent as 90 bytes and only the priors of legal moves come back. In the worker's log, `cpu_waits_for_gpu` near 0% means that the CPU is the bottleneck: add `--threads` (and `--cpus-per-task`) or use fewer leaves.

## Differences with AlphaZero

- Playout cap randomization (from KataGo): 25% of the moves get a full search (600 simulations) and are used for training; the others get 100. `--full-prob 1 --full-sims 800` restores the original scheme.
- Networks are not gated by matches; the learner publishes regularly, as in AlphaZero. Use the ladder to follow the strength.
- Squeeze-and-excitation blocks, AdamW, and no resignation by default. `--resign 0.95` enables it, except in 10% of the games, where `false_resign` in `games/*.jsonl` shows the mistakes.

## Rules implemented

The points system of the [Korea Janggi Association](http://www.kja.or.kr/business/business5.php), used in matches: there is no draw.

- Red has 1.5 extra points. A game that does not end by checkmate is decided on points.
- A player may pass at any time out of check. Two passes in a row end the game on points; this comes from the [Korea Janggi Federation](https://www.kojf.net/theme/sample30/html/content03.php), as the Association does not say how such a game ends.
- Bikjang (facing generals): the opponent must break the contact, otherwise the game ends on points. It only counts when both sides have fewer than 30 points (without the 1.5), or when the general made the contact by capturing.
- Creating a position for the third time is illegal. When both sides have fewer than 30 points it is allowed, and ends the game on points.
- To bound self-play, games are also decided on points after 200 plies (`--max-ply`).

Simplifications: a bikjang is called automatically, and a check must be answered even during a bikjang. Moves and endings are tested against Fairy-Stockfish.

## Why start from human games

The recipe is that of AlphaGo and, for chess variants, [CrazyAra](https://www.frontiersin.org/articles/10.3389/frai.2020.00024): supervised training first, then reinforcement learning on self-play games only. [Gehrke (2021)](https://ml-research.github.io/papers/gehrke2021assessing.pdf) compared both starts on King of the Hill chess with 4 GPUs. The run from zero needed 20 of its 80 updates to reach the supervised network, and stayed about 200 Elo below the run that started from it. With far more compute, AlphaGo Zero did better from zero, so human games save time but are not needed in principle.

- The value loss has a weight of 0.01 during pretraining, as in AlphaGo Zero's supervised baseline and CrazyAra: a game has a single result, which the network would memorize.
- With `--init`, the peak learning rate is 3e-4 instead of 1e-3.

## References

- [AlphaGo Zero](https://www.nature.com/articles/nature24270), [AlphaZero](https://arxiv.org/abs/1712.01815)
- [KataGo: Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)
- Networks trained with the first version of this project (commit `5884af5`) are not compatible with this one.
