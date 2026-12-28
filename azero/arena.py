"""Matches between networks. Both sides play each starting setup, once with each color.

    python -m azero.arena runs/main/nets/net_00010000.pt material --games 200
    python -m azero.arena --ladder runs/main --every 10      # Elo curve of a run (resumable)

"material" is the baseline without network: uniform priors and point difference as value.
"""
import argparse
import json
import math
from pathlib import Path

from azero import _engine as E
from azero.evaluator import MaterialEvaluator, NetEvaluator
from azero.net import list_nets, load_net
from azero.selfplay import available_cpus, default_device


def match(a, b, games=200, sims=200, device="cpu", threads=1, seed=0, temperature_plies=12, max_ply=200, leaves=4):
    """Returns the score of `a` (share of games won) and the game records."""
    c = E.Config()
    c.full_sims = c.fast_sims = sims
    c.temperature_plies, c.max_ply, c.leaves = temperature_plies, max_ply, leaves
    pool = E.GamePool(c, games=games + games % 2, threads=threads, match=True, seed=seed)
    players = [MaterialEvaluator(pool.capacity) if str(x) == "material"
               else NetEvaluator(load_net(x)[0], device, pool.capacity) for x in (a, b)]
    while not pool.all_over():
        for i, player in enumerate(players):
            player.wait(0)
            player.submit(0, pool.step(i, *player.slots[0].arrays))
    records = pool.drain()[1]
    wins = sum((r["winner"] == 0) == r["net0_is_blue"] for r in records)
    return wins / len(records), records


def elo(score, games):
    """Elo difference and its 95% margin, with half a game added on each side to stay finite."""
    s = (score * games + 0.5) / (games + 1)
    diff = 400 * math.log10(s / (1 - s))
    margin = 1.96 * 400 / math.log(10) / math.sqrt((games + 1) * s * (1 - s))
    return diff, margin


def ladder(run, every, **kw):
    """Each selected network plays the previous one; ratings accumulate from 0 for the first network."""
    log = Path(run, "ladder.jsonl")
    done = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    nets = {n.name: n for n in list_nets(run)}
    previous, rating = (done[-1]["net"], done[-1]["elo"]) if done else (next(iter(nets)), 0.0)
    for name in list(nets)[::every]:
        if name <= previous:
            continue
        score, records = match(nets[name], nets[previous], **kw)
        diff, margin = elo(score, len(records))
        rating += diff
        row = dict(net=name, against=previous, score=round(score, 4), diff=round(diff), margin=round(margin), elo=round(rating))
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ladder", row, flush=True)
        previous = name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("players", nargs="*", help="two network files, or 'material'")
    p.add_argument("--ladder", metavar="RUN")
    p.add_argument("--every", type=int, default=10, help="use one network out of N")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--max-ply", type=int, default=200, help="use the value of the training run")
    p.add_argument("--threads", type=int, default=available_cpus())
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    kw = dict(games=a.games, sims=a.sims, threads=a.threads, device=a.device, seed=a.seed, max_ply=a.max_ply)
    if a.ladder:
        return ladder(a.ladder, a.every, **kw)
    if len(a.players) != 2:
        p.error("give two players, or --ladder RUN")
    score, records = match(*a.players, **kw)
    diff, margin = elo(score, len(records))
    blue = sum(r["winner"] == 0 for r in records) / len(records)
    print(f"{a.players[0]} scores {score:.1%} in {len(records)} games: Elo {diff:+.0f} ± {margin:.0f} "
          f"(Blue wins {blue:.0%}, {sum(r['plies'] for r in records) / len(records):.0f} plies per game)")


if __name__ == "__main__":
    main()
