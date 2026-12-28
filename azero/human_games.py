"""Converts the real games (data/*.txt) to training data for azero.pretrain.

    python -m azero.human_games          # writes runs/human/{train,validation}, under a minute
"""
import argparse
from pathlib import Path

import numpy as np

from azero import _engine as E
from azero.data import save_chunk

SETUPS = ["won", "sang", "yang", "gwee"]
DATA = Path(__file__).parents[1] / "data"


def raw_games(path):
    game = []
    for line in Path(path).read_text().splitlines() + [""]:
        if line.strip():
            game.append(line.strip())
        elif game:
            yield game
            game = []


def parse(game):
    """Returns (initial position, moves). Two formats, distinguished by their first line."""
    if "/" in game[0]:  # game_data2.txt: FEN, then moves
        pos, moves, top_down = E.Position.from_fen(game[0]), game[1:], False
    else:
        # game_data.txt (gibo): two setups, then moves. Ranks are counted from Red's side, and Red's
        # setup is named from Red's point of view: its asymmetric names are swapped compared to ours.
        blue, red = SETUPS.index(game[0]), SETUPS.index(game[1])
        pos, moves, top_down = E.Position(blue, {1: 3, 3: 1}.get(red, red)), game[2:], True
    out = []
    for m in moves:
        if m == "XXXX":
            out.append(E.PASS)
            continue
        r1, f1, r2, f2 = map(int, m)
        if top_down:
            r1, r2 = 9 - r1, 9 - r2
        a, b = r1 * 9 + f1, r2 * 9 + f2
        out.append(E.PASS if a == b else a * 90 + b)
    return pos, out


def positions(game, max_ply):
    """Encoded positions of a game, up to its end. The side to move after the last line lost."""
    pos, moves = parse(game)
    loser = (pos.stm + len(moves)) % 2
    while moves and moves[-1] == E.PASS:  # only there to tell who lost
        moves.pop()
    for m in moves:
        # The players sometimes used other rules (mostly repetitions): stop there.
        if pos.winner(max_ply) >= 0 or m not in pos.legal_moves():
            return
        board, scalars = pos.encode(max_ply)
        yield board, scalars, -1 if pos.stm == loser else 1, E.policy_index(pos.stm, m)
        pos.play(m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/human", help="default: %(default)s")
    p.add_argument("--max-ply", type=int, default=200)
    p.add_argument("--validation", type=float, default=0.02, help="share of the games kept for validation")
    p.add_argument("--limit", type=int, help="number of games per file")
    a = p.parse_args()
    games = [g for f in ("game_data.txt", "game_data2.txt") for g in list(raw_games(DATA / f))[:a.limit]]
    games = [list(g) for g in dict.fromkeys(map(tuple, games))]  # a duplicate could be in both splits
    np.random.default_rng(0).shuffle(games)
    split = int(len(games) * a.validation)
    for name, part in (("validation", games[:split]), ("train", games[split:])):
        folder = Path(a.out, name)
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise SystemExit(f"{folder} is not empty")
        rows, chunk = [], 0
        for i, game in enumerate(part):
            rows += positions(game, a.max_ply)
            if len(rows) > 500_000 or i == len(part) - 1:
                boards, scalars, z, index = zip(*rows)
                one = np.ones(len(z))
                path = save_chunk(folder, dict(
                    boards=np.stack(boards), scalars=np.stack(scalars), z=np.array(z, np.int8),
                    q=np.array(z, np.float32), policy_len=one.astype(np.int32),
                    policy_index=np.array(index, np.uint16), policy_visits=one.astype(np.uint16)), "human", chunk)
                print("wrote", path, flush=True)
                rows, chunk = [], chunk + 1


if __name__ == "__main__":
    main()
