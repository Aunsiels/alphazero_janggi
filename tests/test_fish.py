import random
from pathlib import Path

import pyffish
import pytest

from azero import _engine as E
from azero import fish as F
from azero.evaluator import MaterialEvaluator

ENGINE = Path(__file__).parents[1] / "engines" / "fairy-stockfish"


def test_openings():
    starts = F.openings(10, 8, 0)
    assert len(starts) == 10 and starts != F.openings(10, 8, 1)
    for pos, moves in starts:
        pos = pos.copy()
        assert len(moves) == 8
        for m in moves:
            pos.play(m)
        assert pos.winner() < 0


@pytest.mark.parametrize("seed", range(4))
def test_position_sent_to_fairy_stockfish(seed):
    """Fairy-Stockfish accepts every move we send, except repetitions, and has the same position as we do."""
    rng, low = random.Random(seed), 0
    for start, moves in F.openings(12, 8, seed):
        game = F.Game((start, moves), 0, type("NoFish", (), {"new_game": lambda self: None})(), E.Config())
        while game.pos.winner() < 0:
            variant, fen, sent = game.fish_position
            if rng.random() < 0.15:
                assert pyffish.get_fen(variant, fen, sent).split()[:2] == game.pos.fen().split()[:2]
                legal = set(pyffish.legal_moves(variant, fen, sent))
                fresh = E.Position.from_fen(game.pos.fen())
                for m in game.pos.legal_moves():
                    if F.fish_move(game.pos, m) not in legal:
                        after = game.pos.copy()
                        after.play(m)  # it breaks no contact of the generals, or repeats a position
                        assert after.over or after.repetitions() > 1 or after.bikjang or fresh.bikjang
            low += variant == "janggi"
            options = rng.choices(game.pos.legal_moves(), k=8)  # mostly captures, to reach low points

            def points_left(m):
                after = game.pos.copy()
                after.play(m)
                return after.score(0) + after.score(1)

            game.play(min(options, key=points_left))
    assert low > 100


@pytest.mark.skipif(not ENGINE.exists(), reason="run slurm/setup_fish.sh")
def test_match():
    fishes = [F.Fish(ENGINE, next(ENGINE.parent.glob("*.nnue"))) for _ in range(2)]
    for fish in fishes:
        fish.limit = "nodes 200"
    records = F.match(MaterialEvaluator(16), fishes, F.openings(3, 8, 0), 60)
    for fish in fishes:
        fish.close()
    assert len(records) == 6 and [r["net_color"] for r in records].count(0) == 3
    for r in records:
        pos = E.Position.from_fen(r["fen"])
        for m in r["moves"]:
            assert pos.winner() < 0
            pos.play(E.from_uci(m))
        assert pos.winner() == r["winner"]
