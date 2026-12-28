"""The C++ rules against two independent references: the pure-Python rules (janggi/) and
Fairy-Stockfish (pyffish), on random games, random positions and real games."""
import random

import pyffish
import pytest

from azero import _engine as E
from azero.human_games import DATA, SETUPS, parse, raw_games
from janggi.action import Action
from janggi.board import Board
from janggi.utils import Color

COLORS = [Color.BLUE, Color.RED]

# Moves only: the endings on points are tested separately.
pyffish.load_variant_config("""[janggiref:janggi]
bikjangRule = false
materialCounting = none
nMoveRule = 0
nFoldRule = 0
""")


def cpp_moves(pos):
    return sorted(E.to_uci(m) for m in pos.legal_moves())


def fish_moves(fen):
    return sorted(E.to_uci(E.from_uci(m)) for m in pyffish.legal_moves("janggiref", fen, []))


def python_moves(board, color):
    if board.is_check(color):
        return sorted(a.to_uci_usi() for a in board.get_actions(color) if not a.is_pass())
    return sorted("pass" if a.is_pass() else a.to_uci_usi() for a in board.get_actions(color))


def check_features(pos, board, color):
    codes, _ = pos.encode()
    planes = board.get_features(color, 0)
    for s, code in enumerate(codes):
        cell = planes[:14, s // 9, s % 9]
        assert cell.sum() == (code > 0) and (code == 0 or cell[code - 1] == 1)


def choose(rng, moves, history, board, shuffle):
    """Random move; when shuffling, mostly move pieces back and forth to provoke repetitions."""
    if shuffle and len(history) > 4:
        quiet = [m for m in moves if m != "pass" and board.get(*divmod(E.from_uci(m) % 90, 9)) is None]
        last = E.from_uci(history[-2])
        back = [m for m in quiet if last != E.PASS and E.from_uci(m) == last % 90 * 90 + last // 90]
        moves = (back if back and rng.random() < 0.9 else quiet) or moves
    return rng.choice(moves)


@pytest.mark.parametrize("seed", range(16))
def test_random_games_match_python(seed):
    """Whole games, hence also repetitions, scores, network inputs and policy indices."""
    rng = random.Random(seed)
    blue, red = seed % 4, seed // 4
    pos, board = E.Position(blue, red), Board(SETUPS[blue], SETUPS[red])
    history, forbidden = [], 0
    for ply in range(120):
        color = COLORS[pos.stm]
        moves = cpp_moves(pos)
        assert moves == python_moves(board, color), pos.fen()
        assert pos.in_check() == board.is_check(color)
        assert pos.fen().split()[0] == board.to_fen(color, 0).split()[0]
        assert [pos.score(0), pos.score(1)] == [board.get_score(c) for c in COLORS]
        forbidden += len(E.Position.from_fen(pos.fen()).legal_moves()) > len(moves)
        if ply % 10 == 0:
            check_features(pos, board, color)
        if not moves:
            break
        sym = pos.stm == 1
        for uci in moves:
            if uci != "pass":
                a = Action.from_uci_usi(uci)
                expected = a.get_features(sym, sym) * 90 + a.get_x_from(sym) * 9 + a.get_y_from(sym)
                assert E.policy_index(pos.stm, E.from_uci(uci)) == expected
        uci = choose(rng, moves, history, board, shuffle=seed % 4 != 0)
        history.append(uci)
        pos.play(E.from_uci(uci))
        action = Action(0, 0, 0, 0) if uci == "pass" else Action.from_uci_usi(uci)
        board.apply_action(action)
        board.invalidate_action_cache(action)
    if seed % 4:
        assert forbidden, "this game was meant to exercise the repetition rule"


def test_repetition_is_forbidden():
    pos = E.Position()
    cycle = ["a1a2", "a10a9", "a2a1", "a9a10"]
    for m in cycle + cycle[:3]:
        pos.play(E.from_uci(m))
    # a9a10 would create the initial position for the third time
    assert pos.repetitions() == 2 and "a9a10" not in cpp_moves(pos)
    with pytest.raises(ValueError):
        pos.play(E.from_uci("a9a10"))


@pytest.mark.parametrize("seed", range(16))
def test_random_games_match_fairy_stockfish(seed):
    rng = random.Random(1000 + seed)
    for _ in range(20):
        pos = E.Position(rng.randrange(4), rng.randrange(4))
        for _ in range(160):
            if rng.random() < 0.4:  # pyffish is slow and successive positions are alike
                fen = pos.fen()
                fresh = E.Position.from_fen(fen)  # Fairy-Stockfish gets no history: ignore repetitions
                assert cpp_moves(fresh) == fish_moves(fen), fen
            moves = pos.legal_moves()
            if not moves:
                break
            pos.play(rng.choice(moves))


def random_fen(rng):
    """Random placements: far more checks, pins and palace fights than in games."""
    cells = {}
    palaces = [[r * 9 + f for r in range(b, b + 3) for f in (3, 4, 5)] for b in (0, 7)]
    for c, letters in enumerate(("KA", "ka")):
        for letter in letters[0] + letters[1] * rng.randrange(3):
            cells[rng.choice([s for s in palaces[c] if s not in cells])] = letter
    near = rng.random() < 0.5
    for letter, most in [("R", 2), ("C", 2), ("N", 2), ("B", 2), ("P", 5)]:
        for c in range(2):
            for _ in range(rng.randrange(most + 1)):
                free = [s for s in range(90) if s not in cells]
                if letter == "P":  # soldiers never stand behind their starting rank
                    free = [s for s in free if (s // 9 >= 3 if c == 0 else s // 9 <= 6)]
                if near:
                    free = [s for s in free if s // 9 < 4 or s // 9 > 5] or free
                cells[rng.choice(free)] = letter if c == 0 else letter.lower()
    rows = []
    for r in range(9, -1, -1):
        row = "".join(cells.get(r * 9 + f, ".") for f in range(9))
        for n in range(9, 0, -1):
            row = row.replace("." * n, str(n))
        rows.append(row)
    return "/".join(rows)


@pytest.mark.parametrize("seed", range(16))
def test_random_positions(seed):
    rng = random.Random(2000 + seed)
    checks = 0
    for i in range(1500):
        placement, side = random_fen(rng), rng.choice("wb")
        fen = f"{placement} {side} - - 0 1"
        pos = E.Position.from_fen(fen)
        if E.Position.from_fen(f"{placement} {'b' if side == 'w' else 'w'} - - 0 1").in_check():
            continue  # unreachable: the side that just moved is in check
        assert cpp_moves(pos) == fish_moves(fen), fen
        checks += pos.in_check()
        if i % 25 == 0:
            assert cpp_moves(pos) == python_moves(Board.from_fen(fen), COLORS[pos.stm]), fen
    assert checks > 100


def python_perft(board, color, depth):
    moves = board.get_actions(color)  # no checkmate is possible at this depth
    if depth == 1:
        return len(moves)
    n = 0
    for a in moves:
        board.apply_action(a)
        n += python_perft(board, Color(-color.value), depth - 1)
        board.reverse_action(a)
    return n


@pytest.mark.parametrize("setup", range(4))
def test_perft_matches_python(setup):
    board = Board(SETUPS[setup], SETUPS[3 - setup])
    assert E.Position(setup, 3 - setup).perft(2) == python_perft(board, Color.BLUE, 2)


@pytest.mark.parametrize("fen", [
    "3k5/9/9/9/9/9/9/3C5/4C4/4K4 w - - 0 1",  # no diagonal jump over a cannon
    "5k3/9/9/9/9/9/9/3C5/4A4/3K1c3 w - - 0 1",  # no diagonal capture of a cannon
    "4k4/3P5/9/9/9/9/9/9/9/4K4 w - - 0 1",  # soldier in the enemy palace
])
def test_palace_diagonals(fen):
    pos = E.Position.from_fen(fen)
    assert cpp_moves(pos) == fish_moves(fen) == python_moves(Board.from_fen(fen), COLORS[pos.stm])


def play(pos, *moves):
    for m in moves:
        pos.play(E.from_uci(m))
    return pos


def test_checkmate_and_length():
    mate = E.Position.from_fen("3k5/9/9/9/9/9/9/9/r8/r3K4 w - - 0 1")
    assert mate.in_check() and mate.legal_moves() == [] and mate.winner() == 1
    start = E.Position()
    assert start.winner() == -1
    assert start.winner(max_ply=0) == 1  # Red has 1.5 extra points


def test_two_passes_end_the_game():
    pos = play(E.Position(), "pass")
    assert pos.winner() == -1
    assert play(pos, "pass").winner() == 1
    assert play(E.Position(), "pass", "a7a6", "pass").winner() == -1


def test_bikjang():
    low = "4k4/9/9/9/9/4P4/9/9/9/R3K4 w - - 0 1"  # opened by the soldier
    called = play(E.Position.from_fen(low), "e5d5")
    assert called.bikjang and called.winner() == -1
    assert play(called.copy(), "e10d10").winner() == -1  # Red breaks the contact
    assert play(called.copy(), "pass").winner() == 0  # accepted: Blue wins on points
    assert play(called.copy(), "e10e9").winner() == 0  # still facing
    # Nothing happens when a side has 30 points or more
    high = play(E.Position.from_fen("4k4/9/9/9/9/4P4/9/9/9/RRC1K4 w - - 0 1"), "e5d5")
    assert not high.bikjang and play(high, "pass").winner() == -1
    # ... unless the general makes the contact by capturing
    capture = play(E.Position.from_fen("4k4/9/9/9/9/9/9/9/4p4/RRCK5 w - - 0 1"), "d1e2")
    assert capture.bikjang and play(capture, "pass").winner() == 0


def test_repetition_with_few_points_ends_the_game():
    pos = E.Position.from_fen("3k5/9/9/9/9/9/9/9/9/R4K3 w - - 0 1")
    cycle = ["a1a2", "d10d9", "a2a1", "d9d10"]
    play(pos, *cycle, *cycle[:3])
    assert pos.winner() == -1
    assert play(pos, "d9d10").winner() == 0


@pytest.mark.parametrize("seed", range(8))
def test_endings_match_fairy_stockfish(seed):
    """With fewer than 30 points on both sides, our passes and bikjang are those of its "janggi" variant."""
    rng = random.Random(3000 + seed)
    ended = 0
    for _ in range(60):
        while True:
            fen = f"{random_fen(rng)} w - - 0 1"
            pos = E.Position.from_fen(fen)
            if (pos.score(0) < 30 and pos.score(1) - 1.5 < 30 and pos.legal_moves() and
                    not E.Position.from_fen(fen.replace(" w ", " b ")).in_check()):
                break
        moves = []
        for _ in range(25):
            options = pos.legal_moves()
            if not options or pos.repetitions() >= 2:
                break
            m = E.PASS if E.PASS in options and rng.random() < 0.3 else rng.choice(options)
            moves.append(pyffish_pass_square(pos) * 2 if m == E.PASS else E.to_uci(m))
            if pos.bikjang:
                # It forbids replies that keep the generals facing; for us they accept the bikjang, like a pass.
                allowed = {E.from_uci(x) for x in pyffish.legal_moves("janggi", fen, moves[:-1])}
                if m not in allowed:
                    pos.play(m)
                    assert pos.over
                    break
            pos.play(m)
            if pos.repetitions() >= 3:
                break
            fish_end, value = pyffish.is_immediate_game_end("janggi", fen, moves)
            assert fish_end == pos.over, (fen, moves)
            if fish_end:
                assert (value > 0) == (pos.winner() == pos.stm), (fen, moves, value)
                ended += 1
                break
    assert ended > 10


def pyffish_pass_square(pos):
    """Fairy-Stockfish writes a pass as a null move of the general."""
    codes, _ = pos.encode()
    s = int((codes == 3).argmax())
    s = s if pos.stm == 0 else 89 - s
    return "abcdefghi"[s % 9] + str(s // 9 + 1)


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("name", ["game_data.txt", "game_data2.txt"])
def test_real_games_are_legal(name, part):
    """The illegal moves of ~40k real games are repetitions, except in a few badly recorded games."""
    total = repetitions = bad = n_games = 0  # endings on points are ignored: many games used other rules
    for game in list(raw_games(DATA / name))[part::4]:
        pos, moves = parse(game)
        n_games += 1
        for m in moves[:400]:
            if m in pos.legal_moves():
                pos.play(m)
            else:
                if m == E.PASS:
                    break  # at the end of a game, it only tells who lost
                repetition = m in E.Position.from_fen(pos.fen()).legal_moves()
                repetitions += repetition
                bad += not repetition
                break
            total += 1
    print(name, part, n_games, total, repetitions, bad)
    assert total > 100_000 and repetitions < total / 1000 and bad < n_games / 200
