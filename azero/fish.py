"""Matches against Fairy-Stockfish, the strongest free Janggi engine. Install it with slurm/setup_fish.sh.

    python -m azero.fish runs/main/nets/net_00117187.pt --nodes 1000 10000 100000

Each opening (the first plies of a real game) is played twice, with colors swapped. Our rules decide the results.
Fairy-Stockfish uses one thread. Its "janggi" variant applies bikjang whatever the points, ours only below 30: it
plays "janggimodern" (no bikjang) until then. `rule_fallbacks` counts the few remaining disagreements. It does not
know that games are decided on points after --max-ply.
"""
import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

from azero import _engine as E
from azero.arena import elo
from azero.evaluator import MaterialEvaluator, NetEvaluator, default_device
from azero.human_games import DATA, parse, raw_games
from azero.net import load_net
from azero.selfplay import available_cpus


def low_points(pos):
    return pos.score(0) < 30 and pos.score(1) - 1.5 < 30


def fish_move(pos, move):
    """Fairy-Stockfish writes a pass as a null move of the general."""
    if move != E.PASS:
        return E.to_uci(move)
    s = int((pos.encode()[0] == 3).argmax())
    s = s if pos.stm == 0 else 89 - s
    return f"{'abcdefghi'[s % 9]}{s // 9 + 1}" * 2


class Fish:
    def __init__(self, binary, network, hash_mb=64):
        self.process = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci")
        self.read("uciok")
        self.variant = "janggi"
        self.send("setoption name UCI_Variant value janggi", f"setoption name Hash value {hash_mb}")
        if network:
            self.send(f"setoption name EvalFile value {Path(network).absolute()}")
            self.send("position startpos", "go nodes 1")
            if not any("NNUE evaluation using" in line for line in self.read("bestmove")):
                raise SystemExit(f"Fairy-Stockfish cannot use {network}")
        self.limit = "nodes 1000"

    def send(self, *lines):
        self.process.stdin.write("\n".join(lines) + "\n")
        self.process.stdin.flush()

    def read(self, last):
        lines = []
        while not lines or not lines[-1].startswith(last):
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Fairy-Stockfish stopped: " + " | ".join(lines[-5:]))
            lines.append(line.strip())
        return lines

    def new_game(self):
        self.send("ucinewgame", "isready")
        self.read("readyok")

    def start(self, variant, fen, moves):
        if variant != self.variant:
            self.variant = variant
            self.send(f"setoption name UCI_Variant value {variant}")
        self.send(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else ""), f"go {self.limit}")

    def answer(self, pos):
        """(move, whether its first answer was unusable because of a difference between the rules)."""
        legal = {fish_move(pos, m): m for m in pos.legal_moves()}
        move = self.read("bestmove")[-1].split()[1]
        if move in legal:
            return legal[move], False
        # Mostly repetitions. Ask again without the history, among our legal moves.
        self.send(f"position fen {pos.fen()}", f"go {self.limit} searchmoves " + " ".join(legal))
        move = self.read("bestmove")[-1].split()[1]
        return legal.get(move, E.PASS if E.PASS in legal.values() else next(iter(legal.values()))), True

    def close(self):
        self.process.kill()
        self.process.wait()


def openings(n, plies, seed):
    """`n` distinct starts of real games: [(initial position, moves)]."""
    games = list(raw_games(DATA / "game_data.txt"))
    random.Random(seed).shuffle(games)
    found = {}
    for game in games:
        if len(found) == n:
            break
        start, moves = parse(game)
        pos, moves = start.copy(), moves[:plies]
        for m in moves:
            if pos.winner() >= 0 or m not in pos.legal_moves():
                break
            pos.play(m)
        else:
            if len(moves) == plies and pos.winner() < 0:
                found.setdefault(pos.fen(), (start, moves))
    return list(found.values())


def search_config(leaves, max_ply=200, c_puct=None, fpu_reduction=None):
    config = E.Config()
    config.leaves, config.max_ply = leaves, max_ply
    if c_puct is not None:
        config.c_puct = c_puct
    if fpu_reduction is not None:
        config.fpu_reduction = fpu_reduction
    return config


class Game:
    def __init__(self, opening, net_color, fish, config):
        start, moves = opening
        self.net_color, self.fish, self.fallbacks = net_color, fish, 0
        self.fen, self.moves = start.fen(), []
        self.fish_position = "janggimodern", self.fen, []  # variant, start, moves since
        self.search = E.Searcher(start, config)
        for m in moves:
            self.play(m)
        fish.new_game()

    @property
    def pos(self):
        return self.search.position

    def play(self, m):
        self.fish_position[2].append(fish_move(self.pos, m))
        self.moves.append(E.to_uci(m))
        self.search.play(m)
        if self.fish_position[0] == "janggimodern" and low_points(self.pos):  # after a capture: no history is lost
            self.fish_position = "janggi", self.pos.fen(), []

    def record(self, winner):
        end = "mate" if not self.pos.legal_moves() else "points" if self.pos.over else "length"
        return dict(fen=self.fen, moves=self.moves, net_color=self.net_color, winner=winner,
                    won=winner == self.net_color, end=end, fallbacks=self.fallbacks)


def match(evaluator, fishes, starts, sims, config=None):
    """Records of the games: every opening with both colors, one game at a time for each Fairy-Stockfish."""
    config = config or search_config(8)
    leaves, max_ply = config.leaves, config.max_ply
    todo = [(o, color) for o in starts for color in (0, 1)][::-1]
    slots, records = [None] * len(fishes), []
    parts = [[a[i * leaves:(i + 1) * leaves] for a in evaluator.slots[0].arrays] for i in range(len(fishes))]
    while True:
        for i, fish in enumerate(fishes):
            if slots[i] and (winner := slots[i].pos.winner(max_ply)) >= 0:
                records.append(slots[i].record(winner))
                slots[i] = None
            if not slots[i] and todo:
                slots[i] = Game(*todo.pop(), fish, config)
        games = [(i, g) for i, g in enumerate(slots) if g]
        if not games:
            return records
        ours = [(i, g) for i, g in games if g.pos.stm == g.net_color]
        theirs = [g for _, g in games if g.pos.stm != g.net_color]
        for g in theirs:  # they think while the network does
            g.fish.start(*g.fish_position)
        searching = ours
        while searching := [(i, g) for i, g in searching if g.search.step(sims, *parts[i])]:
            evaluator.submit(0, evaluator.capacity)
            evaluator.wait(0)
        for _, g in ours:
            g.play(g.search.best())
        for g in theirs:
            move, fallback = g.fish.answer(g.pos)
            g.fallbacks += fallback
            g.play(move)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", help="network file, or 'material'")
    p.add_argument("--nodes", type=int, nargs="+", default=[1000, 10_000, 100_000, 1_000_000],
                   help="positions searched per move by Fairy-Stockfish, one match for each (default: %(default)s)")
    p.add_argument("--sims", type=int, default=1600, help="simulations per move of the network")
    p.add_argument("--leaves", type=int, default=8, help="per batch: more is faster, but slightly weaker with few --sims")
    p.add_argument("--c-puct", type=float, help="exploration constant, instead of the one of self-play")
    p.add_argument("--fpu-reduction", type=float, help="pessimism about unvisited moves, instead of the one of self-play")
    p.add_argument("--games", type=int, default=100, help="per match")
    p.add_argument("--opening-plies", type=int, default=8)
    p.add_argument("--max-ply", type=int, default=200, help="use the value of the training run")
    p.add_argument("--engine", default="engines/fairy-stockfish")
    p.add_argument("--nnue", default="engines/janggi-9991472750de.nnue", help="'' for the classical evaluation")
    p.add_argument("--processes", type=int, default=available_cpus(), help="games in parallel")
    p.add_argument("--device", default=default_device())
    p.add_argument("--out", help="folder of the results and games (default: fish/ next to nets/); finished matches are skipped")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out) if a.out else Path("runs/fish") if a.net == "material" else Path(a.net).parents[1] / "fish"
    out.mkdir(parents=True, exist_ok=True)
    capacity = a.processes * a.leaves
    config = search_config(a.leaves, a.max_ply, a.c_puct, a.fpu_reduction)
    # Only what differs from the defaults, so that the names of older results stay valid.
    options = "".join(f"_{name}{value:g}" for name, value, default in [
        ("leaves", a.leaves, 8), ("cpuct", a.c_puct, None), ("fpu", a.fpu_reduction, None), ("maxply", a.max_ply, 200)]
        if value != default)
    evaluator = MaterialEvaluator(capacity) if a.net == "material" else NetEvaluator(load_net(a.net)[0], a.device, capacity)
    starts = openings((a.games + 1) // 2, a.opening_plies, a.seed)
    fishes = [Fish(a.engine, a.nnue) for _ in range(a.processes)]
    for nodes in a.nodes:
        path = out / f"{Path(a.net).stem}_sims{a.sims}_nodes{nodes}_games{2 * len(starts)}_seed{a.seed}{options}.json"
        if path.exists():
            print(json.loads(path.read_text())["summary"], flush=True)
            continue
        for fish in fishes:
            fish.limit = f"nodes {nodes}"
        records = match(evaluator, fishes, starts, a.sims, config)
        score = sum(r["won"] for r in records) / len(records)
        diff, margin = elo(score, len(records))
        summary = (f"fish net={Path(a.net).stem} sims={a.sims} nodes={nodes}{options.replace('_', ' ')} games={len(records)} score={score:.1%} "
                   f"elo={diff:+.0f}±{margin:.0f} ends={dict(Counter(r['end'] for r in records))} "
                   f"plies={sum(len(r['moves']) for r in records) / len(records):.0f} "
                   f"rule_fallbacks={sum(r['fallbacks'] for r in records)}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(summary=summary, games=records)))
        tmp.replace(path)
        print(summary, flush=True)
    for fish in fishes:
        fish.close()


if __name__ == "__main__":
    main()
