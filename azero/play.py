"""Play against a network in the terminal. Moves are written like a4a5; "pass", "undo" and "quit" also work.

    python -m azero.play runs/main/nets/net_00030000.pt --color blue --sims 1600
"""
import argparse

from azero import _engine as E
from azero.evaluator import MaterialEvaluator, NetEvaluator, default_device
from azero.net import load_net
from janggi.board import Board

SETUPS = ["won", "sang", "yang", "gwee"]


class Engine:
    def __init__(self, net, position, sims, device):
        self.sims = sims
        self.restart(position)
        self.evaluator = (MaterialEvaluator(8) if net == "material"
                          else NetEvaluator(load_net(net)[0], device, 8))

    def restart(self, position, moves=()):
        config = E.Config()
        config.leaves = 8
        self.search = E.Searcher(position, config)
        for m in moves:
            self.search.play(m)

    def think(self):
        while n := self.search.step(self.sims, *self.evaluator.slots[0].arrays):
            self.evaluator.submit(0, n)
            self.evaluator.wait(0)
        return self.search.best()

    def describe(self):
        info = sorted(self.search.info(), key=lambda x: -x[1])[:5]
        moves = ", ".join(f"{E.to_uci(m)} {n} ({q:+.2f})" for m, n, _, q in info)
        return f"value {self.search.value():+.2f}; visits: {moves}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", help="network file, or 'material' for the baseline")
    p.add_argument("--color", choices=["blue", "red"], default="blue", help="your color; Blue starts")
    p.add_argument("--blue", choices=SETUPS, default="yang", help="Blue's horse/elephant setup")
    p.add_argument("--red", choices=SETUPS, default="yang")
    p.add_argument("--fen", help="start from this position instead")
    p.add_argument("--sims", type=int, default=800)
    p.add_argument("--device", default=default_device())
    a = p.parse_args()
    start = E.Position.from_fen(a.fen) if a.fen else E.Position(SETUPS.index(a.blue), SETUPS.index(a.red))
    human = ["blue", "red"].index(a.color)
    engine, moves = Engine(a.net, start, a.sims, a.device), []
    while True:
        pos = engine.search.position
        print(repr(Board.from_fen(pos.fen())))
        if pos.winner() >= 0:
            print(["Blue", "Red"][pos.winner()], "wins", f"({pos.score(0):g} - {pos.score(1):g})")
            return
        if pos.stm != human:
            move = engine.think()
            print("Engine plays", E.to_uci(move), "|", engine.describe())
        else:
            text = input("Your move" + (" (check!)" if pos.in_check() else "") + ": ").strip().lower()
            if text == "quit":
                return
            if text == "undo":
                moves = moves[:-2]
                engine.restart(start, moves)
                continue
            try:
                move = E.from_uci(text)
            except ValueError as e:
                print(e)
                continue
            if move not in pos.legal_moves():
                print("Illegal move. Legal moves:", " ".join(map(E.to_uci, pos.legal_moves())))
                continue
        engine.search.play(move)
        moves.append(move)


if __name__ == "__main__":
    main()
