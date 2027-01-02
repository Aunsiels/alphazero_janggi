"""Play against a network in the browser.

    python -m azero.web runs/big/nets/net_00390625.pt        # then open the address it prints

On the cluster: slurm/web.slurm. The page keeps the game and sends all its moves with each request, so a game
survives a restart of the server. The address contains a secret key: others on the same network cannot use the page.
"""
import argparse
import json
import secrets
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from azero import _engine as E
from azero.evaluator import default_device
from azero.play import SETUPS, Engine

PAGE = Path(__file__).with_name("web.html")
MAX_SIMS = 100_000


def replay(blue, red, moves):
    """The position after `moves`; ValueError if one is illegal."""
    pos = E.Position(SETUPS.index(blue), SETUPS.index(red))
    for m in moves:
        if pos.winner() >= 0:
            raise ValueError("the game is over")
        pos.play(E.from_uci(m))
    return pos


def describe(pos):
    """What the page needs to draw a position."""
    winner, legal = pos.winner(), pos.legal_moves()
    end = None
    if winner >= 0:
        end = "mate" if not legal else "points" if pos.over else "length"
    return dict(fen=pos.fen().split()[0], turn=pos.stm, ply=pos.ply, legal=[] if end else [E.to_uci(m) for m in legal],
                check=pos.in_check(), bikjang=pos.bikjang, points=[pos.score(0), pos.score(1)], winner=winner, end=end)


class Player:
    """One network and one search tree, kept from one move to the next when the game goes on."""

    def __init__(self, net, device):
        self.engine = Engine(net, E.Position(), 100, device)
        self.key, self.moves, self.lock = None, [], threading.Lock()

    def think(self, blue, red, moves, sims):
        pos = replay(blue, red, moves)
        if pos.winner() >= 0:
            raise ValueError("the game is over")
        with self.lock:
            if self.key != (blue, red) or self.moves != moves[:len(self.moves)]:
                self.key, self.moves = (blue, red), []
                self.engine.restart(E.Position(SETUPS.index(blue), SETUPS.index(red)))
            try:
                for m in moves[len(self.moves):]:
                    self.engine.search.play(E.from_uci(m))
                self.moves = list(moves)
                self.engine.sims = sims
                move = self.engine.think()
            except BaseException:
                self.key = None  # a half-advanced tree must not be reused
                raise
            search = self.engine.search
            best = sorted(search.info(), key=lambda x: -x[1])[:5]
            total = max(1, sum(x[1] for x in search.info()))
            # Values are for the side to move; the page shows them for Blue.
            sign = 1 if pos.stm == 0 else -1
            out = dict(move=E.to_uci(move), value=sign * search.value(),
                       best=[dict(move=E.to_uci(m), share=n / total, value=sign * q) for m, n, _, q in best])
        pos.play(move)
        return out | dict(state=describe(pos))


def handler(player, key, title):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, body, kind="application/json"):
            if kind == "application/json":
                body = json.dumps(body)
            body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] != "/":
                return self.reply(404, dict(error="not found"))
            self.reply(200, PAGE.read_text(encoding="utf-8"), "text/html")

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 100_000:
                    self.close_connection = True
                    return self.reply(400, dict(error="bad request"))
                body = self.rfile.read(size)
                if not secrets.compare_digest(self.headers.get("X-Key", "").encode(), key.encode()):
                    return self.reply(403, dict(error="Wrong key: open the full address printed by the server."))
                q = json.loads(body)
                game = str(q["blue"]), str(q["red"]), [str(m) for m in q["moves"]]
                if self.path == "/api/state":
                    return self.reply(200, describe(replay(*game)) | dict(net=title))
                if self.path == "/api/think":
                    return self.reply(200, player.think(*game, min(MAX_SIMS, max(2, int(q["sims"])))))
                self.reply(404, dict(error="not found"))
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, dict(error=str(e)))
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page was closed

        def log_message(self, *args):
            pass

    return Handler


def serve(player, host, port, key, title, tries=20):
    for p in range(port, port + tries):
        try:
            return ThreadingHTTPServer((host, p), handler(player, key, title))
        except OSError as e:
            error = e  # used by another program
    raise SystemExit(f"no free port from {port}: {error}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", help="network file, or 'material' for the baseline")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines, e.g. through an SSH tunnel")
    p.add_argument("--port", type=int, default=8123, help="first port to try (default: %(default)s)")
    p.add_argument("--device", default=default_device())
    a = p.parse_args()
    key = secrets.token_urlsafe(12)
    net = Path(a.net)
    title = f"{net.parents[1].name} / {net.stem}" if net.parent.name == "nets" else net.stem
    server = serve(Player(a.net, a.device), a.host, a.port, key, title)
    port = server.server_address[1]
    if a.host not in ("127.0.0.1", "localhost"):
        print(f"1. On your computer:  ssh -N -L {port}:{socket.gethostname()}:{port} YOUR_USUAL_CLUSTER_ADDRESS")
        print("2. In your browser:")
    print(f"http://localhost:{port}/#{key}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
