import json
import threading
import urllib.error
import urllib.request

import pytest

from azero import _engine as E
from azero.web import Player, replay, serve


@pytest.fixture(scope="module")
def call():
    server = serve(Player("material", "cpu"), "127.0.0.1", 8200, "secret", "test")
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, key="secret", **body):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}",
                                         json.dumps(body).encode() if body else None, {"X-Key": key})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                text = r.read().decode()
                return r.status, json.loads(text) if body else text
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield call
    server.shutdown()


def test_game(call):
    """A whole game against the server, then the same from a browser that went back."""
    game = dict(blue="won", red="gwee", moves=[])
    code, state = call("/api/state", **game)
    assert code == 200 and state["fen"] == E.Position(0, 3).fen().split()[0] and state["turn"] == 0
    while state["winner"] < 0:
        if state["turn"] == 0:
            game["moves"].append(state["legal"][len(game["moves"]) * 7 % len(state["legal"])])
            state = call("/api/state", **game)[1]
        else:
            code, out = call("/api/think", sims=30, **game)
            assert code == 200 and out["move"] in state["legal"] and -1 <= out["value"] <= 1
            game["moves"].append(out["move"])
            state = out["state"]
    assert replay(**game).winner() == state["winner"] and state["end"] in ("mate", "points", "length") and not state["legal"]
    assert call("/api/think", sims=30, **game)[0] == 400
    assert call("/api/think", sims=30, **dict(game, moves=game["moves"][:3]))[1]["state"]["ply"] == 4


def test_bad_requests(call):
    game = dict(blue="yang", red="yang", moves=[])
    assert "Janggi" in call("/")[1] and call("/etc")[0] == 404
    assert call("/api/state", key="other", **game)[0] == 403
    assert call("/api/state", key="é", **game)[0] == 403
    for bad in (dict(moves=["a1a9"]), dict(moves=["zz"]), dict(blue="x"), dict(moves=3)):
        assert call("/api/state", **(game | bad))[0] == 400
    assert call("/api/think", sims="many", **game)[0] == 400
    assert call("/api/think", sims=20, **game)[0] == 200
