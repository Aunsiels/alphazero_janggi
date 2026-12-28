import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from azero import _engine as E
from azero.data import MIRROR_POLICY, ReplayWindow, list_chunks, save_chunk
from azero.human_games import DATA, positions, raw_games
from azero.net import Net, NetConfig, list_nets, load_net, save_net
from azero.pretrain import split_selfplay
from azero.selfplay import SelfPlayer, wait_for_net
from azero.train import loss_fn


def chunk(tmp_path, n, stamp, value=1):
    lens = np.arange(n) % 5 + 1
    return save_chunk(tmp_path, dict(
        boards=np.full((n, 90), value, np.uint8), scalars=np.zeros((n, E.N_SCALARS), np.float32),
        z=np.ones(n, np.int8), q=np.zeros(n, np.float32), policy_len=lens.astype(np.int32),
        policy_index=np.concatenate([np.arange(k) + 10 * k for k in lens]).astype(np.uint16),
        policy_visits=np.concatenate([np.arange(k) + 1 for k in lens]).astype(np.uint16)), "w", stamp)


def test_replay_window(tmp_path):
    for i in range(4):
        chunk(tmp_path, 50, i, i + 1)
    assert sum(n for _, n in list_chunks(tmp_path)) == 200
    w = ReplayWindow(tmp_path)
    w.refresh(lambda total: 100)
    assert w.total == 200 and len(w) == 100 and set(np.unique(w.data["boards"])) == {3, 4}
    boards, scalars, rows, moves, probs, value = w.batch(np.random.default_rng(0), 64)
    np.testing.assert_allclose(np.bincount(rows, probs, 64), 1, atol=1e-6)
    for r in range(64):
        k = (rows == r).sum()
        expected = np.arange(k) + 10 * k
        assert set(moves[rows == r]) in (set(expected), set(MIRROR_POLICY[expected]))
    chunk(tmp_path, 100, 9, 7)
    w.refresh(lambda total: 100)
    assert set(np.unique(w.data["boards"])) == {7}


def test_mirror_matches_the_rules():
    """Mirroring the board and the policy gives the legal moves of the mirrored position."""
    mirror = np.arange(90).reshape(10, 9)[:, ::-1].ravel()
    pos = E.Position(1, 3)
    rng = np.random.default_rng(0)
    for _ in range(60):
        fen, side = pos.fen().split()[:2]
        flipped = E.Position.from_fen("/".join(r[::-1] for r in fen.split("/")) + f" {side} - - 0 1")
        assert (flipped.encode()[0] == pos.encode()[0][mirror]).all()
        index = lambda p: {E.policy_index(p.stm, m) for m in E.Position.from_fen(p.fen()).legal_moves()}
        assert index(flipped) == {MIRROR_POLICY[i] for i in index(pos)}
        if not pos.legal_moves():
            break
        pos.play(int(rng.choice(pos.legal_moves())))
    assert (MIRROR_POLICY[MIRROR_POLICY] == np.arange(E.POLICY_SIZE)).all()


def test_pretraining_then_self_play(tmp_path):
    def run(module, *args):
        out = subprocess.run([sys.executable, "-m", f"azero.{module}", *map(str, args)], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        return out.stdout

    run("human_games", "--out", tmp_path / "human", "--limit", 40, "--validation", 0.1)
    args = ["--data", tmp_path / "human", "--out", tmp_path / "net.pt", "--blocks", 1, "--channels", 16, "--batch", 64,
            "--every", 40, "--device", "cpu"]
    first = run("pretrain", *args, "--epochs", 1)
    losses = [float(line.split("val_policy=")[1].split()[0]) for line in first.splitlines() if "val_policy" in line]
    assert losses[-1] < losses[0] and "Resumed" not in first
    assert "Resumed from step" in run("pretrain", *args, "--epochs", 2)
    run("train", "--run", tmp_path / "run", "--init", tmp_path / "net.pt", "--positions", 0, "--device", "cpu")
    a, b = load_net(tmp_path / "net.pt")[0].state_dict(), load_net(list_nets(tmp_path / "run")[0])[0].state_dict()
    assert all((a[k] == b[k]).all() for k in a)


def test_bigger_network_from_self_play(tmp_path):
    (tmp_path / "selfplay").mkdir()
    for i in range(12):
        chunk(tmp_path / "selfplay", 50, i, i + 1)
    train, val = split_selfplay(tmp_path / "selfplay", 300)
    assert [int(p.name[:20]) for p, _ in train] == [6, 7, 8, 9, 10] and [int(p.name[:20]) for p, _ in val] == [11]

    def run(epochs):
        out = subprocess.run([sys.executable, "-m", "azero.pretrain", "--selfplay", str(tmp_path), "--positions", "300",
                              "--blocks", "2", "--channels", "8", "--batch", "32", "--every", "4", "--device", "cpu",
                              "--epochs", str(epochs), "--out", str(tmp_path / "init.pt")],
                             capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        return out.stdout

    assert "250 training and 50 validation positions" in run(1)
    chunk(tmp_path / "selfplay", 70, 12)  # the run goes on: a resumed job keeps the same data
    out = run(2)
    assert "Resumed" in out and "250 training and 50 validation positions" in out
    assert load_net(tmp_path / "init.pt")[0].config.blocks == 2


def test_human_games_encoding():
    game = next(raw_games(DATA / "game_data.txt"))
    rows = list(positions(game, 200))
    assert len(rows) > 50
    assert (rows[0][0] == E.Position(3, 2).encode()[0]).all()
    assert rows[0][2] == -rows[1][2]  # the players have opposite results


def test_net_round_trip_and_learning(tmp_path):
    torch.manual_seed(0)
    net = Net(NetConfig(2, 32))
    boards = torch.randint(0, 15, (32, 90), dtype=torch.uint8)
    scalars = torch.rand(32, E.N_SCALARS)
    batch = (boards, scalars, torch.arange(32), torch.randint(0, E.POLICY_SIZE, (32,)), torch.ones(32),
             torch.randint(0, 2, (32,)) * 2.0 - 1)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    losses = []
    for _ in range(60):
        loss = sum(loss_fn(net, batch))
        opt.zero_grad(), loss.backward(), opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]
    save_net(net, tmp_path / "n.pt", step=3)
    loaded, meta = load_net(tmp_path / "n.pt")
    assert meta["step"] == 3
    net.eval()
    fused = net.for_inference("cpu", torch.float32)
    for other in (loaded, fused):
        for a, b in zip(net(boards, scalars), other(boards, scalars)):
            torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-3)


def test_worker_waits_for_the_first_net(tmp_path):
    run, found = tmp_path / "runs" / "new", []
    worker = threading.Thread(target=lambda: found.append(wait_for_net(run, [], delay=0.05)))
    worker.start()
    time.sleep(0.3)
    assert (run / "nets").is_dir() and not found
    save_net(Net(NetConfig(1, 8)), run / "nets" / "net_00000000.pt")
    worker.join(10)
    assert found == [run / "nets" / "net_00000000.pt"]
    assert wait_for_net(tmp_path / "other", [1]) is None


def test_reload_ignores_stale_listings(tmp_path):
    loaded = []
    player = SelfPlayer.__new__(SelfPlayer)
    player.run, player.net_path = tmp_path, tmp_path / "nets" / "net_00000005.pt"
    player.evaluator = SimpleNamespace(load=loaded.append)
    assert not player.reload()  # no directory at all
    (tmp_path / "nets").mkdir()
    save_net(Net(NetConfig(1, 8)), tmp_path / "nets" / "net_00000003.pt")
    assert not player.reload() and not loaded  # only an older network
    save_net(Net(NetConfig(1, 8)), tmp_path / "nets" / "net_00000007.pt")
    assert player.reload() and len(loaded) == 1 and player.net_path.name == "net_00000007.pt"


def test_worker_stops_at_the_end_of_the_run(tmp_path):
    (tmp_path / "nets").mkdir()
    net = tmp_path / "nets" / "net_00000000.pt"
    save_net(Net(NetConfig(1, 8)), net)
    args = SimpleNamespace(games=6, groups=3, threads=1, device="cpu", compile=False, full_sims=8, fast_sims=4)
    player = SelfPlayer(tmp_path, net, args, "w", 0)
    player.reload()
    assert not player.run_finished
    (tmp_path / "nets" / "DONE").touch()
    player.play_until(lambda _: player.run_finished, flush_every=0.1)
    assert player.run_finished


def test_solo_run_and_resume(tmp_path):
    """A whole tiny run, interrupted then resumed."""
    def train(positions):
        out = subprocess.run(
            [sys.executable, "-m", "azero.train", "--run", str(tmp_path), "--solo", "--solo-flush", "1", "--device", "cpu",
             "--positions", str(positions), "--blocks", "1", "--channels", "8", "--batch", "32", "--publish-every", "10",
             "--games", "32", "--groups", "2", "--threads", "2", "--full-sims", "10", "--fast-sims", "4",
             "--max-ply", "40"], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        return out.stdout

    assert "Resumed" not in train(300)
    steps = len(list_nets(tmp_path))
    assert "Resumed from step" in train(600)
    assert len(list_nets(tmp_path)) > steps > 1 and (tmp_path / "nets" / "DONE").exists()
