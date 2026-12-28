"""The batched search, the self-play pool and the match pool."""
import numpy as np
import pytest

from azero import _engine as E
from azero.arena import elo, match
from azero.evaluator import MaterialEvaluator, NetEvaluator
from azero.net import Net, NetConfig


def config(**kw):
    c = E.Config()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def search(fen, sims, leaves=4):
    s = E.Searcher(E.Position.from_fen(fen), config(leaves=leaves))
    ev = MaterialEvaluator(leaves)
    while n := s.step(sims, *ev.slots[0].arrays):
        ev.submit(0, n)
    return s


def mates_in_one(count):
    """Positions of random games with a mating move."""
    rng, found = np.random.default_rng(0), []
    while len(found) < count:
        pos = E.Position(*map(int, rng.integers(4, size=2)))
        while pos.winner() < 0:
            mates = []
            for m in pos.legal_moves():
                after = pos.copy()
                after.play(m)
                if not after.legal_moves():
                    mates.append(m)
            if mates:
                found.append((pos.fen(), mates))
                break
            pos.play(int(rng.choice(pos.legal_moves())))
    return found


@pytest.mark.parametrize("leaves", [1, 4, 16])
def test_finds_mate_in_one(leaves):
    for fen, mates in mates_in_one(8):
        s = search(fen, 1500, leaves)
        assert s.best() in mates, fen
        assert s.value() > 0.8


def test_visit_counts_are_consistent():
    s = search(E.Position().fen(), 500)
    info = s.info()
    assert s.visits() == sum(n for _, n, _, _ in info) == 500
    assert abs(sum(p for *_, p, _ in info) - 1) < 1e-5
    assert all(-1 <= q <= 1 for *_, q in info)
    best = s.best()
    kept = next(n for m, n, _, _ in info if m == best)
    s.play(best)
    assert kept - 1 == s.visits()  # the subtree survives, minus the visit that expanded it


def test_wins_a_free_piece():
    # A red chariot stands in front of the soldier on a4
    s = search("1nba1abnr/4k4/1c5c1/p1p1p1p1p/9/r8/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR w - - 0 1", 800)
    assert E.to_uci(s.best()) == "a4a5"


def run_pool(threads, games=24, groups=3, cycles=4000, **kw):
    kw = {**dict(full_sims=24, fast_sims=8, max_ply=60, resign=0.95), **kw}
    pool = E.GamePool(config(**kw), games=games, groups=groups, threads=threads, seed=5)
    ev = MaterialEvaluator(pool.capacity, groups)
    rows = 0
    for _ in range(cycles):
        for g in range(groups):
            n = pool.step(g, *ev.slots[g].arrays)
            assert n <= pool.capacity
            rows += n
            ev.submit(g, n)
        if pool.stats()["games"] >= 60:
            break
    return pool, rows


@pytest.mark.parametrize("threads", [1, 4])
def test_self_play_data(threads):
    pool, rows = run_pool(threads)
    stats = pool.stats()
    assert stats["rows"] == rows
    d, games = pool.drain()
    assert len(games) == stats["games"] >= 60
    n = len(d["z"])
    assert n == len(d["boards"]) == len(d["scalars"]) == len(d["q"]) == len(d["policy_len"]) > 200
    assert d["policy_len"].sum() == len(d["policy_index"]) == len(d["policy_visits"])
    assert set(np.unique(d["z"])) == {-1, 1} and np.abs(d["q"]).max() <= 1.0001
    assert d["policy_index"].max() < E.POLICY_SIZE and d["policy_visits"].min() > 0

    # Replay every game: moves are legal, the winner is right, and samples come from these games.
    seen = {}
    for g in games:
        pos = E.Position.from_fen(g["fen"])
        for m in g["moves"]:
            assert g["resigned"] or pos.winner(60) == -1
            board, scalars = pos.encode(60)
            legal = {E.policy_index(pos.stm, x) for x in pos.legal_moves()}
            z = 1 if pos.stm == g["winner"] else -1
            seen.setdefault((board.tobytes(), scalars.tobytes()), []).append((z, legal))
            pos.play(E.from_uci(m))
        assert pos.ply == g["plies"] and (g["resigned"] or pos.winner(60) == g["winner"])
    offsets = np.concatenate([[0], np.cumsum(d["policy_len"])])
    for i in range(n):
        candidates = seen[d["boards"][i].tobytes(), d["scalars"][i].tobytes()]
        moves = set(d["policy_index"][offsets[i]:offsets[i + 1]].tolist())
        assert any(z == d["z"][i] and moves <= legal for z, legal in candidates)
    assert len(pool.drain()[1]) == 0


def test_no_record_without_full_search():
    pool, _ = run_pool(2, full_prob=0.0)
    d, games = pool.drain()
    assert games and len(d["z"]) == 0


def test_better_search_wins_match():
    """More simulations with the same evaluation must win; also checks colors are attributed correctly."""
    c = config(full_sims=150, fast_sims=150, temperature_plies=8)
    pool = E.GamePool(c, games=40, threads=4, match=True, seed=1)

    class Weak(MaterialEvaluator):
        def submit(self, slot, n):
            super().submit(slot, n)
            self.slots[slot].arrays[5][:n] *= -1  # prefers losing material

    players = [MaterialEvaluator(pool.capacity), Weak(pool.capacity)]
    while not pool.all_over():
        for i, p in enumerate(players):
            p.submit(0, pool.step(i, *p.slots[0].arrays))
    games = pool.drain()[1]
    assert len(games) == 40 and sum(g["net0_is_blue"] for g in games) == 20
    assert sum((g["winner"] == 0) == g["net0_is_blue"] for g in games) > 30


def test_match_against_itself_is_balanced():
    score, games = match("material", "material", games=100, sims=30, threads=4, max_ply=80)
    assert len(games) == 100 and 0.3 < score < 0.7
    diff, margin = elo(0.5, 100)
    assert abs(diff) < 1e-9 and 60 < margin < 75


def test_net_evaluator_matches_direct_forward():
    import torch
    net = Net(NetConfig(2, 32))
    with torch.no_grad():  # non-trivial batch-norm statistics
        for _ in range(3):
            net.train()(torch.randint(0, 15, (32, 90), dtype=torch.uint8), torch.rand(32, E.N_SCALARS))
    net.eval()
    ev = NetEvaluator(net, "cpu", 8)
    boards, scalars, moves, counts, priors, values = ev.slots[0].arrays
    positions = [E.Position(0, 1), E.Position(3, 2), E.Position.from_fen("4k4/R8/9/9/9/9/9/9/9/1R1K5 w - - 0 1")]
    positions[1].play(positions[1].legal_moves()[3])  # Red to move
    for i, p in enumerate(positions):
        boards[i], scalars[i] = p.encode()
        idx = [E.policy_index(p.stm, m) for m in p.legal_moves()]
        moves[i, :len(idx)], counts[i] = idx, len(idx)
    ev.submit(0, len(positions))
    logits, v = net(torch.from_numpy(boards[:3].copy()), torch.from_numpy(scalars[:3].copy()))
    for i in range(3):
        n = counts[i]
        expected = logits[i][torch.from_numpy(moves[i, :n].astype(np.int64))].softmax(0).detach().numpy()
        np.testing.assert_allclose(priors[i, :n], expected, atol=1e-5)
        assert priors[i, n:].sum() < 1e-6
    np.testing.assert_allclose(values[:3], v.detach().numpy(), atol=1e-5)


def test_compiled_evaluator_follows_new_weights():
    """A worker reloads networks into its compiled module: it must not keep the old weights."""
    import torch
    old, new = Net(NetConfig(1, 8)).eval(), Net(NetConfig(1, 8)).eval()
    plain, compiled = (NetEvaluator(old, "cpu", 4, compile=c) for c in (False, True))
    assert compiled.forward is not compiled.net, "compilation failed"
    board, scalars = E.Position().encode()
    idx = [E.policy_index(0, m) for m in E.Position().legal_moves()]

    def outputs(ev):
        a = ev.slots[0].arrays
        a[0][:], a[1][:], a[2][:, :len(idx)], a[3][:] = board, scalars, idx, len(idx)
        ev.submit(0, 4)
        return np.append(a[4][0, :len(idx)], a[5][0])

    before = outputs(compiled)
    np.testing.assert_allclose(before, outputs(plain), atol=1e-5)
    plain.load(new), compiled.load(new)
    after = outputs(compiled)
    np.testing.assert_allclose(after, outputs(plain), atol=1e-5)
    assert np.abs(after - before).max() > 1e-3


def test_buffers_are_checked():
    pool = E.GamePool(E.Config(), games=8, groups=1)
    small = MaterialEvaluator(2).slots[0].arrays
    with pytest.raises(ValueError):
        pool.step(0, *small)
