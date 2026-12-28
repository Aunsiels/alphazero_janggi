"""Self-play worker: plays with the latest network of a run and writes training chunks.

    python -m azero.selfplay --run runs/main          # as many workers as there are GPUs
"""
import argparse
import os
import signal
import socket
import time
from pathlib import Path

from azero import _engine as E
from azero.data import append_games, save_chunk
from azero.evaluator import NetEvaluator, default_device
from azero.net import latest_net, load_net


def add_search_args(p):
    d = E.Config()
    g = p.add_argument_group("search")
    for name, kind, text in [
        ("full_sims", int, "simulations of the searches used for training"),
        ("fast_sims", int, "simulations of the other searches"),
        ("full_prob", float, "share of full searches (1: classic AlphaZero)"),
        ("leaves", int, "leaves per game and batch"),
        ("c_puct", float, "exploration constant"),
        ("dirichlet_total", float, "Dirichlet alpha times the number of legal moves"),
        ("dirichlet_eps", float, "share of noise in the root priors"),
        ("temperature_plies", int, "plies sampled proportionally to the visits"),
        ("max_ply", int, "games are decided on points after this many plies"),
        ("resign", float, "resign below minus this value (1: never)"),
    ]:
        g.add_argument("--" + name.replace("_", "-"), type=kind, default=round(getattr(d, name), 6),
                       help=f"{text} (default: %(default)s)")


def search_config(args):
    c = E.Config()
    for name in dir(c):
        if not name.startswith("_") and getattr(args, name, None) is not None:
            setattr(c, name, getattr(args, name))
    return c


def add_pool_args(p):
    p.add_argument("--device", default=default_device())
    p.add_argument("--games", type=int, default=1536, help="concurrent games (default: %(default)s)")
    p.add_argument("--groups", type=int, default=3, help="batches in flight (default: %(default)s)")
    p.add_argument("--threads", type=int, default=available_cpus(), help="search threads (default: %(default)s)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=default_device() == "cuda",
                   help="torch.compile the network: 1.7 times faster on an H100 (default: on a GPU)")


def wait_for_net(run, stopping, delay=20):
    """First network of the run, or None if `stopping` was filled meanwhile."""
    while not stopping:
        try:
            # An NFS client can remember for very long that a directory does not exist. Creating it,
            # unlike looking for it, always asks the server.
            Path(run, "nets").mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"cannot access {run}: {e}", flush=True)
        if path := latest_net(run):
            return path
        print(f"waiting for the learner to publish a first network in {Path(run).absolute()}", flush=True)
        time.sleep(delay)


def available_cpus():
    return len(os.sched_getaffinity(0))  # respects SLURM's --cpus-per-task


class SelfPlayer:
    def __init__(self, run, net_path, args, name, seed=None):
        self.run, self.name, self.net_path = Path(run), name, net_path
        seed = time.time_ns() % 2**63 if seed is None else seed
        self.pool = E.GamePool(search_config(args), args.games, args.groups, args.threads, seed=seed)
        self.groups = args.groups
        self.evaluator = NetEvaluator(load_net(net_path)[0], args.device, self.pool.capacity, args.groups, args.compile)
        self.waited = self.searched = 0.0
        self.run_finished = False
        (self.run / "selfplay").mkdir(parents=True, exist_ok=True)
        (self.run / "games").mkdir(exist_ok=True)

    def cycle(self):
        """One batch per group. The GPU is starved when `waited` stays near zero."""
        for g in range(self.groups):
            t0 = time.perf_counter()
            self.evaluator.wait(g)
            t1 = time.perf_counter()
            n = self.pool.step(g, *self.evaluator.slots[g].arrays)
            t2 = time.perf_counter()
            self.evaluator.submit(g, n)
            self.waited += t1 - t0
            self.searched += t2 - t1

    def reload(self):
        # The end of the run is read from a listing of nets/, like the networks: asking for a file by name
        # can keep answering "not found" from the NFS client's cache long after the learner created it.
        try:
            self.run_finished = "DONE" in os.listdir(self.run / "nets")
        except OSError:
            return False
        path = latest_net(self.run)
        if path and path.name > self.net_path.name:  # NFS may briefly show an old or empty directory
            self.evaluator.load(load_net(path)[0])
            self.net_path = path
            return True
        return False

    def flush(self):
        """Write the finished games; returns the number of positions."""
        arrays, games = self.pool.drain()
        if len(arrays["z"]):
            save_chunk(self.run / "selfplay", arrays, self.name)
        if games:
            append_games(self.run / "games" / f"{self.name}.jsonl", games)
        return len(arrays["z"]), games

    def play_until(self, stop, flush_every=60):
        """Play until `stop(new positions)`, reloading networks and writing data regularly."""
        positions = 0
        last = report = time.time()
        rows, waited = self.pool.stats()["rows"], self.waited
        while not stop(positions):
            for _ in range(20):
                self.cycle()
            now = time.time()
            if now - last > flush_every:
                last = now
                self.reload()
                n, _ = self.flush()
                positions += n
            if now - report > 300:
                s = self.pool.stats()
                print(f"selfplay {self.name}: net={self.net_path.stem} evals/s={(s['rows'] - rows) / (now - report):.0f} "
                      f"games={s['games']} positions={positions} "
                      f"cpu_waits_for_gpu={(self.waited - waited) / (now - report):.0%}", flush=True)
                report, rows, waited = now, s["rows"], self.waited
        return positions + self.flush()[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--hours", type=float, default=1e9)
    add_pool_args(p)
    add_search_args(p)
    args = p.parse_args()

    stopping = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stopping.append(1))
    net_path = wait_for_net(args.run, stopping)
    if not net_path:
        return
    name = f"{socket.gethostname().split('.')[0]}-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    player = SelfPlayer(args.run, net_path, args, name)
    end = time.time() + 3600 * args.hours
    player.play_until(lambda _: stopping or time.time() > end or player.run_finished)


if __name__ == "__main__":
    main()
