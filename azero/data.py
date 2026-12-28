"""Training positions on disk (one .npz per chunk) and the replay window."""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from azero import _engine as E

ARRAYS = ["boards", "scalars", "z", "q", "policy_len", "policy_index", "policy_visits"]
MIRROR_POLICY = E.mirror_policy()


def save_chunk(folder, arrays, worker, stamp=None):
    """The name holds the date (for sorting) and the number of positions (to count without opening)."""
    n = len(arrays["z"])
    path = Path(folder) / f"{time.time_ns() if stamp is None else stamp:020d}_{worker}_n{n}.npz"
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **{k: arrays[k] for k in ARRAYS})
    os.replace(tmp, path)
    return path


def append_games(path, games):
    with open(path, "a") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")


def list_chunks(folder):
    """[(path, positions)], oldest first."""
    return [(p, int(re.search(r"_n(\d+)$", p.stem)[1])) for p in sorted(Path(folder).glob("*_n*.npz"))]


def read_chunk(path):
    with np.load(path) as f:
        return {k: f[k] for k in ARRAYS}


class ReplayWindow:
    """The most recent positions, in memory."""

    def __init__(self, folder, files=None):
        """`files` restricts it to a fixed list, in the format of list_chunks."""
        self.folder, self.files, self.chunks, self.total = folder, files, {}, 0

    def refresh(self, window):
        """Load new chunks and forget old ones. `window` maps the total number of positions to a size."""
        files = list_chunks(self.folder) if self.files is None else self.files
        self.total = sum(n for _, n in files)
        size, keep, kept = window(self.total), [], 0
        for path, n in reversed(files):
            if kept >= size:
                break
            keep.append(path)
            kept += n
        if set(keep) == set(self.chunks):
            return
        old, self.chunks = self.chunks, {}
        with ThreadPoolExecutor(4) as pool:  # reading and decompressing release the GIL
            self.chunks = dict(zip(keep, pool.map(lambda path: old.get(path) or read_chunk(path), keep)))
        self.data = {k: np.concatenate([c[k] for c in self.chunks.values()]) for k in ARRAYS}
        self.offsets = np.concatenate([[0], np.cumsum(self.data["policy_len"], dtype=np.int64)])

    def __len__(self):
        return len(self.data["z"]) if self.chunks else 0

    def batch(self, rng, size, q_ratio=0.0):
        """Random positions, half of them mirrored. The policy is sparse: (row, index, probability)."""
        d = self.data
        idx = rng.integers(len(self), size=size)
        flip = rng.random(size) < 0.5
        boards = d["boards"][idx].reshape(-1, 10, 9)
        boards[flip] = boards[flip][:, :, ::-1]
        lens = d["policy_len"][idx]
        rows = np.repeat(np.arange(size), lens)
        ends = np.cumsum(lens)
        flat = np.arange(ends[-1]) + np.repeat(self.offsets[idx] - (ends - lens), lens)
        moves = d["policy_index"][flat]
        moves = np.where(flip[rows], MIRROR_POLICY[moves], moves).astype(np.int64)
        visits = d["policy_visits"][flat].astype(np.float32)
        probs = visits / np.bincount(rows, visits, size).astype(np.float32)[rows]
        value = (1 - q_ratio) * d["z"][idx] + q_ratio * d["q"][idx]
        return boards.reshape(-1, 90), d["scalars"][idx], rows, moves, probs, value.astype(np.float32)
