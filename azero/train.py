"""Learner: trains on the replay window of a run and publishes networks. Safe to kill and restart.

    python -m azero.train --run runs/main             # next to one or more self-play workers
    python -m azero.train --run runs/tiny --solo ...  # alternates self-play and training by itself
"""
import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from azero.data import ReplayWindow
from azero.net import Net, NetConfig, atomic_save, latest_net, load_net, save_net
from azero.selfplay import SelfPlayer, add_pool_args, add_search_args


def loss_fn(net, batch):
    boards, scalars, rows, moves, probs, value = batch
    logits, v = net(boards, scalars)
    logp = F.log_softmax(logits.float(), 1)
    policy = -(logp[rows, moves] * probs).sum() / len(value)
    return policy, F.mse_loss(v.float(), value)


def make_optimizer(net, weight_decay):
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}])


def optimize(net, opt, batch, lr, value_weight=1.0):
    """One training step; returns the detached policy and value losses."""
    for group in opt.param_groups:
        group["lr"] = lr
    device = batch[0].device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        policy, value = loss_fn(net, batch)
    opt.zero_grad(set_to_none=True)
    (policy + value_weight * value).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    opt.step()
    return torch.stack([policy.detach(), value.detach()])


def prefetch(make_batch, n, device):
    """`n` batches prepared by a thread, so that the GPU does not wait for NumPy."""
    q = queue.Queue(maxsize=8)

    def produce():
        try:
            for _ in range(n):
                tensors = [torch.from_numpy(a) for a in make_batch()]
                q.put([t.pin_memory() for t in tensors] if device.type == "cuda" else tensors)
        except Exception as e:
            q.put(e)

    threading.Thread(target=produce, daemon=True).start()
    for _ in range(n):
        batch = q.get()
        if isinstance(batch, Exception):
            raise batch
        yield [t.to(device, non_blocking=True) for t in batch]


class Learner:
    def __init__(self, args):
        self.args, self.run = args, Path(args.run)
        for d in ("nets", "selfplay"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.window = ReplayWindow(self.run / "selfplay")
        self.step = 0
        torch.manual_seed(args.seed)
        last = self.run / "last.pt"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state:
            self.net = Net(NetConfig(**state["config"]))
        elif args.init:
            self.net = load_net(args.init)[0]
        else:
            self.net = Net(NetConfig(args.blocks, args.channels))
        self.net.to(self.device, memory_format=torch.channels_last).train()
        self.opt = make_optimizer(self.net, args.weight_decay)
        if state:
            self.net.load_state_dict(state["net"])
            self.opt.load_state_dict(state["opt"])
            self.step = state["step"]
            print(f"Resumed from step {self.step}", flush=True)
        self.rng = np.random.default_rng([args.seed, self.step])
        if latest_net(self.run) is None:
            self.publish()

    def publish(self):
        save_net(self.net, self.run / "nets" / f"net_{self.step:08d}.pt", step=self.step, positions=self.window.total)
        atomic_save({"config": vars(self.net.config), "net": self.net.state_dict(), "opt": self.opt.state_dict(),
                     "step": self.step}, self.run / "last.pt")

    def window_size(self, total):
        return int(min(self.args.window_max, max(self.args.window_min, self.args.window_share * total)))

    def allowed_steps(self):
        """Each new position is used `reuse` times on average, whatever the relative speeds."""
        return int(min(self.window.total, self.args.positions) * self.args.reuse / self.args.batch)

    def lr(self):
        progress = min(1.0, self.step / max(1, self.args.positions * self.args.reuse / self.args.batch))
        cosine = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
        return self.args.lr * cosine * min(1.0, (self.step + 1) / self.args.warmup)

    def train(self, steps):
        self.net.train()
        start, sums = time.time(), torch.zeros(2, device=self.device)
        for batch in prefetch(lambda: self.window.batch(self.rng, self.args.batch, self.args.q_ratio), steps, self.device):
            sums += optimize(self.net, self.opt, batch, self.lr())
            self.step += 1
        policy, value = (sums / steps).tolist()
        if not math.isfinite(policy + value):
            raise RuntimeError(f"loss diverged at step {self.step}")
        row = dict(step=self.step, positions=self.window.total, window=len(self.window), policy_loss=round(policy, 4),
                   value_loss=round(value, 4), lr=self.lr(), steps_per_s=round(steps / (time.time() - start), 2),
                   time=int(time.time()))
        with open(self.run / "train.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("train " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    def train_available(self):
        """Train as much as the data allows, one published network at a time. False if there was nothing to do."""
        self.window.refresh(self.window_size)
        final = self.window.total >= self.args.positions
        todo = self.allowed_steps() - self.step
        if todo <= 0 or (todo < self.args.publish_every and not final):
            return False
        self.train(min(todo, self.args.publish_every))
        self.publish()
        return True

    def done(self):
        return self.window.total >= self.args.positions and self.step >= self.allowed_steps()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--solo", action="store_true", help="also play the games, alternating in this process")
    p.add_argument("--solo-flush", type=float, default=30, help="seconds between two writes of --solo games")
    p.add_argument("--positions", type=float, default=30e6, help="length of the run, in training positions")
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--init", help="network to start from, e.g. from azero.pretrain (sets the size)")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, help="peak learning rate (default: 1e-3, or 3e-4 with --init)")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--reuse", type=float, default=4, help="times each position is trained on")
    p.add_argument("--q-ratio", type=float, default=0.0, help="share of the search value in the value target")
    p.add_argument("--publish-every", type=int, default=1000, help="steps between networks")
    p.add_argument("--window-min", type=float, default=250e3)
    p.add_argument("--window-share", type=float, default=0.5, help="window size, as a share of all positions")
    p.add_argument("--window-max", type=float, default=6e6)
    p.add_argument("--seed", type=int, default=0)
    add_pool_args(p)
    add_search_args(p)
    args = p.parse_args()
    if args.lr is None:
        args.lr = 3e-4 if args.init else 1e-3  # a high rate would erase what the network already knows
    torch.backends.cuda.matmul.allow_tf32 = True

    learner = Learner(args)
    learner.window.refresh(learner.window_size)
    player = SelfPlayer(args.run, latest_net(args.run), args, "solo", args.seed) if args.solo else None
    if not learner.done():  # a finished run may be extended with a larger --positions
        (learner.run / "nets" / "DONE").unlink(missing_ok=True)
    per_net = args.publish_every * args.batch / args.reuse
    while not learner.done():
        if learner.train_available():
            continue
        if player:
            player.reload()
            missing = min(per_net * (learner.step / args.publish_every + 1), args.positions) - learner.window.total
            n = player.play_until(lambda n: n >= missing, flush_every=args.solo_flush)
            print(f"solo: {n} new positions", flush=True)
        else:
            time.sleep(15)
    # Tells the workers to stop. Written twice: an NFS client may miss a file created at the same instant
    # as another change of the directory.
    for _ in range(2):
        atomic_save({}, learner.run / "nets" / "DONE")
        time.sleep(1)
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
