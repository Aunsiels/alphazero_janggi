"""Supervised training on human games, to start self-play from a good network. Safe to kill and restart.

    python -m azero.human_games
    python -m azero.pretrain --out runs/human/net.pt
    python -m azero.train --run runs/main --init runs/human/net.pt
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from azero.data import ReplayWindow
from azero.evaluator import default_device
from azero.net import Net, NetConfig, atomic_save, save_net
from azero.train import loss_fn, make_optimizer, optimize, prefetch


def load(folder):
    window = ReplayWindow(folder)
    window.refresh(lambda total: total)
    if not len(window):
        raise SystemExit(f"no data in {folder}: run python -m azero.human_games first")
    return window


@torch.no_grad()
def validate(net, window, device, batch=1024, batches=100):
    """Policy loss, value loss, and how often the most likely move is the one played."""
    net.eval()
    rng, sums, n = np.random.default_rng(0), torch.zeros(3, device=device), min(batches, math.ceil(len(window) / batch))
    for _ in range(n):
        data = [torch.from_numpy(a).to(device) for a in window.batch(rng, batch)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            policy, value = loss_fn(net, data)
            hits = (net(data[0], data[1])[0].argmax(1) == data[3]).float().mean()  # one move per position
        sums += torch.stack([policy, value, hits])
    net.train()
    return (sums / n).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="runs/human", help="default: %(default)s")
    p.add_argument("--out", default="runs/human/net.pt", help="best network (default: %(default)s)")
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--epochs", type=float, default=7)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--value-weight", type=float, default=0.01,
                   help="low, as in AlphaGo Zero and CrazyAra: the few game results are easily memorized (default: %(default)s)")
    p.add_argument("--every", type=int, default=1000, help="steps between validations and checkpoints")
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    train, val = load(Path(a.data, "train")), load(Path(a.data, "validation"))
    total = math.ceil(a.epochs * len(train) / a.batch)
    print(f"{len(train)} training and {len(val)} validation positions, {total} steps", flush=True)

    net = Net(NetConfig(a.blocks, a.channels)).to(device, memory_format=torch.channels_last).train()
    opt = make_optimizer(net, a.weight_decay)
    step, best, last = 0, math.inf, Path(f"{a.out}.last")
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        step, best = state["step"], state["best"]
        print(f"Resumed from step {step}", flush=True)
    while step < total:
        rng = np.random.default_rng([a.seed, step])
        steps, start, sums = min(a.every, total - step), time.time(), torch.zeros(2, device=device)
        for batch in prefetch(lambda: train.batch(rng, a.batch), steps, device):
            lr = a.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * (1 + math.cos(math.pi * step / total)) / 2)
            sums += optimize(net, opt, batch, lr, a.value_weight)
            step += 1
        policy, value = (sums / steps).tolist()
        speed = steps * a.batch / (time.time() - start)
        val_policy, val_value, hits = validate(net, val, device)
        score = val_policy + a.value_weight * val_value
        print(f"pretrain step={step}/{total} policy_loss={policy:.4f} value_loss={value:.4f} val_policy={val_policy:.4f} "
              f"val_value={val_value:.4f} val_accuracy={hits:.4f} positions_per_s={speed:.0f}{' best' if score < best else ''}",
              flush=True)
        if not math.isfinite(score):
            raise RuntimeError("the loss diverged")
        if score < best:
            best = score
            save_net(net, a.out, step=step, val_policy=val_policy, val_value=val_value, val_accuracy=hits)
        atomic_save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, best=best), last)
    print("pretraining finished", flush=True)


if __name__ == "__main__":
    main()
