"""Measures the speed of each stage on this machine, then estimates the length of a training run.

    python -m azero.bench                 # on the GPU node, about 3 minutes
    python -m azero.bench --blocks 20 --channels 256
"""
import argparse
import json
import time

import numpy as np
import torch

from azero import _engine as E
from azero.evaluator import NetEvaluator, Slot
from azero.net import Net, NetConfig
from azero.selfplay import add_pool_args, add_search_args, search_config
from azero.train import loss_fn


def inference_speed(net, device, batch, compile, seconds):
    """Upper bound: the network alone, on two slots, without any search."""
    ev = NetEvaluator(net, device, batch, 2, compile)
    pos = E.Position()
    for s in ev.slots:
        s.arrays[0][:], s.arrays[1][:] = pos.encode()
        moves = [E.policy_index(0, m) for m in pos.legal_moves()]
        s.arrays[2][:, :len(moves)] = moves
        s.arrays[3][:] = len(moves)

    def run(limit):
        n, start = 0, time.perf_counter()
        while time.perf_counter() - start < limit:
            for i in range(2):
                ev.wait(i)
                ev.submit(i, batch)
                n += batch
        for i in range(2):
            ev.wait(i)
        return n / (time.perf_counter() - start)

    run(min(5, seconds))  # warm-up and compilation
    return run(seconds)


def selfplay_speed(net, args, seconds, dummy=False, compile=False):
    """Complete pipeline. With `dummy`, a free evaluator: the speed of the C++ search alone."""
    pool = E.GamePool(search_config(args), args.games, args.groups, args.threads, seed=1)
    if dummy:
        slots = [Slot(pool.capacity, False) for _ in range(args.groups)]
        for s in slots:
            s.priors.fill_(1 / 40)
        wait = submit = lambda *_: None
    else:
        ev = NetEvaluator(net, args.device, pool.capacity, args.groups, compile)
        slots, wait, submit = ev.slots, ev.wait, ev.submit
    waited = batches = 0

    def run(limit):
        nonlocal waited, batches
        waited = batches = 0
        before, start = pool.stats(), time.perf_counter()
        while time.perf_counter() - start < limit:
            for g in range(args.groups):
                t = time.perf_counter()
                wait(g)
                waited += time.perf_counter() - t
                submit(g, pool.step(g, *slots[g].arrays))
                batches += 1
        dt, after = time.perf_counter() - start, pool.stats()
        return {k: (after[k] - before[k]) / dt for k in after}, dt

    run(min(10, seconds))
    speed, dt = run(seconds)
    return dict(evals_per_s=speed["rows"], sims_per_s=speed["sims"], moves_per_s=speed["moves"],
                evals_per_move=speed["rows"] / max(speed["moves"], 1e-9),
                batch_fill=speed["rows"] * dt / max(1, batches) / pool.capacity, cpu_waits_for_gpu=waited / dt)


def training_speed(net, device, batch, seconds):
    """Positions trained per second."""
    device = torch.device(device)
    net = net.to(device, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(net.parameters())
    k = 30
    data = (torch.randint(0, 15, (batch, 90), dtype=torch.uint8, device=device),
            torch.rand(batch, E.N_SCALARS, device=device),
            torch.arange(batch, device=device).repeat_interleave(k),
            torch.randint(0, E.POLICY_SIZE, (batch * k,), device=device),
            torch.full((batch * k,), 1 / k, device=device), torch.zeros(batch, device=device))
    n = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds or n < 3:
        if n == 2:
            start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            policy, value = loss_fn(net, data)
        opt.zero_grad()
        (policy + value).backward()
        opt.step()
        policy.item()
        n += 1
    return (n - 2) * batch / (time.perf_counter() - start)


def estimate(evals_per_s, evals_per_move, record_share, train_per_s, positions, reuse=4, gpus=1):
    """Hours to produce `positions` training positions and train on them `reuse` times."""
    play = positions / record_share * evals_per_move / evals_per_s / gpus
    learn = positions * reuse / train_per_s / gpus
    return play / 3600, learn / 3600


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--seconds", type=float, default=15, help="per measurement")
    p.add_argument("--train-batch", type=int, default=1024)
    p.add_argument("--positions", type=float, nargs="+", default=[3e6, 10e6, 30e6, 100e6])
    p.add_argument("--json", help="also write the measurements here")
    add_pool_args(p)
    add_search_args(p)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Net(NetConfig(a.blocks, a.channels)).eval()
    out = dict(device=torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device, threads=a.threads,
               blocks=a.blocks, channels=a.channels, parameters=sum(x.numel() for x in net.parameters()))
    print(json.dumps(out), flush=True)

    # Fast enough to reach the steady state, so evals_per_move is taken from here. A trained network
    # concentrates its search more and reuses more of the tree: this is slightly pessimistic.
    out["search_only"] = selfplay_speed(None, a, min(a.seconds, 10), dummy=True)
    print(f"C++ search alone: {out['search_only']['evals_per_s']:,.0f} leaves/s on {a.threads} threads", flush=True)
    out["inference"] = {}
    for batch in ([512, 1024, 2048, 4096] if a.device.startswith("cuda") else [64]):
        for comp in ([False, True] if a.device.startswith("cuda") else [a.compile]):
            try:
                speed = inference_speed(net, a.device, batch, comp, a.seconds / 3)
            except Exception as e:  # torch.compile needs a compiler on the node
                print("  failed:", type(e).__name__, str(e)[:200])
                continue
            out["inference"][f"{batch}{'_compiled' if comp else ''}"] = speed
            print(f"network alone, batch {batch}{' compiled' if comp else ''}: {speed:,.0f} evals/s", flush=True)
    s = out["selfplay"] = selfplay_speed(net, a, a.seconds, compile=a.compile)
    best = max((v for k, v in out["inference"].items() if k.endswith("_compiled") == a.compile), default=np.nan)
    print(f"self-play{' compiled' if a.compile else ''}: {s['evals_per_s']:,.0f} evals/s = {s['evals_per_s'] / best:.0%} of the network alone; "
          f"batch fill {s['batch_fill']:.0%}, CPU waits for the GPU {s['cpu_waits_for_gpu']:.0%} of the time, "
          f"{out['search_only']['evals_per_move']:.0f} evals per move", flush=True)
    out["training"] = training_speed(net, a.device, a.train_batch, a.seconds)
    print(f"training: {out['training']:,.0f} positions/s\n")
    print("Estimated GPU-hours (self-play + training):")
    for n in a.positions:
        play, learn = estimate(s["evals_per_s"], out["search_only"]["evals_per_move"], a.full_prob, out["training"], n)
        print(f"  {n / 1e6:5.0f}M positions: {play + learn:8.1f} h = {play:.1f} + {learn:.1f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
