"""Batch evaluation of the leaves produced by the C++ search.

Each slot owns pinned buffers that C++ reads and writes directly. `submit` only queues work on the
GPU, so while the GPU evaluates some slots, the CPU threads fill the others."""
import numpy as np
import torch

from azero._engine import MAX_MOVES, N_SCALARS, SQUARES


class Slot:
    def __init__(self, capacity, pin):
        def buffer(dtype, *shape):
            return torch.zeros(shape, dtype=dtype, pin_memory=pin)

        self.boards = buffer(torch.uint8, capacity, SQUARES)
        self.scalars = buffer(torch.float32, capacity, N_SCALARS)
        self.moves = buffer(torch.int16, capacity, MAX_MOVES)
        self.counts = buffer(torch.int16, capacity)
        self.priors = buffer(torch.float32, capacity, MAX_MOVES)
        self.values = buffer(torch.float32, capacity)
        # Views passed to GamePool.step / Searcher.step
        self.arrays = [t.numpy() for t in (self.boards, self.scalars, self.moves, self.counts, self.priors, self.values)]
        self.event = torch.cuda.Event() if pin else None
        self.busy = False


class NetEvaluator:
    def __init__(self, net, device, capacity, slots=1, compile=False):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.capacity = capacity
        self.net = net.for_inference(self.device, self.dtype)
        # Few distinct batch shapes: cheaper for the CUDA allocator, cuDNN and torch.compile.
        self.sizes = [capacity] if compile else sorted({max(1, capacity * k // 8) for k in range(1, 9)})
        self.slots = [Slot(capacity, self.cuda) for _ in range(slots)]
        self.forward = self.net
        if compile:
            self.forward = torch.compile(self.net)
            try:
                self.submit(0, capacity)  # compiles now
                self.wait(0)
            except Exception as e:  # e.g. no C compiler on this node: slower, but it works
                print(f"torch.compile failed, using the plain network: {type(e).__name__}: {str(e)[:300]}", flush=True)
                self.forward = self.net
                self.slots[0] = Slot(capacity, self.cuda)

    def load(self, net):
        self.net.load_state_dict(net.for_inference(self.device, self.dtype).state_dict())

    @torch.inference_mode()
    def submit(self, slot, n):
        s = self.slots[slot]
        if not n:
            return
        m = next(k for k in self.sizes if k >= n)
        boards, scalars, moves, counts = (
            t[:m].to(self.device, non_blocking=True) for t in (s.boards, s.scalars, s.moves, s.counts))
        logits, values = self.forward(boards, scalars)
        logits = logits.gather(1, moves.long()).float()
        illegal = torch.arange(MAX_MOVES, device=self.device)[None] >= counts[:, None]
        priors = logits.masked_fill_(illegal, -1e9).softmax(1)
        s.priors[:m].copy_(priors, non_blocking=True)
        s.values[:m].copy_(values.float(), non_blocking=True)
        if self.cuda:
            s.event.record()
            s.busy = True

    def ready(self, slot):
        s = self.slots[slot]
        return not s.busy or s.event.query()

    def wait(self, slot):
        s = self.slots[slot]
        if s.busy:
            s.event.synchronize()
            s.busy = False


class MaterialEvaluator:
    """Baseline without network (the old RandomMCTSPlayer): uniform priors, value = point difference."""

    def __init__(self, capacity, slots=1):
        self.capacity = capacity
        self.slots = [Slot(capacity, False) for _ in range(slots)]

    def submit(self, slot, n):
        _, scalars, _, counts, priors, values = self.slots[slot].arrays
        priors[:n] = 1 / np.maximum(counts[:n, None], 1)
        values[:n] = (scalars[:n, 3] - scalars[:n, 4]) * 72 / 147

    def wait(self, slot):
        pass


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
