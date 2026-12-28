"""Residual policy/value network, and its on-disk format."""
import copy
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from azero._engine import N_SCALARS, PLANES

PIECE_CODES = 14  # 7 own pieces, 7 opponent pieces


@dataclass
class NetConfig:
    blocks: int = 10
    channels: int = 128


class ConvBN(nn.Module):
    def __init__(self, c_in, c_out, size):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, size, padding=size // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return self.bn(self.conv(x))

    def fuse(self):
        self.conv, self.bn = fuse_conv_bn_eval(self.conv, self.bn), nn.Identity()


class Block(nn.Module):
    """Two convolutions and a squeeze-and-excitation gate, which gives a view of the whole board."""

    def __init__(self, c):
        super().__init__()
        self.a, self.b = ConvBN(c, c, 3), ConvBN(c, c, 3)
        self.squeeze, self.excite = nn.Linear(c, c // 4), nn.Linear(c // 4, c)

    def forward(self, x):
        y = self.b(F.relu(self.a(x)))
        gate = torch.sigmoid(self.excite(F.relu(self.squeeze(y.mean((2, 3))))))
        return F.relu(x + y * gate[:, :, None, None])


class Net(nn.Module):
    def __init__(self, config: NetConfig):
        super().__init__()
        self.config = config
        c = config.channels
        self.stem = ConvBN(PIECE_CODES + N_SCALARS, c, 3)
        self.blocks = nn.Sequential(*[Block(c) for _ in range(config.blocks)])
        self.policy_conv = ConvBN(c, c, 1)
        self.policy_out = nn.Conv2d(c, PLANES, 1)
        self.policy_pass = nn.Linear(c, 1)
        self.value_conv = ConvBN(c, 16, 1)
        self.value_hidden = nn.Linear(16 * 90, 128)
        self.value_out = nn.Linear(128, 1)
        self.register_buffer("codes", torch.arange(1, PIECE_CODES + 1, dtype=torch.uint8), persistent=False)

    def forward(self, boards, scalars):
        """boards: (B, 90) uint8, scalars: (B, N_SCALARS). Returns policy logits and values in [-1, 1]."""
        dtype = self.policy_out.weight.dtype
        pieces = (boards[:, None, :] == self.codes[None, :, None]).to(dtype)
        x = torch.cat([pieces, scalars.to(dtype)[:, :, None].expand(-1, -1, 90)], 1).view(-1, PIECE_CODES + N_SCALARS, 10, 9)
        x = self.blocks(F.relu(self.stem(x.contiguous(memory_format=torch.channels_last))))
        p = F.relu(self.policy_conv(x))
        logits = torch.cat([self.policy_out(p).flatten(1), self.policy_pass(p.mean((2, 3)))], 1)
        v = F.relu(self.value_hidden(F.relu(self.value_conv(x)).flatten(1)))
        return logits, torch.tanh(self.value_out(v)).squeeze(1)

    def for_inference(self, device, dtype):
        """Copy with the batch norms folded into the convolutions."""
        net = copy.deepcopy(self).eval()
        for m in net.modules():
            if isinstance(m, ConvBN):
                m.fuse()
        return net.requires_grad_(False).to(device=device, dtype=dtype, memory_format=torch.channels_last)


def atomic_save(obj, path):
    """Readers (or a requeued job) never see a half-written file."""
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_net(net, path, **meta):
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    atomic_save({"config": asdict(net.config), "state": state, "meta": meta}, path)


def load_net(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(NetConfig(**data["config"]))
    net.load_state_dict(data["state"])
    return net.eval(), data["meta"]


def list_nets(run):
    return sorted(Path(run, "nets").glob("net_*.pt"))


def latest_net(run):
    nets = list_nets(run)
    return nets[-1] if nets else None
