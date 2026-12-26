"""Constructed inputs. Nothing here is data."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True
HP = dict(tau=0.08045527516891167, tau_ls=0.1777476333799856, q0_ls=0.005090766837421005, tau_lin3=0.860824910683237, q0_lin3=0.0206322019556963)
T5 = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0])


def scene(B=1, A=33, KL=6, KM=4, KO=16):
    L = torch.zeros(B, KL, 10, 4)
    for k in range(KL):
        L[:, k, :, 0] = torch.linspace(-20, 25, 10)
        L[:, k, :, 1] = 3.5 * (k - 2)
        L[:, k, :, 2] = 1
    ME = torch.zeros(B, KM, 10, 4)
    ME[..., 0], ME[..., 1], ME[..., 2] = torch.linspace(5, 9, 10), 3, 1
    MEF = torch.zeros(B, KM, 11)
    MEF[..., 0] = 1
    AS = torch.zeros(B, A, 3)
    AS[..., 0], AS[..., 1] = 4.5, 1.9
    return dict(H5=torch.zeros(B, A, 5, 5), AS=AS, state=torch.zeros(B, 3), O=torch.zeros(B, KO, 6), OC=torch.zeros(B, KO, dtype=torch.long),
                OM=torch.zeros(B, KO, dtype=torch.bool), L=L, LF=torch.zeros(B, KL, 10), LM=torch.ones(B, KL, dtype=torch.bool),
                LE=torch.zeros(B, KL, 8), ME=ME, MEF=MEF, MEM=torch.ones(B, KM, dtype=torch.bool), LX=torch.ones(B, KL, 2))


def put(b, i, a, xy, heading=(1.0, 0.0)):
    b["H5"][i, a, :, :2] = xy
    b["H5"][i, a, :, 2] = 1
    b["H5"][i, a, :, 3], b["H5"][i, a, :, 4] = heading


def straight(speed, y=0.0, x=0.0):
    return torch.stack([x + speed * T5, y + 0 * T5], -1)


def traffic(B, A=33):
    b = scene(B, A)
    for i in range(B):
        for a in range(A):
            put(b, i, a, straight(6 + 0.1 * a, y=3.5 * (a % 5 - 2), x=4.0 * (a // 5)))
    return b


def highway_inputs(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    t5, t10 = (torch.arange(-15, 1) * 0.2).view(1, 16, 1, 1), (torch.arange(-30, 1) * 0.1).view(1, 31, 1, 1)
    p = torch.randn(B, 1, 49, 2, generator=g) * torch.tensor([4.0, 25.0])
    p[:, :, 0] = 0
    v = torch.randn(B, 1, 49, 2, generator=g) * torch.tensor([0.2, 1.5]) + torch.tensor([0.0, 14.0])
    meta = torch.zeros(B, 49, 3)
    meta[..., 0], meta[..., 1] = 2, 4.5
    return [p + v * t5, torch.ones(B, 16, 49, dtype=torch.bool), torch.full((B, 16, 49), 3), meta, p + v * t10,
            torch.ones(B, 31, 49, dtype=torch.bool), torch.zeros(B, 7, 72, 10), torch.zeros(B, 112, 12)]
