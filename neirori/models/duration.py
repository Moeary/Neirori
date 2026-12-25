import torch
import torch.nn.functional as F
from torch import nn


class Rhythm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.query = nn.Linear(d, 48)
        self.kv = nn.Linear(d, 96)
        self.dw = nn.Conv1d(48, 48, 5, padding=2, groups=48)
        self.back = nn.Linear(48, d)
        nn.init.normal_(self.back.weight, std=0.004)
        nn.init.zeros_(self.back.bias)

    def forward(self, x, style, m):
        q = self.query(self.n(x))
        k, v = self.kv(style * 5.0).chunk(2, -1)
        a = ((q @ k.transpose(1, 2)) * (48**-0.5)).softmax(-1) @ v
        s = self.dw((q * m).transpose(1, 2)).transpose(1, 2)
        return (x + self.back(F.silu(s + a))) * m


class DurationFlow(nn.Module):
    """Conditional flow matching for the log-duration residual. One backbone, four cheap integration steps."""

    def __init__(self, d):
        super().__init__()
        self.ctx = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48))
        self.inp = nn.Linear(4, 48)
        self.out = nn.Sequential(
            nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def velocity(self, context, z, t):
        t = z * 0.0 + t
        return self.out(
            context + self.inp(torch.stack([z, t, z * t, t * t], -1))
        ).squeeze(-1)

    def sample(self, h, eps):
        c = self.ctx(h)
        z = eps
        for j in range(4):
            z = z + 0.25 * self.velocity(c, z, j * 0.25)
        return z
