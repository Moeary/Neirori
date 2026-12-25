import torch
import torch.nn.functional as F
from torch import nn

CONFIG = {"50m": (384, 16), "96m": (512, 16)}


def norm(x):
    return (x + 5.0) / 3.0


def unnorm(x):
    return x * 3.0 - 5.0


def avg(x, m):
    return (x * m).sum() / m.expand_as(x).sum().clamp_min(1)


def mask(lengths, n):
    return torch.arange(n, device=lengths.device)[None, :] < lengths[:, None]


def rotary(x, cs, sn):
    a, b = x.chunk(2, -1)
    return x * cs + torch.cat((-b, a), dim=-1) * sn


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, context, valid=None, rot=None):
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], -1, 64).transpose(1, 2)

        q = heads(self.q(x))
        k, v = map(heads, self.kv(context).chunk(2, -1))
        if rot is not None:
            q = rotary(q, *rot)
            k = rotary(k, *rot)
        a = (q @ k.transpose(-1, -2)) * 0.125
        if valid is not None:
            a = a.masked_fill(~valid[:, None, None, :], -1e4)
        out = (a.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
        return self.out(out)


class ConvFF(nn.Module):
    def __init__(self, d, ratio=3):
        super().__init__()
        self.dw = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * ratio), nn.SiLU(), nn.Linear(d * ratio, d)
        )

    def forward(self, x, m):
        z = self.dw((x * m).transpose(1, 2)).transpose(1, 2)
        return (x + self.ff(z)) * m


class Block(nn.Module):
    def __init__(self, d, dit=False, style=False):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.att = Attention(d)
        self.ff = ConvFF(d, 3 if dit else 4)
        self.ada = nn.Linear(d, d * 3) if dit else None
        self.cross = Attention(d) if style else None

    def forward(self, x, m, rot, c=None, style=None):
        z = self.ln(x)
        if self.ada is not None:
            a, b, g = self.ada(c).chunk(3, -1)
            z = z * (1 + a) + b
        else:
            g = 1
        x = x + g * self.att(z, z, m.squeeze(-1), rot)
        if self.cross is not None:
            x = x + self.cross(self.ln(x), style)
        return self.ff(x, m)


class Voice(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.stem = nn.Conv1d(100, 256, 5, padding=2, stride=2)
        self.blocks = nn.ModuleList(ConvFF(256, 4) for _ in range(4))
        self.ln = nn.LayerNorm(256)
        self.timbre = nn.Linear(512, 256)
        self.distill = nn.Linear(256, 512)
        self.slots = nn.Parameter(torch.randn(1, 16, 256) * 0.05)
        self.pool = Attention(256)
        self.proj = nn.Sequential(
            nn.LayerNorm(256), nn.Dropout(0.45), nn.Linear(256, d)
        )

    def forward(self, ref, rm):
        h = self.stem((ref * rm).transpose(1, 2)).transpose(1, 2)
        m = rm[:, ::2]
        for layer in self.blocks:
            h = layer(h, m)
        h = self.ln(h)
        mu = (h * m).sum(1) / m.sum(1).clamp_min(1)
        std = (
            (((h - mu[:, None]) ** 2) * m).sum(1) / m.sum(1).clamp_min(1) + 1e-5
        ).sqrt()
        e = F.normalize(self.timbre(torch.cat((mu, std), -1)), dim=-1)
        queries = self.slots.expand(len(ref), -1, -1)
        st = queries + self.pool(F.layer_norm(queries, (256,)), h, m.squeeze(-1))
        return e, self.proj(st), F.normalize(self.distill(e), dim=-1)
