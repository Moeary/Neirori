"""Train-time complex spectra. Exportable forward only uses real-valued operations."""

import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, d, h, depth):
        super().__init__()
        self.dwconv = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.act = nn.GELU()
        self.pwconv1 = nn.Linear(d, h)
        self.pwconv2 = nn.Linear(h, d)
        self.gamma = nn.Parameter(torch.ones(d) / depth)

    def forward(self, x):
        z = self.norm(self.dwconv(x).transpose(1, 2))
        return x + (self.gamma * self.pwconv2(self.act(self.pwconv1(z)))).transpose(
            1, 2
        )


class VocosBackbone(nn.Module):
    def __init__(self, f, d, h, depth):
        super().__init__()
        self.embed = nn.Conv1d(f, d, 7, padding=3)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.convnext = nn.ModuleList(Residual(d, h, depth) for _ in range(depth))
        self.final_layer_norm = nn.LayerNorm(d, eps=1e-6)

    def forward(self, x):
        h = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            h = block(h)
        return self.final_layer_norm(h.transpose(1, 2))


class Tiny(nn.Module):
    def __init__(self, h=188):
        super().__init__()
        self.backbone = VocosBackbone(100, 512, h, 8)
        self.out = nn.Linear(512, 1026)

    def forward(self, mel):
        z = self.out(self.backbone(mel)).float()
        log, p = z.chunk(2, -1)
        return log.clamp(max=4.605170186).exp(), p.cos(), p.sin()


def detail(m, x):
    bb = m.backbone
    h = bb.norm(bb.embed(x).transpose(1, 2)).transpose(1, 2)
    hidden = []
    for layer in bb.convnext:
        h = layer(h)
        hidden.append(h)
    end = bb.final_layer_norm(h.transpose(1, 2))
    log, p = (m.out if isinstance(m, Tiny) else m.head.out)(end).float().chunk(2, -1)
    log = log.clamp(-16, 4.605170186)
    mag = log.exp()
    return hidden, end.float(), log, p, torch.complex(mag * p.cos(), mag * p.sin())


def inverse(c):
    return torch.istft(
        c.transpose(1, 2), 1024, 256, window=window(c.device, 1024), center=True
    )


import functools


@functools.lru_cache(None)
def window(device, n):
    return torch.hann_window(n, device=device)


def multires(y, ref):
    z = 0
    for n in (512, 1024, 2048):

        def spec(x):
            return torch.stft(
                x, n, n // 4, window=window(x.device, n), return_complex=True
            ).abs()

        a, b = spec(y), spec(ref)
        z = (
            z
            + (a - b).square().mean().clamp_min(1e-12).sqrt()
            / b.square().mean().clamp_min(1e-6).sqrt()
            + (a.clamp_min(0.001).log() - b.clamp_min(0.001).log()).abs().mean()
        )
    return z / 3


@torch.no_grad()
def initialize(net, t, x):
    # Keep all temporal filters and output bins. Fit each thin block to teacher residuals.
    b = t.backbone
    s = net.backbone
    for k in ("embed", "norm", "final_layer_norm"):
        getattr(s, k).load_state_dict(getattr(b, k).state_dict())
    net.out.load_state_dict(t.head.out.state_dict())
    z = b.norm(b.embed(x).transpose(1, 2)).transpose(1, 2)
    diagnostics = []
    for dst, src in zip(s.convnext, b.convnext):
        dst.dwconv.load_state_dict(src.dwconv.state_dict())
        dst.norm.load_state_dict(src.norm.state_dict())
        dst.gamma.copy_(src.gamma)
        u = src.act(src.pwconv1(src.norm(src.dwconv(z).transpose(1, 2)))).flatten(0, 1)
        v = src.pwconv2(u)
        importance = u.std(0) * (src.gamma[:, None] * src.pwconv2.weight).norm(dim=0)
        idx = importance.topk(dst.pwconv1.out_features).indices
        dst.pwconv1.weight.copy_(src.pwconv1.weight[idx])
        dst.pwconv1.bias.copy_(src.pwconv1.bias[idx])
        a = u[:, idx]
        mu = a.mean(0)
        mv = v.mean(0)
        a = a - mu
        G = a.T @ a
        G.diagonal().add_(0.0005 * G.diagonal().mean())
        w = torch.linalg.solve(G, a.T @ (v - mv))
        dst.pwconv2.weight.copy_(w.T)
        dst.pwconv2.bias.copy_(mv - mu @ w)
        diagnostics.append(
            float(((a @ w + mv - v) * src.gamma).norm() / ((v - mv) * src.gamma).norm())
        )
        z = src(z)
    return diagnostics
