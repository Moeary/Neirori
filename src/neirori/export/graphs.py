import math

import torch
from torch import nn

from ..frontend.vocabulary import LP, SP, W
from ..models.acoustic import norm


class VoiceEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ref, rm, stats, prefix, pm):
        m = self.m
        e, st, _ = m.voice(norm(ref), rm)
        c = m.cond(torch.cat([e, stats], -1))[:, None]
        st = 0.2 * torch.tanh(st.reshape(1, 4, 4, m.d).mean(2))
        pairs, valid = m.prefix_cache(prefix, pm, c, st)
        return c, st, torch.stack([torch.stack(x) for x in pairs]), valid


def voice_inputs(b):
    length = b["rm"].squeeze(-1).sum(1)
    idx = ((length - 384).clamp_min(0) // 2)[:, None] + torch.arange(
        384, device=length.device
    )[None, :]
    return (
        b["ref"],
        b["rm"],
        b["stats"],
        b["ref"].gather(1, idx[:, :, None].expand(-1, -1, 100)),
        (idx < length[:, None]).unsqueeze(-1),
    )


class DiTStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z, t, expanded, c, style, kv, valid):
        pairs = [(kv[i, 0], kv[i, 1]) for i in range(len(self.m.dit))]
        return self.m.decode_cached(
            z,
            t,
            expanded,
            torch.ones_like(z[:, :, :1], dtype=torch.bool),
            c,
            style,
            (pairs, valid),
        )


class TextDuration(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("tri", torch.triu(torch.ones(192, 192)))
        self.register_buffer("u", torch.arange(1536).reshape(1, -1, 1).float())

    def forward(self, ids, c, style, dnoise, speed):
        m = self.m
        tm = (ids != 0).unsqueeze(-1)
        phone = m.emb(ids)
        x = phone
        for layer in m.text:
            x = layer(x, tm, m.rot(192))
        x = (m.tnorm(x) + 0.35 * phone) * tm
        z = (x + c) * tm
        for i, layer in enumerate(m.rhythm):
            if i < 2:
                z = m.pros[i](z, tm)
            z = layer(z, style, tm)
        p = m.pred(z)
        bias = (
            -0.5 * ((ids >= 4) & (ids < 27)).float()
            + 0.35 * ((ids >= 27) & (ids < W)).float()
            - 0.5 * ((ids == 1) | (ids == 3)).float()
        )
        bias = (
            bias
            - 2.35 * ((ids == 2) | (ids == W)).float()
            - 0.65 * (ids == SP).float()
            + 0.1 * (ids == LP).float()
        )
        p = torch.cat([(p[:, :, 0] + bias).unsqueeze(-1), p[:, :, 1:]], -1) * tm
        d = m.durations(ids, p, z, dnoise, speed)
        end = d @ self.tri
        start = end - d
        a = (self.u - start[:, None] + 1).clamp(0.0, 1.0) * (
            end[:, None] - self.u
        ).clamp(0.0, 1.0)
        phase = (
            (self.u + 0.5 - a @ start[:, :, None]) / (a @ d[:, :, None]).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        basis = torch.cat(
            [phase, phase.square(), (phase * math.pi).sin(), (phase * math.pi).cos()],
            -1,
        )
        anchor = a @ m.acoustic(x, c)
        h = a @ (x + 0.3 * m.position(p)) + m.phase(basis) + m.fuse(anchor)
        valid = (end[:, -1:][:, None] - self.u).clamp(0.0, 1.0)
        expanded, _ = m.smooth_features(h, valid)
        return d, anchor, expanded


def graph_set(m, b):
    v = VoiceEncoder(m)
    text = TextDuration(m)
    dit = DiTStep(m)
    va = voice_inputs(b)
    c, st, kv, valid = v(*va)
    ids = b["ids"].int()
    args = (ids, c, st, b["dnoise"], b["speed"])
    d, anchor, expanded = text(*args)
    n = max(32, min(1536, int(d.sum())))
    return [
        (
            "voice_encoder",
            v,
            va,
            ["ref", "rm", "stats", "prefix", "pm"],
            ["c", "style", "kv", "valid"],
            {},
        ),
        (
            "text_duration",
            text,
            args,
            ["ids", "c", "style", "dnoise", "speed"],
            ["duration", "anchor", "expanded"],
            {},
        ),
        (
            "dit_step",
            dit,
            (
                anchor[:, :n] + b["noise"][:, :n] * 0.62,
                b["time"],
                expanded[:, :n],
                c,
                st,
                kv,
                valid,
            ),
            ["z", "t", "expanded", "c", "style", "kv", "valid"],
            ["velocity"],
            {k: {1: "frames"} for k in ("z", "expanded", "velocity")},
        ),
    ]
