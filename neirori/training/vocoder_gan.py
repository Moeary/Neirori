import math

import torch
import torch.nn.functional as F
from torch import nn


class Critic(nn.Module):
    def __init__(self, wave):
        super().__init__()
        channels = (1, 16, 32, 64, 96, 1)
        layers = []
        for i, (a, b) in enumerate(zip(channels, channels[1:])):
            k = (7, 1) if wave else (3, 5)
            st = ((4, 1) if wave else (2, 3)) if i < 4 else (1, 1)
            layers.append(nn.Conv2d(a, b, k, stride=st, padding=(k[0] // 2, k[1] // 2)))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, frozen=False):
        features = []
        for i, m in enumerate(self.layers):
            x = (
                F.conv2d(x, m.weight.detach(), m.bias.detach(), m.stride, m.padding)
                if frozen
                else m(x)
            )
            if i < 4:
                x = F.leaky_relu(x, 0.15)
            features.append(x)
        return features


class Judges(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList(Critic(True) for _ in range(3))
        self.mrd = nn.ModuleList(Critic(False) for _ in range(3))

    def forward(self, y, spec, frozen=False):
        ret = []
        for m, k in zip(self.mpd, [3, 7, 11]):
            n = y.size(1) // k * k
            ret.append(m((y[:, :n] * 8.0).reshape(len(y), 1, -1, k), frozen))
        for m, s in zip(self.mrd, spec):
            ret.append(m((s.log() * 0.25)[:, None], frozen))
        return ret


def mr(st, sr):
    return sum(
        (a.log() - b.log()).abs().mean()
        + ((a - b).square().mean() + 1e-8).sqrt()
        / b.square().mean().clamp_min(0.0001).sqrt()
        for a, b in zip(st, sr)
    ) / len(st)


import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from ..models.perceptual import network
from ..models.vocos_tiny import Tiny
from .backends import initialize, wrap

N = 192
length = (N - 3) * 256


def cossin(n, f, scale):
    a = (
        torch.arange(n, dtype=torch.double)[:, None]
        * torch.arange(f, dtype=torch.double)[None, :]
        * (2 * math.pi / scale)
    )
    return torch.cat([a.cos(), -a.sin()], 1).float()


class Spectra:
    def __init__(self, dev):
        win = torch.hann_window(1024)
        w = torch.full((513,), 2 / 1024.0)
        w[[0, -1]] = 1 / 1024.0
        self.inv = (
            (cossin(1024, 513, 1024) * w.repeat(2) * win[:, None])
            .T.contiguous()
            .to(dev)
        )
        self.fourier = {}
        for n in (512, 1024, 2048):
            self.fourier[n] = (
                cossin(n, n // 2 + 1, n) * torch.hann_window(n)[:, None]
            ).to(dev)
        # 25 ms frames at 24 kHz with 10 ms stride. Evaluate 0..8k on 16k Kaldi bin frequencies.
        from torchaudio.compliance.kaldi import get_mel_banks

        bank, _ = get_mel_banks(80, 512, 16000, 20, 0, 100, -500, 1)
        self.mel = F.pad(bank, (0, 1)).T.contiguous().to(dev)
        self.k = (
            cossin(400, 257, 512)
            * torch.hann_window(400, periodic=False).pow(0.85)[:, None]
        ).to(dev)
        import soxr

        # Two polyphase rows, sampled from the same HQ resampler as the scoring path.
        width = 384
        impulses = np.zeros((24576, 3), dtype="f")
        for i in range(3):
            impulses[12288 + i, i] = 1.0
        response = soxr.resample(impulses, 24000, 16000, quality="HQ")
        taps = np.arange(-width, width + 1)
        q, r = np.divmod(taps, 3)
        kernel = np.stack([response[8192 + u - 2 * q, r] for u in range(2)])
        matrix = torch.zeros(1152, 256)
        for j in range(128):
            matrix[3 * j : 3 * j + 769, 2 * j : 2 * j + 2] = torch.from_numpy(kernel.T)
        self.resample = matrix.to(dev)
        self.frames = (N - 3) * 256 // 384
        self.residx = (
            (torch.arange(self.frames)[:, None] * 384 + torch.arange(1152)[None, :])
            .flatten()
            .to(dev)
        )
        self.sel = (
            (
                torch.arange(0, (N - 3) * 256 * 2 // 3 - 399, 160)[:, None]
                + torch.arange(400)[None]
            )
            .flatten()
            .to(dev)
        )
        self.indices = {
            n: (
                torch.arange(0, (N - 3) * 256 - n + 1, hop)[:, None]
                + torch.arange(n)[None]
            )
            .flatten()
            .to(dev)
            for n, hop in [(600, 240), (512, 128), (1024, 256), (2048, 512)]
        }

    def invwave(self, log, p):
        mag = log.exp()
        c = torch.cat([mag * p.cos(), mag * p.sin()], -1)
        f = (c @ self.inv).view(len(c), N, 4, 256)
        y = sum(f[:, 3 - j : N - j, j] for j in range(4)).flatten(1) / 1.5
        return y, c

    def down(self, y):
        z = (
            F.pad(y, (384, 384))
            .index_select(1, self.residx)
            .view(len(y), self.frames, 1152)
        )
        return (z @ self.resample).flatten(1)

    def fbank(self, y):
        z = y.index_select(1, self.sel).reshape(len(y), -1, 400)
        z = z - z.mean(-1, True)
        z = z - 0.97 * torch.cat([z[:, :, :1], z[:, :, :-1]], -1)
        r, i = (z @ self.k).chunk(2, -1)
        e = ((r * r + i * i) @ self.mel).clamp_min(torch.finfo(torch.float32).eps).log()
        return e - e.mean(1, True)

    def spectrum(self, y, n):
        z = y.index_select(1, self.indices[n]).reshape(len(y), -1, n)
        r, i = (z @ self.fourier[n]).chunk(2, -1)
        return (r.square() + i.square() + 1e-6).sqrt()


def parts(net, x):
    h = net.backbone(x)
    w = (net.out if isinstance(net, Tiny) else net.head.out)(h)
    l, p = w.float().chunk(2, -1)
    return l.clamp(-16, 4.605170186), p, h.float()


class Gen(Tiny):
    def forward(self, x):
        l, p, h = parts(self, x)
        return self.dsp.invwave(l, p)[0], l, p


def crops(data, batch, rank, steps):
    pools = {}
    with (data / "pairs.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("expected train")
            if row["frames"] >= N:
                pools.setdefault((row["lang"], row["studio"]), []).append(row["key"])
    if not pools:
        raise ValueError("no 192-frame crops")
    for i in range(steps):
        rng = np.random.default_rng([825173, i, rank])
        xs = []
        ys = []
        for _ in range(batch):
            pool = pools.get(
                ("zh" if rng.random() < 0.55 else "en", rng.random() < 0.18),
                next(iter(pools.values())),
            )
            with np.load(data / (pool[rng.integers(len(pool))] + ".npz")) as z:
                feat = z["features"]
                k = rng.integers(len(feat) - N + 1)
                start = (k + 1) * 256
                xs.append(feat[k : k + N, :100])
                ys.append(z["pcm"][start : start + length])
        yield (
            torch.tensor(np.stack(xs), dtype=torch.float32)
            .transpose(1, 2)
            .contiguous(),
            torch.tensor(np.stack(ys)),
        )


def train(cfg, data, vocoder, speaker, out, device, batch):
    dev, rank, world = initialize(device)
    end = cfg["steps"]
    start = 0
    scale = cfg["peak"] / 3.3e-5
    it = crops(data, batch, rank, end)
    net = Gen()
    net.load_state_dict(load_file(str(vocoder)))
    net.to(dev)
    net.dsp = Spectra(dev)
    er = network()
    er.load_state_dict(torch.load(speaker, weights_only=True, map_location="cpu"))
    er.eval().requires_grad_(False).to(dev)
    discs = Judges().to(dev)
    g = wrap(net, dev)
    d = wrap(discs, dev)
    go = torch.optim.AdamW(
        net.parameters(), lr=3.0e-5, betas=(0.9, 0.98), weight_decay=0.001
    )
    do = torch.optim.AdamW(
        discs.parameters(), lr=0.00012, betas=(0.8, 0.99), weight_decay=0.0005
    )
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    dsp0 = net.dsp
    out.mkdir(parents=True, exist_ok=True)

    def spec(y):
        return [dsp0.spectrum(y, n) for n in (512, 1024, 2048)]

    for i, (x, real) in enumerate(it, start + 1):
        x, real = x.to(dev, non_blocking=False), real.to(dev, non_blocking=False)
        lr = (
            scale
            * 0.000033
            * min(1, i / 100)
            * (0.14 + 0.86 * math.cos(0.5 * math.pi * i / end) ** 2)
        )
        go.param_groups[0]["lr"] = lr
        do.param_groups[0]["lr"] = 4 * lr
        go.zero_grad(set_to_none=False)
        do.zero_grad(set_to_none=False)
        fake, l, p = g(x)
        sf = spec(fake)
        sr = spec(real)
        both = torch.cat((real, fake), 0)
        sb = [torch.cat((a, b), 0) for a, b in zip(sr, sf)]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            h = d(both.detach(), [s.detach() for s in sb])
            dl = 0.0
            for maps in h:
                a, b = maps[-1].float().chunk(2)
                dl = dl + F.relu(1 - a).mean() + F.relu(1 + b).mean()
            dl = dl / len(h)
        dl.backward()
        torch.nn.utils.clip_grad_norm_(discs.parameters(), 3.0, error_if_nonfinite=True)
        do.step()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            h = discs(both, sb, True)
            ad = 0.0
            feat = 0.0
            for maps in h:
                ad = ad - maps[-1].float().chunk(2)[1].mean()
                for layer in maps[:-1]:
                    a, b = layer.chunk(2)
                    feat = feat + (a.detach() - b).abs().float().mean()
            ad = ad / 6
            feat = feat / 24
        fs = dsp0.fbank(dsp0.down(fake))
        fr = dsp0.fbank(dsp0.down(real))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            with torch.no_grad():
                u = F.normalize(er(fr).float(), dim=-1)
            v = F.normalize(er(fs).float(), dim=-1)
        sim = 1 - (u * v).sum(-1).mean()
        spec_loss = mr(sf, sr)
        bank = (fs - fr).abs().mean()
        rms = (
            (
                fake.square().mean(1).clamp_min(1e-7).log()
                - real.square().mean(1).clamp_min(1e-7).log()
            )
            .abs()
            .mean()
        )
        peak = F.relu(fake.abs() - 0.98).square().mean()
        loss = (
            spec_loss
            + 0.13 * bank
            + 2.3 * sim
            + 0.06 * rms
            + 5 * peak
            + min(1.0, i / 400) * (0.065 * ad + 1.25 * feat)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        go.step()

        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, max(0.001, 9 / (10 + i)))
        if rank == 0 and (i % cfg["save_every"] == 0 or i == end):
            print(i, float(loss.detach()), float(dl.detach()), flush=True)
            with (out / f"vocoder-{i:06d}.pt").open("xb") as f:
                torch.save(
                    dict(
                        ema=ema,
                        net=net.state_dict(),
                        disc=discs.state_dict(),
                        go=go.state_dict(),
                        do=do.state_dict(),
                        step=i,
                    ),
                    f,
                )


if __name__ == "__main__":
    import argparse

    import yaml

    p = argparse.ArgumentParser()
    for k in ["data", "vocoder", "speaker", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "configs/train/vocos_tiny_gan.yaml",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4)
    a = vars(p.parse_args())
    train(yaml.safe_load(a.pop("config").read_text()), **a)
