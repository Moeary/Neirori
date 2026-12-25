"""Train a Mel-domain speaker teacher from paired, audio-domain ERes vectors."""

import argparse
import math
from pathlib import Path

import torch

from ..models.perceptual import MelERes2Net
from .backends import initialize, wrap
from .data import Batches


def fit(a):
    device, rank, world = initialize(a.device)
    torch.manual_seed(141050)
    net = MelERes2Net(speaker=a.speaker)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    net.to(device).eval()
    model = wrap(net, device)
    fast = []
    slow = []
    for k, v in net.named_parameters():
        group = (
            fast
            if k.startswith(
                (
                    "adapt.",
                    "proj.",
                    "net.layer3_downsample.",
                    "net.layer2_downsample.",
                    "net.seg_1.",
                )
            )
            else slow
        )
        group.append(v)
    opt = torch.optim.AdamW(
        [dict(params=fast), dict(params=slow)],
        lr=0.00007,
        betas=(0.9, 0.98),
        weight_decay=0.001,
    )
    sampler = Batches(a.data, a.batch, 141450, rank, world)
    a.out.mkdir(exist_ok=True, parents=True)
    for i in range(1, a.steps + 1):
        b = sampler(i)
        x = b["mel"]
        length = b["fl"]
        fraction = 0.55 + 0.45 * torch.rand(len(length))
        span = (length * fraction).long()
        start = ((length - span) * torch.rand(len(length))).long()
        ix = torch.arange(x.shape[1])[None] + start[:, None]
        valid = (ix < (start + span)[:, None]).unsqueeze(-1)
        crop = (
            x.gather(1, ix.clamp_max(x.size(1) - 1)[:, :, None].expand(-1, -1, 100))
            * valid
        )
        lr = (
            0.00007
            * min(1.0, i / 50)
            * (0.1 + 0.9 * math.cos(0.5 * math.pi * i / a.steps) ** 2)
        )
        opt.param_groups[0]["lr"] = lr
        opt.param_groups[1]["lr"] = 0.18 * lr if a.init else lr
        opt.zero_grad(set_to_none=True)
        pred = model(crop.to(device), valid.to(device))
        loss = (
            (1 - (pred * b["eres"].to(device)).sum(-1)) * fraction.to(device)
        ).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if rank == 0 and (i % 500 == 0 or i == a.steps):
            with (a.out / f"mel-{i:06d}.pt").open("xb") as f:
                torch.save(net.state_dict(), f)
            print(i, float(loss.detach()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path)
    source.add_argument(
        "--speaker",
        type=Path,
        help="Initialize the trunk from a waveform ERes2Net state dict",
    )
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    fit(p.parse_args())
