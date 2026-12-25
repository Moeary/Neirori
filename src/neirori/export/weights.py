"""Convert a trusted EMA checkpoint into a strict, CPU-loadable inference state."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ..models.acoustic import Compact, Teacher
from ..models.vocos_tiny import Tiny


def convert(path, out, tier):
    if out.exists():
        raise FileExistsError(out)
    raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    plan = raw.get("plan")
    if tier == "base":
        net = Teacher()
        net.voice.distill = net.voice.distill_eres = torch.nn.Identity()
    elif tier == "voc":
        net = Tiny()
    else:
        net = Compact(tier, plan)
    state = {
        k: v.detach().float().contiguous().clone()
        for k, v in raw["ema"].items()
        if not k.startswith(("voice.distill.", "voice.distill_eres."))
    }
    net.load_state_dict(state, strict=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    save_file(
        state,
        str(out),
        metadata={"tier": tier, "plan": json.dumps(plan), "format": "pt"},
    )
    loaded = load_file(str(out))
    net.load_state_dict(loaded, strict=True)
    assert all(
        torch.equal(loaded[k], v) and torch.isfinite(v).all() for k, v in state.items()
    )
    print(tier, sum(p.numel() for p in net.parameters()), out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("tier", choices=["base", "small", "tiny", "voc"])
    convert(**vars(p.parse_args()))
