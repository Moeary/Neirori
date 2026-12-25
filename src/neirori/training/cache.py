"""Generate or replay seed-indexed 16-step endpoints without any evaluation data."""

import hashlib
import json
from pathlib import Path

import torch

from .reflow import trajectory


def identity(data, base, settings):
    h = hashlib.sha256()
    for path in (data / "pairs.jsonl", base):
        with path.open("rb") as f:
            while block := f.read(2**20):
                h.update(block)
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()


class Cache:
    def __init__(self, directory, job, count, rank):
        self.root = Path(directory) / job / f"worker-{rank}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.count = count

    def step(self, step):
        return 1 + (step - 1 - (step - 1) // 4) % self.count

    def batch(self, step, teacher, b):
        target = self.root / f"{self.step(step):08d}.pt"
        if target.is_file():
            state = torch.load(target, map_location=b["ids"].device, weights_only=True)
            if not torch.equal(state.pop("tokens"), b["ids"]):
                raise ValueError("cache inputs changed")
            return dict(b, **state)
        result = trajectory(teacher, b)
        tmp = target.with_suffix(".part")
        values = {
            k: result[k].cpu() for k in ("noise", "dur", "fl", "fm", "trajectory")
        }
        values["trajectory"] = values["trajectory"].half()
        values["tokens"] = b["ids"].cpu()
        torch.save(values, tmp)
        tmp.replace(target)
        result["trajectory"] = result["trajectory"].half()
        return result
