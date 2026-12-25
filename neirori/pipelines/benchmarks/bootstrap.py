"""Paired bootstrap. Sample prompts with replacement and retain all their rows."""

import json
import sys
from pathlib import Path

import numpy as np


def compare(left, right, repeats=3000, seed=160005):
    def load(p):
        rows = [json.loads(x) for x in Path(p).read_text().splitlines()]
        a = {r["id"]: r for r in rows}
        if len(a) != len(rows):
            raise ValueError("duplicate rows")
        return a

    a, b = load(left), load(right)
    if a.keys() != b.keys() or not a:
        raise ValueError("non-matching samples")
    names = [
        "para" if "para" in next(iter(a.values()))["scores"] else "wer",
        "sim",
        "utmos",
    ]
    groups = {}
    diff = []
    for k, r in a.items():
        if r["prompt"] != b[k]["prompt"]:
            raise ValueError("prompt mismatch")
        groups.setdefault(r["prompt"], []).append(len(diff))
        diff.append(
            [
                (r["scores"][j] - b[k]["scores"][j]) * (100 if i == 0 else 1)
                for i, j in enumerate(names)
            ]
        )
    diff = np.array(diff)
    sums = np.stack([diff[ix].sum(0) for ix in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(groups), size=(repeats, len(groups)))
    values = sums[indices].sum(1) / sizes[indices].sum(1)[:, None]
    return {
        j: dict(
            delta=diff[:, i].mean(),
            ci95=np.percentile(values[:, i], [2.5, 97.5]).tolist(),
        )
        for i, j in enumerate(names)
    }


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
