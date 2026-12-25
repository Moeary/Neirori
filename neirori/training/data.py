"""Counter-seeded, fixed-frame bilingual batches. No corpus-specific paths."""

import json
from collections import defaultdict

import numpy as np
import torch

from ..audio.features import pitch_stats
from ..models.acoustic import mask


class Batches:
    def __init__(self, root, batch, seed=141400, rank=0, world=1, zh=0.55, studio=0.15):
        self.root = root
        self.batch = batch
        self.seed = seed
        self.rank = rank
        self.world = world
        self.zh = zh
        self.studio = studio
        self.bins = defaultdict(list)
        with (root / "pairs.jsonl").open("rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                r = json.loads(line)
                if (
                    r["split"] != "train"
                    or r["ref"] == r["key"]
                    or r["corpus"]
                    not in (
                        "aishell3",
                        "emilia-zh",
                        "emilia-en",
                        "emilia-yodas-zh",
                        "libritts-r",
                    )
                ):
                    raise ValueError("invalid train pair")
                self.bins[
                    (r["lang"], r["studio"], (r["frames"] + 255) // 256 * 256)
                ].append(pos)
        if not self.bins:
            raise ValueError("no train pairs")
        self.bins = {key: np.asarray(x) for key, x in self.bins.items()}

    def __call__(self, step):
        rng = np.random.default_rng([self.seed, step])
        lang = "zh" if rng.random() < self.zh else "en"
        studio = rng.random() < self.studio
        choices = (
            [k for k in self.bins if k[:2] == (lang, studio)]
            or [k for k in self.bins if k[0] == lang]
            or list(self.bins)
        )
        weights = np.array([len(self.bins[k]) for k in choices])
        k = choices[rng.choice(len(weights), p=weights / weights.sum())]
        pool = self.bins[k]
        count = self.world * self.batch
        offsets = rng.choice(pool, count, replace=count > len(pool))[
            self.rank :: self.world
        ]
        rows = []
        with (self.root / "pairs.jsonl").open("rb") as f:
            for pos in offsets:
                f.seek(pos)
                rows.append(json.loads(f.readline()))
        return collate(
            rows, self.root, k[-1], self.seed + step * self.world + self.rank
        )


def collate(rows, root, n, seed):
    B = len(rows)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    b = {
        k: torch.zeros(B, l, d)
        for k, l, d in [
            ("ref", 512, 100),
            ("prefix", 256, 100),
            ("mel", n, 100),
            ("pros", n, 2),
        ]
    }
    b.update(
        ids=torch.zeros(B, 192, dtype=torch.long),
        dur=torch.zeros(B, 192, dtype=torch.long),
        stats=torch.zeros(B, 2),
        sv=torch.zeros(B, 512),
        eres=torch.zeros(B, 192),
        eres_ref=torch.zeros(B, 192),
        dnoise=torch.randn(B, 192, generator=g),
        noise=torch.randn(B, n, 100, generator=g),
        time=torch.rand(B, 1, 1, generator=g),
        dt=torch.rand(B, 1, generator=g),
        positive=torch.tensor(
            [[r["speaker"] == q["speaker"] for q in rows] for r in rows]
        ),
    )
    ref_len = []
    prefix_len = []
    for i, r in enumerate(rows):

        def load(key, suffix="", field="features"):
            with np.load(root / (key + suffix + ".npz")) as data:
                return data[field].astype("f")

        z = load(r["key"])
        ref = load(r["ref"])
        size = len(z)
        if size != sum(r["dur"]) or size > n:
            raise ValueError("alignment")
        b["mel"][i, :size] = torch.from_numpy(z[:, :100])
        b["pros"][i, :size, 0] = torch.from_numpy(
            np.where(z[:, 100] > 0, np.log(z[:, 100].clip(min=1)) - 5.2, -2)
        )
        b["pros"][i, :size, 1] = torch.from_numpy((z[:, 101] + 3) / 2)
        for k in ["ids", "dur"]:
            b[k][i, : len(r[k])] = torch.tensor(r[k])
        for key, limit, sizes in [
            ("ref", 512, ref_len),
            ("prefix", rng.integers(141, 257), prefix_len),
        ]:
            length = min(len(ref), int(limit))
            start = rng.integers(len(ref) - length + 1)
            sizes.append(length)
            segment = ref[start : start + length]
            b[key][i, :length] = torch.from_numpy(segment[:, :100])
            if key == "ref":
                b["stats"][i] = torch.from_numpy(pitch_stats(segment[:, 100]))
        for k, key, name in [
            ("sv", "ref", "sv"),
            ("eres_ref", "ref", "eres"),
            ("eres", "key", "eres"),
        ]:
            b[k][i] = torch.from_numpy(load(r[key], ".vectors", name))
    b.update(
        fl=b["dur"].sum(1),
        tl=(b["ids"] != 0).sum(1),
        rm=mask(torch.tensor(ref_len), 512).unsqueeze(-1),
        pm=mask(torch.tensor(prefix_len), 256).unsqueeze(-1),
    )
    b["fm"] = mask(b["fl"], n).unsqueeze(-1)
    return b
