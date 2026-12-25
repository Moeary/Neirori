"""ONNX CPU runner for the exact 4 browser graphs and shared blob."""

import hashlib
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ..frontend import words
from ..frontend.vocabulary import LP, SP


def digest(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def noise(n, seed, tau):
    x = seed & 0xFFFFFFFF

    def u():
        nonlocal x
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        return (x + 0.5) / 4294967296.0

    a = np.empty(n, dtype=np.float32)
    for k in range(0, n, 2):
        s = math.sqrt(-2 * math.log(u())) * tau
        theta = 2 * math.pi * u()
        a[k] = s * math.cos(theta)
        if k + 1 < n:
            a[k + 1] = s * math.sin(theta)
    return a


def chunks(text):
    all = words(text)
    i = 0
    while i < len(all):
        end = i
        length = 2
        cost = 0
        stop = -1
        phrase = -1
        while end < len(all):
            _, p, g = all[end]
            extra = len(p) + int(end != i)
            frames = sum(5 if x < 27 else 16 if x < 207 else 8 for x in p) + (
                0 if end == i else 26 if g == LP else 13 if g == SP else 0
            )
            if end > i and (length + extra > 182 or cost + frames > 870):
                break
            if length + extra > 192:
                raise ValueError("single token too long")
            if cost >= 220:
                if g == LP:
                    stop = end
                elif g == SP:
                    phrase = end
            cost += frames
            length += extra
            end += 1
        if end < len(all):
            end = stop if stop > i else phrase if phrase > i else end
        ids = [1]
        for j in range(i, end):
            if j != i:
                ids.append(all[j][2])
            ids.extend(all[j][1])
        yield ids + [3]
        i = end


def session(p, threads=4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(p), sess_options=opts, providers=["CPUExecutionProvider"]
    )


class Runtime:
    def __init__(self, p, tier, config):
        p = Path(p)
        model_dir = (
            p / tier / "onnx"
            if (p / tier / "onnx" / "dit_step.onnx").is_file()
            else p / tier
        )
        voc_path = (
            p / "vocos-tiny" / "neirori-v1-vocos-tiny.onnx"
            if (p / "vocos-tiny" / "neirori-v1-vocos-tiny.onnx").is_file()
            else p / "vocos_tiny.onnx"
        )
        self.voice, self.text, self.dit = [
            session(model_dir / (k + ".onnx"))
            for k in ["voice_encoder", "text_duration", "dit_step"]
        ]
        self.voc = session(voc_path)
        self.cfg = config

    def prepare(self, ref, rm, stats):
        n = int(rm.sum())
        i = max(0, (n - 384) // 2)
        args = dict(
            ref=ref[None],
            rm=rm[None],
            stats=stats[None],
            prefix=ref[None, i : i + 384],
            pm=rm[None, i : i + 384],
        )
        self.c, self.st, self.kv, self.valid = self.voice.run(None, args)

    def run(self, ids, dnoise, eps, steps=None, tau=None, speed=1.0):
        tau = tau or self.cfg["tau"]
        steps = steps or self.cfg["steps"]
        c, st, kv, valid = self.c, self.st, self.kv, self.valid
        a = np.zeros((1, 192), np.int32)
        a[0, : len(ids)] = ids
        dur, mu, h = self.text.run(
            None,
            dict(
                ids=a,
                c=c,
                style=st,
                dnoise=dnoise.reshape(1, 192),
                speed=np.array([[speed]], np.float32),
            ),
        )
        n = int(dur.sum())
        if not 2 <= n <= 1536:
            raise ValueError("duration bound")
        z = mu[:, :n] + (
            noise(n * 100, eps, tau).reshape(1, n, 100)
            if isinstance(eps, int)
            else eps[None, :n] * tau
        )
        for k in range(steps):
            (v,) = self.dit.run(
                None,
                dict(
                    z=z,
                    t=np.full((1, 1, 1), k / steps, "f"),
                    expanded=h[:, :n],
                    c=c,
                    style=st,
                    kv=kv,
                    valid=valid,
                ),
            )
            z = z + v / steps
        mel = (z * 3 - 5).transpose(0, 2, 1).copy()
        mag, cs, sn = [torch.from_numpy(a) for a in self.voc.run(None, dict(mel=mel))]
        w = torch.istft(
            torch.complex(mag * cs, mag * sn).transpose(1, 2),
            1024,
            256,
            window=torch.hann_window(1024),
            center=True,
        )[0].numpy()
        assert len(w) == (n - 1) * 256 and np.isfinite(w).all()
        return w, dur[0], mel[0].T

    def render(self, text, seed=91027):
        parts = list(chunks(text))
        waves = []
        for i, part in enumerate(parts):
            waves.append(self.run(part, noise(192, seed + i + 17289, 1.0), seed + i)[0])
        return np.concatenate(waves), len(parts)
