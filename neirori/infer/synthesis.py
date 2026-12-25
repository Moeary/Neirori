import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..audio.features import read_audio, reference
from ..models.acoustic import Compact, Teacher, alignment, norm, unnorm
from ..models.vocos_tiny import Tiny, inverse
from .runtime import Runtime, chunks, noise


def load_acoustic(path, device="cpu"):
    with safe_open(str(path), framework="pt") as f:
        info = f.metadata()
    tier = info["tier"]
    model = Teacher() if tier == "base" else Compact(tier, json.loads(info["plan"]))
    if tier == "base":
        model.voice.distill = model.voice.distill_eres = torch.nn.Identity()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().to(device)


class TorchRuntime:
    def __init__(self, root, tier, device):
        self.device = device
        self.net = load_acoustic(
            root / tier / f"neirori-v1-{tier}.safetensors", device
        )
        self.voc = Tiny()
        self.voc.load_state_dict(
            load_file(str(root / "vocos-tiny" / "neirori-v1-vocos-tiny.safetensors"))
        )
        self.voc.eval().to(device)

    @torch.inference_mode()
    def prepare(self, ref, rm, stats):
        self.ref, self.mask, self.stats = [
            torch.from_numpy(v[None]).to(self.device) for v in [ref, rm, stats]
        ]
        self.voice = self.net.voice(norm(self.ref), self.mask)
        self.kv = None

    @torch.inference_mode()
    def run(self, ids, dnoise, eps, steps, tau, speed=1.0):
        a = self.net
        tokens = torch.tensor([ids + [0] * (192 - len(ids))], device=self.device)
        x, p, c, style, _, _, ctx = a.encode_bilingual(tokens, self.stats, self.voice)
        if self.kv is None:
            i = max(0, (int(self.mask.sum()) - 384) // 2)
            self.kv = a.prefix_cache(
                self.ref[:, i : i + 384], self.mask[:, i : i + 384], c, style
            )
        dur = a.durations(
            tokens, p, ctx, torch.as_tensor(dnoise[None], device=self.device), speed
        )
        n = int(dur.sum())
        if not 2 <= n <= 1536:
            raise ValueError("Duration out of range. Split the phrase.")
        mask = torch.ones(1, n, 1, dtype=torch.bool, device=self.device)
        mu, h = a.features(alignment(dur.long(), n), x, p, c, dur.unsqueeze(-1), mask)
        z = mu + torch.as_tensor(
            noise(n * 100, eps, tau).reshape(1, n, 100), device=self.device
        )
        for i in range(steps):
            z = (
                z
                + a.decode_cached(
                    z, z.new_full((1, 1, 1), i / steps), h, mask, c, style, self.kv
                )
                / steps
            )
        mel = unnorm(z)
        mag, cs, sn = self.voc(mel.transpose(1, 2))
        wave = inverse(torch.complex(mag * cs, mag * sn))
        return tuple(q[0].cpu().numpy() for q in [wave, dur, mel])


class Synthesizer:
    """Use the complete release tree or point an ONNX instance directly at models/."""

    sample_rate = 24000

    def __init__(self, root="hf_release", tier="small", backend="onnx", device="cpu"):
        self.steps, self.tau = {
            "base": (16, 0.64),
            "small": (4, 0.5),
            "tiny": (4, 0.4),
        }[tier]
        root = Path(root)
        if backend == "torch":
            self.engine = TorchRuntime(root, tier, device)
        elif backend == "onnx" and tier != "base":
            models_root = (
                root
                if (root / tier / "onnx" / "dit_step.onnx").is_file()
                or (root / tier / "dit_step.onnx").is_file()
                else root / "models"
            )
            self.engine = Runtime(
                models_root,
                tier,
                dict(steps=self.steps, tau=self.tau),
            )
        else:
            raise ValueError("Use torch for Base, torch or onnx for students")

    def set_voice(self, path):
        self.engine.prepare(*reference(read_audio(path)))
        return self

    def speak(self, text, steps=None, tau=None, speed=1.0, seed=91027):
        if not 0.75 <= speed <= 1.35 or (
            steps is not None and steps not in (2, 4, 8, 16)
        ):
            raise ValueError("Invalid speed or step count")
        self.durations = []
        waves = []
        for i, ids in enumerate(chunks(text)):
            w, d, _ = self.engine.run(
                ids,
                noise(192, seed + i + 17289, 1.0),
                seed + i,
                steps or self.steps,
                self.tau if tau is None else tau,
                speed,
            )
            if not np.isfinite(w).all():
                raise FloatingPointError("Non-finite output")
            waves.append(w)
            self.durations.append(d)
        return np.concatenate(waves)
