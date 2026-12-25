"""Validate and build the unified Moear/Neirori-V1 Hub snapshot and verify hf_space/."""

import gzip
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "hf_release"
SPACE_DIR = ROOT / "hf_space"
WEIGHTS = {
    "base/neirori-v1-base.safetensors": ("base", 49391093),
    "small/neirori-v1-small.safetensors": ("small", 15235061),
    "tiny/neirori-v1-tiny.safetensors": ("tiny", 6955061),
    "vocos-tiny/neirori-v1-vocos-tiny.safetensors": ("voc", 2478050),
}
GRAPHS = {"voice_encoder.onnx", "text_duration.onnx", "dit_step.onnx", "weights.bin"}
DOC_FILES = (
    "ARCHITECTURE",
    "BENCHMARKS",
    "DATA_PIPELINE",
    "MODEL_CARD",
    "REPRODUCE",
    "TRAIN_ASCEND",
    "TRAIN_CUDA",
)
ASSET_FILES = ("neirori-logo.png", "pareto-frontier.png")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(root):
    out = root / "SHA256SUMS.txt"
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p != out]
    if any(
        p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) for p in files
    ):
        raise ValueError("Untrusted path")
    out.write_text(
        "".join(sha(p) + "  " + p.relative_to(root).as_posix() + "\n" for p in files),
        encoding="utf8",
        newline="\n",
    )
    verify(root)


def verify(root):
    checks = (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    for line in checks:
        expected, rel = line.split("  ", 1)
        file = (root / rel).resolve()
        if not file.is_relative_to(root.resolve()) or sha(file) != expected:
            raise ValueError(rel)
    if len(checks) != sum(p.is_file() for p in root.rglob("*")) - 1:
        raise ValueError("Incomplete manifest")
    print(root.name, len(checks), "files verified")


def copy_docs(p):
    for name in ("NOTICE", "LICENSE", "LICENSE-WEIGHTS"):
        shutil.copyfile(ROOT / name, p / name)
    for name in DOC_FILES:
        shutil.copyfile(ROOT / "docs" / (name + ".md"), p / (name + ".md"))
    assets_out = p / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        shutil.copyfile(ROOT / "docs/assets" / name, assets_out / name)
    shutil.copytree(
        ROOT / "neirori/studio/public/licenses", p / "licenses", dirs_exist_ok=True
    )


def verify_weights():
    for rel, (tier, count) in WEIGHTS.items():
        p = OUT / rel
        with safe_open(str(p), framework="pt") as f:
            if f.metadata()["tier"] != tier:
                raise ValueError((rel, f.metadata()))
            params = sum(f.get_tensor(k).numel() for k in f.keys())
            if params != count or any("distill" in k for k in f.keys()):
                raise ValueError((rel, params))
    for tier in ("small", "tiny"):
        base = OUT / tier / "onnx"
        spec = json.loads((base / "model.json").read_bytes())
        if spec["tier"] != tier or set(spec["files"]) != GRAPHS:
            raise ValueError(f"Unexpected ONNX layout for {tier}")
        for name, info in spec["files"].items():
            if sha(base / name) != info["sha256"]:
                raise ValueError((tier, name))
    voc_onnx = OUT / "vocos-tiny/neirori-v1-vocos-tiny.onnx"
    if not voc_onnx.is_file() or voc_onnx.stat().st_size < 1_000_000:
        raise ValueError("Missing or invalid vocos-tiny ONNX")


def sync_frontend():
    front = OUT / "frontend"
    front.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "neirori/audio/mel.f32", front / "neirori-v1-mel.f32")
    lex = gzip.decompress((ROOT / "neirori/frontend/lexicon.json.gz").read_bytes())
    (front / "neirori-v1-lexicon-bi.json").write_bytes(lex)


def write_readme():
    card_body = (
        (OUT / "MODEL_CARD.md").read_text(encoding="utf8").split("\n", 1)[1].strip()
    )
    readme = f"""---
license: cc-by-nc-4.0
language:
  - zh
  - en
pipeline_tag: text-to-speech
tags:
  - audio
  - text-to-speech
  - bilingual
  - voice-cloning
  - flow-matching
  - onnx
  - webgpu
  - wasm
---

<p align="center"><img src="assets/neirori-logo.png" width="400" alt="Neirori"></p>
<p align="center"><strong>Bilingual (Mandarin + English) zero-shot voice-cloning TTS — 21 MB pure-browser WebGPU/WASM streaming &amp; full open training stack.</strong></p>
<p align="center"><a href="https://github.com/Moeary/Neirori">GitHub (Moeary/Neirori)</a> · <a href="https://huggingface.co/spaces/Moear/Neirori">Live Browser Space</a> · <a href="BENCHMARKS.md">Full Benchmarks</a> · <a href="DATA_PIPELINE.md">Data Cleaning</a> · <a href="TRAIN_CUDA.md">CUDA Training</a> · <a href="TRAIN_ASCEND.md">Ascend CANN Training</a></p>

## Highlights

- **Zero reference transcript (`0 ref_text`)**: clone any voice from a few seconds of Mandarin or English audio without transcribing the prompt; synthesize Mandarin, English and code-switched scripts in the same voice.
- **Pure-browser real-time streaming**: `Neirori-V1-Small` (`33.22 MB` core) and `Neirori-V1-Tiny` (`21.44 MB` core) run directly in Chrome/Edge via WebGPU (`RTF 0.025–0.028`) or multithreaded WASM (`RTF 0.056–0.106`) with `AudioWorklet` long-form streaming.
- **Open-source sub-55M Pareto frontier**: trained on `4,367 h` — `Small` (`17.7M` total) surpasses closed-weights `LeanTTS-13M-MF` (`18.9M`) on both Mandarin (`2.51 vs 2.41`) and English (`3.44 vs 3.12`) UTMOS; `Tiny` (`9.4M` total) outperforms `120M` `MOSS-TTS-Nano` on both ZH CER (`3.01% vs 3.62%`) and EN WER (`2.42% vs 4.50%`).
- **Full open-source reproducibility**: complete code for [data cleaning &amp; alignment](DATA_PIPELINE.md), [NVIDIA CUDA training](TRAIN_CUDA.md), [Huawei Ascend CANN container training](TRAIN_ASCEND.md), structured pruning, Reflow distillation, GAN vocoder tuning and browser ONNX export lives at [Moeary/Neirori](https://github.com/Moeary/Neirori).

---

## Pareto Frontier &amp; Small-Model Comparison (`Seed-TTS-Eval`)

![Neirori V1 Parameter-Quality Pareto Frontier](assets/pareto-frontier.png)

Evaluated on **Seed-TTS-Eval** (ZH 2,020 utterances, EN 1,088 utterances) with zero reference transcripts and our shared 2.48M GAN vocoder:

| System | Open Weights | Params (M) | Ref. text | Train h | NFE | ZH CER % ↓ | ZH SIM-o ↑ | ZH UTMOS ↑ | EN WER % ↓ | EN SIM-o ↑ | EN UTMOS ↑ |
|---|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth · local | — | — | — | — | — | 1.420 / 1.254 | .7550 | 2.782 | 2.143 | .7338 | 3.527 |
| **Neirori-V1-Base** | **Yes** | **49.39 + 2.48** | **No** | 4,367 | 16 | 2.177 / **1.901** | .6286 | **2.756** | **2.204** | .4358 | **3.565** |
| **Neirori-V1-Small** | **Yes** | **15.24 + 2.48** | **No** | 4,367 | 4 | 2.548 / **2.394** | .6018 | **2.513** | **2.371** | .4250 | **3.438** |
| **Neirori-V1-Tiny** | **Yes** | **6.96 + 2.48** | **No** | 4,367 | 4 | 3.140 / **3.014** | .5606 | 2.273 | **2.420** | .3739 | 3.271 |
| [LeanTTS-13M-MF](https://arxiv.org/pdf/2610.34408#page=3) | No | 18.90 total | — | — | 4 | 2.02 | .623 | 2.41 | 2.32 | .483 | 3.12 |
| [MOSS-TTS-Nano](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | Yes | ~120 total | No | — | AR | 3.62 | .64 | — | 4.50 | .50 | — |
| [M5-TTS CPT](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | Yes | 50 LM + codec | Yes | ~400,000 | AR | 1.70 | .64 | — | 3.60 | .53 | — |
| [M5-TTS GRPO](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | Yes | 50 LM + codec | Yes | ~400,000 | AR | 1.37 | .65 | — | 2.91 | .53 | — |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | Yes | 123 + Vocos | Yes | 100,000 | 4 | 1.39 | .748 | 3.16 | 1.64 | .679 | 3.91 |

*Neirori ZH CER reports plain Paraformer / SeACo (SeACo aligns with LeanTTS and ZipVoice GT `1.25%`). External rows are reproduced from authors' papers; different datasets, scoring stacks and prompt protocols limit strict 1:1 ranking.*

### Cross-Lingual &amp; Zero-Shot Summary (`CV3-Eval`, 2,624 utterances)

| Subset | n | Small Error % ↓ | Tiny Error % ↓ | Small / Tiny ERes ↑ | Small / Tiny DNSMOS OVRL ↑ |
|---|---:|---:|---:|---:|---:|
| ZH (SeACo CER) | 710 | 6.48 | 6.88 | .5547 / .5351 | 3.076 / 3.021 |
| EN (Weighted WER) | 714 | 3.77 | 4.06 | .3866 / .3588 | 3.075 / 3.041 |
| Cross-lingual → ZH (CER) | 600 | 6.36 | 6.59 | .4254 / .4091 | 3.114 / 3.077 |
| Cross-lingual → EN (WER) | 600 | 5.43 | 5.54 | .3987 / .3732 | 3.092 / 3.064 |

Full sub-group breakdowns (hard, emotion, early Tiny ablation) and 95% paired bootstrap confidence intervals are in [BENCHMARKS.md](BENCHMARKS.md).

---

## Repository Layout &amp; Browser Speed

| Directory | Contents | Parameters | Browser Core | NFE · τ | WebGPU RTF | WASM ×4 RTF | WASM ×1 RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| `base/` | `neirori-v1-base.safetensors` | 49.39M | — | 16 · .64 | — | — | — |
| `small/` | `neirori-v1-small.safetensors` + `onnx/` | 15.24M | 33.22 MB | 4 · .50 | .0280 | .1059 | .2152 |
| `tiny/` | `neirori-v1-tiny.safetensors` + `onnx/` | 6.96M | 21.44 MB | 4 · .40 | .0253 | .0559 | .1081 |
| `vocos-tiny/` | `neirori-v1-vocos-tiny.{{safetensors,onnx}}` | 2.48M | 4.99 MB | — | — | — | — |
| `frontend/` | `neirori-v1-lexicon-bi.json` + `neirori-v1-mel.f32` | — | 4.22 MB | — | — | — | — |

Keep all five files inside `small/onnx/` or `tiny/onnx/` (`voice_encoder.onnx`, `text_duration.onnx`, `dit_step.onnx`, `weights.bin`, `model.json`) together. Verify file integrity with [SHA256SUMS.txt](SHA256SUMS.txt).

---

## Quick Start

```sh
git clone https://github.com/Moeary/Neirori.git && cd Neirori
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve          # Local Browser Studio at http://127.0.0.1:4174/
```

```python
from neirori import Synthesizer
import soundfile as sf

model = Synthesizer(root="hf_release", tier="small", backend="onnx")
model.set_voice("neirori/studio/public/presets/lan.wav")
sf.write("result.wav", model.speak("晨雾散了。Let's take the ferry."), 24000, subtype="PCM_16")
```

Use `backend="torch"` for `base`, `small` or `tiny`, and `backend="onnx"` for `small` or `tiny`.

## Documentation

- [DATA_PIPELINE.md](DATA_PIPELINE.md) — 4,367 h corpus sources, cleaning, CIF/CTC alignment &amp; speaker clustering
- [TRAIN_CUDA.md](TRAIN_CUDA.md) — Training, distillation, Reflow &amp; ONNX export on NVIDIA GPUs (Pixi `train-cuda`)
- [TRAIN_ASCEND.md](TRAIN_ASCEND.md) — Training on Huawei Ascend NPU / CANN (official Docker container, not Pixi)
- [ARCHITECTURE.md](ARCHITECTURE.md) — Acoustic network, prefix KV caching &amp; mixed-precision ONNX contract
- [BENCHMARKS.md](BENCHMARKS.md) — Complete Seed-TTS-Eval, CV3-Eval &amp; paired bootstrap measurements
- [REPRODUCE.md](REPRODUCE.md) — Frozen evaluation setup &amp; reproduction index

---

## Model Card &amp; Responsible Use

{card_body}
"""
    (OUT / "README.md").write_text(readme, encoding="utf8", newline="\n")
    (OUT / ".gitattributes").write_text(
        "".join(
            f"*.{suffix} filter=lfs diff=lfs merge=lfs -text\n"
            for suffix in ("safetensors", "onnx", "bin")
        ),
        encoding="utf8",
        newline="\n",
    )


def verify_space():
    space = SPACE_DIR / "space"
    archive = SPACE_DIR / "Neirori-Static-Space.zip"
    if not space.is_dir():
        return
    verify(space)
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert set(z.namelist()) == {
                p.relative_to(space).as_posix()
                for p in space.rglob("*")
                if p.is_file()
            }
            for k in z.namelist():
                if hashlib.sha256(z.read(k)).hexdigest() != sha(space / k):
                    raise ValueError(k)
        print("Neirori-Static-Space.zip", len(z.namelist()), "entries verified")


def main():
    verify_weights()
    sync_frontend()
    copy_docs(OUT)
    write_readme()
    manifest(OUT)
    verify_space()


if __name__ == "__main__":
    main()
