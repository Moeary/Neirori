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
    for name in ("BENCHMARKS", "ARCHITECTURE", "REPRODUCE", "MODEL_CARD"):
        shutil.copyfile(ROOT / "docs" / (name + ".md"), p / (name + ".md"))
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
  - onnx
  - webgpu
---

# Neirori V1

Bilingual (Mandarin + English) zero-shot voice-cloning TTS weights for PyTorch and in-browser WebGPU/WASM inference without reference transcripts.

- **Source code & training**: [Moeary/Neirori](https://github.com/Moeary/Neirori) (Apache-2.0)
- **Live Browser Studio**: [Moear/Neirori Space](https://huggingface.co/spaces/Moear/Neirori)
- **Docs**: [Model Card](MODEL_CARD.md) · [Benchmarks](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md) · [Reproduction](REPRODUCE.md) · [Checksums](SHA256SUMS.txt)

## Repository Layout

| Directory | Contents | Parameters | Notes |
|---|---|---:|---|
| `base/` | `neirori-v1-base.safetensors` | 49,391,093 | 16-step PyTorch acoustic model (`τ = 0.64`) |
| `small/` | `neirori-v1-small.safetensors` + `onnx/` | 15,235,061 | Default 4-step student (`τ = 0.50`, 33.22 MB browser core) |
| `tiny/` | `neirori-v1-tiny.safetensors` + `onnx/` | 6,955,061 | Compact 4-step / 2-step student (`τ = 0.40`, 21.44 MB browser core) |
| `vocos-tiny/` | `neirori-v1-vocos-tiny.safetensors` + `neirori-v1-vocos-tiny.onnx` | 2,478,050 | Shared GAN-tuned 24 kHz vocoder (4.99 MB ONNX) |
| `frontend/` | `neirori-v1-lexicon-bi.json` + `neirori-v1-mel.f32` | — | Shared 279-symbol bilingual lexicon and 100-band Mel filter bank |

Keep the four files inside `small/onnx/` or `tiny/onnx/` (`voice_encoder.onnx`, `text_duration.onnx`, `dit_step.onnx`, `weights.bin`) together with `model.json`.

## Quick Start

```sh
git clone https://github.com/Moeary/Neirori.git
cd Neirori
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve
```

```python
from neirori import Synthesizer
import soundfile as sf

model = Synthesizer(root="hf_release", tier="small", backend="onnx")
model.set_voice("neirori/studio/public/presets/lan.wav")
sf.write("result.wav", model.speak("晨雾散了。Let's take the ferry."), 24000)
```

Use `backend="torch"` for `base`, `small` or `tiny`, and `backend="onnx"` for `small` or `tiny`.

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
