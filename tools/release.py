"""Create offline model cards, attribution files and verified SHA-256 manifests."""

import hashlib
import shutil
import zipfile
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_release"
SPECS = {
    "Neirori-V1-Base": (
        "base",
        49391093,
        "Base is the 16-step acoustic model for PyTorch. Use temperature 0.64. Pair this release with Neirori-Vocos-Tiny-V1.",
    ),
    "Neirori-V1-Small": (
        "small",
        15235061,
        "Small is the default browser model. Use four steps and temperature 0.50. Its 33.22 MB core includes the dictionary and the separate Neirori-Vocos-Tiny-V1.",
    ),
    "Neirori-V1-Tiny": (
        "tiny",
        6955061,
        "Tiny is the compact browser model. Use four steps and temperature 0.40, or two steps for speed. The 21.44 MB core includes the dictionary and the separate Neirori-Vocos-Tiny-V1.",
    ),
    "Neirori-Vocos-Tiny-V1": (
        "voc",
        2478050,
        "This shared adversarially tuned vocoder converts 100-band 24 kHz log Mel to magnitude, cosine and sine. Apply a centered 1024-point inverse STFT with hop 256 and a periodic Hann window. It requires acoustic features.",
    ),
    "browser": (
        "browser",
        0,
        "Both V1 browser acoustic models with one shared GAN vocoder, pronunciation dictionary and Mel filter bank. Use the models directory as the base URL for Studio.",
    ),
}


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


def docs(p):
    for name in ("NOTICE", "LICENSE", "LICENSE-WEIGHTS"):
        shutil.copyfile(ROOT / name, p / name)
    for name in ("BENCHMARKS", "ARCHITECTURE", "REPRODUCE", "MODEL_CARD"):
        shutil.copyfile(ROOT / "docs" / (name + ".md"), p / (name + ".md"))
    shutil.copytree(ROOT / "web/public/licenses", p / "licenses", dirs_exist_ok=True)


def card(name, tier, count, description):
    p = OUT / name
    if count:
        with safe_open(str(p / "model.safetensors"), framework="pt") as f:
            if f.metadata()["tier"] != tier:
                raise ValueError(name)
            params = sum(f.get_tensor(k).numel() for k in f.keys())
            if params != count or any("distill" in k for k in f.keys()):
                raise ValueError((name, params))
        description += (
            f"\n\nThe FP32 safetensors file contains {count:,} inference parameters."
        )
    if tier in ("small", "tiny", "base"):
        shutil.copyfile(OUT / "browser/lexicon_bi.json", p / "lexicon_bi.json")
    if tier in ("small", "tiny"):
        description += "\n\nKeep the three ONNX graphs and weights.bin together. Prefix and duration computations share weights with the DiT graph. Temperature and step count are configurable."
        for file in (p / "onnx").iterdir():
            if sha(file) != sha(OUT / "browser/models" / tier / file.name):
                raise ValueError(file.name)
    if tier == "voc" and sha(p / "vocos_tiny.onnx") != sha(
        OUT / "browser/models/vocos_tiny.onnx"
    ):
        raise ValueError(name)
    if tier != "voc":
        backend = "torch" if tier == "base" else "onnx"
        description += """

## Running locally

Install the Neirori source package with Pixi. Put the model and decoder folders under `hf_release/`. For ONNX, unpack the combined browser release there as `browser/` or run `pixi run python tools/assets.py` with both students and the vocoder available.

```python
from neirori import Synthesizer
import soundfile as sf

model = Synthesizer(tier="%s", backend="%s")
model.set_voice("authorized.wav")
sf.write("result.wav", model.speak("Hello, 早上好。"), 24000)
```""" % ("small" if tier == "browser" else tier, backend)
    docs(p)
    title = name if tier != "browser" else "Neirori V1 browser assets"
    meta = """---
license: cc-by-nc-4.0
language: [zh, en]
pipeline_tag: text-to-speech
tags: [audio, text-to-speech, bilingual, voice-cloning]
---

# %s

%s

[Usage and limitations](MODEL_CARD.md) · [Results](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md) · [Checksums](SHA256SUMS.txt)

%s
""" % (
        title,
        description,
        (p / "MODEL_CARD.md").read_text(encoding="utf8").split("\n", 1)[1].strip(),
    )
    (p / "README.md").write_text(meta, encoding="utf8", newline="\n")
    (p / ".gitattributes").write_text(
        "".join(
            f"*.{suffix} filter=lfs diff=lfs merge=lfs -text\n"
            for suffix in ["safetensors", "onnx", "bin"]
        ),
        encoding="utf8",
        newline="\n",
    )
    manifest(p)


def main():
    verify(OUT / "space")
    with zipfile.ZipFile(OUT / "Neirori-Static-Space.zip") as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {
            p.relative_to(OUT / "space").as_posix()
            for p in (OUT / "space").rglob("*")
            if p.is_file()
        }
        for k in z.namelist():
            if hashlib.sha256(z.read(k)).hexdigest() != sha(OUT / "space" / k):
                raise ValueError(k)
    for name, spec in SPECS.items():
        card(name, *spec)
    docs(OUT)
    (OUT / "README.md").write_text(
        "# Neirori V1 distribution\n\nUpload each model folder separately. The static Space is in space/ and in the matching ZIP. Keep the weight license, code license, notices and verification files. No repository has been published automatically.\n",
        encoding="utf8",
    )
    manifest(OUT)


if __name__ == "__main__":
    main()
