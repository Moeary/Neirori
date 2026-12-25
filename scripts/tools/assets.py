"""Validate offline model artifacts before Vite cleans web/, then stage only runtime files."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "hf_release"
BROWSER = RELEASE / "browser"
WEB = ROOT / "web"
GRAPHS = {"voice_encoder.onnx", "dit_step.onnx", "text_duration.onnx", "weights.bin"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_once(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copyfile(source, destination)
    elif digest(destination) != digest(source):
        raise FileExistsError(f"Conflicting release artifact: {destination.name}")


def assemble():
    """Also support the separate student and decoder snapshots."""
    for tier in ("Small", "Tiny"):
        model = RELEASE / f"Neirori-V1-{tier}" / "onnx"
        for name in GRAPHS | {"model.json"}:
            copy_once(model / name, BROWSER / "models" / tier.lower() / name)
    copy_once(
        RELEASE / "Neirori-Vocos-Tiny-V1/vocos_tiny.onnx",
        BROWSER / "models/vocos_tiny.onnx",
    )
    copy_once(ROOT / "neirori/audio/mel.f32", BROWSER / "mel.f32")
    lex = gzip.decompress((ROOT / "neirori/frontend/lexicon.json.gz").read_bytes())
    dest = BROWSER / "lexicon_bi.json"
    if not dest.exists():
        dest.write_bytes(lex)
    elif dest.read_bytes() != lex:
        raise ValueError("Incompatible bilingual dictionary")


def runtime_files():
    files = ["models/vocos_tiny.onnx", "lexicon_bi.json", "mel.f32"]
    for tier in ("small", "tiny"):
        base = BROWSER / "models" / tier
        spec = json.loads((base / "model.json").read_bytes())
        if spec["tier"] != tier or set(spec["files"]) != GRAPHS:
            raise ValueError(f"Unexpected model layout for {tier}")
        for name, info in spec["files"].items():
            if digest(base / name) != info["sha256"]:
                raise ValueError(f"Corrupt {tier} asset: {name}")
        files.extend(
            f"models/{tier}/{name}" for name in sorted(GRAPHS | {"model.json"})
        )
    manifest = BROWSER / "SHA256SUMS.txt"
    hashes = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf8").splitlines():
            expected, rel = line.split("  ", 1)
            hashes[rel] = expected
    for rel in files:
        path = BROWSER / rel
        if not path.is_file() or not path.resolve().is_relative_to(BROWSER.resolve()):
            raise FileNotFoundError(rel)
        if manifest.exists() and hashes.get(rel) != digest(path):
            raise ValueError(f"Browser release checksum mismatch: {rel}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate before building")
    mode.add_argument("--install", action="store_true", help="Populate compiled web/")
    args = parser.parse_args()
    if WEB.resolve() != WEB or any(
        (WEB / name).exists()
        for name in ("package.json", "src", "node_modules", ".git")
    ):
        parser.error("Refusing to clean a linked directory or a source checkout")
    if not (BROWSER / "SHA256SUMS.txt").exists() and not all(
        (BROWSER / path).is_file()
        for path in (
            "models/small/model.json",
            "models/tiny/model.json",
            "models/vocos_tiny.onnx",
            "mel.f32",
            "lexicon_bi.json",
        )
    ):
        assemble()
    files = runtime_files()
    if args.install:
        if not (WEB / "index.html").is_file():
            parser.error("Build the Studio first")
        for name in files:
            copy_once(BROWSER / name, WEB / name)
    print(f"{len(files)} browser assets {'installed' if args.install else 'verified'}")


if __name__ == "__main__":
    main()
