"""Validate offline model artifacts before Vite cleans web/, then stage only runtime files."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "hf_release"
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


def runtime_mapping():
    """Map release source files (or fallback repo assets) to compiled web/ destinations."""
    mapping = [
        (RELEASE / "vocos-tiny/neirori-v1-vocos-tiny.onnx", "models/vocos_tiny.onnx"),
    ]
    for tier in ("small", "tiny"):
        base = RELEASE / tier / "onnx"
        spec = json.loads((base / "model.json").read_bytes())
        if spec["tier"] != tier or set(spec["files"]) != GRAPHS:
            raise ValueError(f"Unexpected model layout for {tier}")
        for name, info in spec["files"].items():
            if digest(base / name) != info["sha256"]:
                raise ValueError(f"Corrupt {tier} asset: {name}")
        for name in sorted(GRAPHS | {"model.json"}):
            mapping.append((base / name, f"models/{tier}/{name}"))

    mel = RELEASE / "frontend/neirori-v1-mel.f32"
    if not mel.is_file():
        mel = ROOT / "neirori/audio/mel.f32"
    mapping.append((mel, "mel.f32"))

    lex = RELEASE / "frontend/neirori-v1-lexicon-bi.json"
    if lex.is_file():
        mapping.append((lex, "lexicon_bi.json"))
    else:
        mapping.append((None, "lexicon_bi.json"))

    manifest = RELEASE / "SHA256SUMS.txt"
    hashes = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf8").splitlines():
            expected, rel = line.split("  ", 1)
            hashes[rel] = expected

    for src, dst in mapping:
        if src is None:
            continue
        if not src.is_file():
            raise FileNotFoundError(src)
        if src.resolve().is_relative_to(RELEASE.resolve()):
            rel = src.resolve().relative_to(RELEASE.resolve()).as_posix()
            if hashes and rel in hashes and hashes[rel] != digest(src):
                raise ValueError(f"Release checksum mismatch: {rel}")
    return mapping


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
    mapping = runtime_mapping()
    if args.install:
        if not (WEB / "index.html").is_file():
            parser.error("Build the Studio first")
        for src, dst in mapping:
            target = WEB / dst
            if src is None:
                raw = gzip.decompress(
                    (ROOT / "neirori/frontend/lexicon.json.gz").read_bytes()
                )
                target.write_bytes(raw)
            else:
                copy_once(src, target)
    print(f"{len(mapping)} browser assets {'installed' if args.install else 'verified'}")


if __name__ == "__main__":
    main()
