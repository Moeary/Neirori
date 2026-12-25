"""Populate an offline Studio from unpacked local Hub releases."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

from neirori.frontend import vocabulary

root = Path(__file__).resolve().parents[1]


def install():
    public = root / "web/public"
    src = root / "hf_release"

    def transfer(p, q):
        q.parent.mkdir(parents=True, exist_ok=True)
        if q.exists() and q.read_bytes() != p.read_bytes():
            raise FileExistsError(q)
        if not q.exists():
            shutil.copyfile(p, q)

    for tier in ("small", "tiny"):
        p = src / f"Neirori-V1-{tier.title()}" / "onnx"
        q = public / "models" / tier
        spec = json.loads((p / "model.json").read_bytes())
        assert spec["tier"] == tier
        for name, info in spec["files"].items():
            assert name in (
                "voice_encoder.onnx",
                "dit_step.onnx",
                "text_duration.onnx",
                "weights.bin",
            )
            if hashlib.sha256((p / name).read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(name)
            transfer(p / name, q / name)
        transfer(p / "model.json", q / "model.json")
    transfer(
        src / "Neirori-Vocos-Tiny-V1/vocos_tiny.onnx", public / "models/vocos_tiny.onnx"
    )
    lex = gzip.decompress(
        Path(vocabulary.__file__).with_name("lexicon.json.gz").read_bytes()
    )
    p = public / "lexicon_bi.json"
    if p.exists() and p.read_bytes() != lex:
        raise FileExistsError(p)
    if not p.exists():
        p.write_bytes(lex)
    for k in ["small", "tiny"]:
        for f in (public / "models" / k).iterdir():
            if f.is_file():
                transfer(f, src / "browser/models" / k / f.name)
    for k in ["models/vocos_tiny.onnx", "lexicon_bi.json", "mel.f32"]:
        transfer(public / k, src / "browser" / k)


if __name__ == "__main__":
    install()
