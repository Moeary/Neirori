import hashlib
import json
from pathlib import Path

from scripts.tools.audit import audit


def test_redaction():
    assert audit()[1] == []


def test_assets():
    public = Path("neirori/studio/public")
    voices = json.loads((public / "presets/voices.json").read_bytes())
    assert [x["language"] for x in voices].count("zh") == 6 and len(voices) == 8
    for x in voices:
        assert (
            hashlib.sha256((public / "presets" / x["src"]).read_bytes()).hexdigest()
            == x["sha256"]
        )
    for tier in ("small", "tiny"):
        d = Path("hf_release/browser/models") / tier
        if not d.exists():
            continue
        for k, v in json.loads((d / "model.json").read_bytes())["files"].items():
            assert hashlib.sha256((d / k).read_bytes()).hexdigest() == v["sha256"]
