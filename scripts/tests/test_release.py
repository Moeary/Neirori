import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from neirori import Synthesizer
from neirori.frontend import encode
from neirori.frontend.vocabulary import CMU, lex


def test_frontend():
    spec = json.loads(Path(__file__).with_name("contract.json").read_text(encoding="utf8"))
    cases = spec["probes"] + list(lex["words"]) + list(CMU)
    assert len(cases) == spec["n"] == 201089
    h = hashlib.sha256()
    for case in cases:
        ids = encode(case)
        h.update(struct.pack("<" + "H" * (len(ids) + 1), *ids, 65535))
    assert h.hexdigest() == spec["sha"]


@pytest.mark.parametrize("tier", ["small", "tiny", "base"])
def test_inference(tier):
    if not Path("hf_release").exists():
        pytest.skip("Download the release weights for integration tests")
    d = Path("artifacts/speech")
    d.mkdir(exist_ok=True, parents=True)
    durations = []
    for backend in ["torch"] if tier == "base" else ["torch", "onnx"]:
        model = Synthesizer(tier=tier, backend=backend).set_voice(
            "neirori/studio/public/presets/lan.wav"
        )
        wav = model.speak("今天天气很好，我们一起去公园散步吧。")
        assert (
            np.isfinite(wav).all() and np.std(wav) > 0.005 and 1 < len(wav) / 24000 < 12
        )
        durations.append(model.durations[0])
        sf.write(d / (tier + "-" + backend + ".wav"), wav, 24000)
    assert np.array_equal(durations[0], durations[-1])
