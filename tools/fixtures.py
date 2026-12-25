"""Generate fresh, redistributable DSP tests from attributed presets and noise."""

from pathlib import Path

import numpy as np
import torch

from neirori.audio.features import log_mel, read_audio
from neirori.infer.runtime import session
from neirori.models.vocos_tiny import inverse

root = Path("web/public")
voc = session(root / "models/vocos_tiny.onnx")
for i, x in enumerate(
    [read_audio(root / "presets" / f"{k}.wav") for k in ["chuan", "mira"]]
    + [np.random.default_rng(111).standard_normal(19717).astype("f") * 0.15]
):
    folder = Path("artifacts/dsp") / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    x = x.astype("f")
    mel = log_mel(x)
    mag, cs, sn = voc.run(None, dict(mel=mel.T[None].copy()))
    y = inverse(torch.complex(torch.from_numpy(mag * cs), torch.from_numpy(mag * sn)))
    for name, z in dict(
        pcm=x, mel=mel, mag=mag, cos=cs, sin=sn, torch=y.numpy()
    ).items():
        z.tofile(folder / (name + ".f32"))
