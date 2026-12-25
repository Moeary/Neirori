import hashlib
import io

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import soxr
import torch
from scipy import fft

from neirori.audio.features import log_mel
from neirori.frontend import encode

METER = pyln.Meter(24000)


def pitch(x, n):
    # Coarse 8 kHz autocorrelation every 256 original samples.
    a = soxr.resample(x, 24000, 8000)
    a = np.pad(a, (192, 194), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(a, 384)[np.arange(n) * 256 // 3]
    energy = np.sqrt((frames * frames).mean(1) + 1e-10)
    centered = frames - frames.mean(1, keepdims=True)
    spec = fft.rfft(centered, n=768, axis=1)
    ac = fft.irfft(spec.real**2 + spec.imag**2, axis=1)[:, :150]
    ac /= np.maximum(ac[:, :1], 1e-8)
    peaks = (ac[:, 1:-1] > ac[:, :-2]) & (ac[:, 1:-1] >= ac[:, 2:])
    scores = np.where(peaks[:, 15:145], ac[:, 16:146], 0)
    lag = scores.argmax(1) + 16
    hz = np.where((scores.max(1) > 0.35) & (energy > 0.004), 8000 / lag, 0)
    return np.stack([hz, np.log(energy)], axis=1)


@torch.no_grad()
def process(item):
    r, raw = item
    try:
        ids = encode(r["text"])
    except ValueError as ex:
        return str(ex), None
    if len(ids) > 192 or len(ids) < 4:
        return "tokens", None
    if r.get("mos") is not None and float(r["mos"]) < 2.4:
        return "noise_mos", None
    try:
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        return "decode", None
    x = x.mean(1)
    if len(x) < sr * 1.2 or len(x) > sr * 45:
        return "raw_duration", None
    if not np.isfinite(x).all() or (np.abs(x) > 0.999).mean() > 0.001:
        return "clip", None
    if sr != 24000:
        x = soxr.resample(x, sr, 24000)
    x -= x.mean()
    rms = np.sqrt((x[: len(x) // 480 * 480].reshape(-1, 480) ** 2).mean(1) + 1e-12)
    hi = np.percentile(rms, 95)
    active = np.flatnonzero(rms > max(0.0015, hi * 0.05))
    if not len(active):
        return "silent", None
    l = max(0, active[0] - 3)
    h = min(len(rms), active[-1] + 5)
    x = x[l * 480 : h * 480].copy()
    if not 28800 <= len(x) <= 360000:
        return "duration", None
    if len(active) / (h - l) < 0.57 or np.diff(active).max(initial=0) > 60:
        return "silence", None
    if np.percentile(rms[l:h], 10) > hi * 0.25:
        return "noise_floor", None
    loud = METER.integrated_loudness(x)
    if not np.isfinite(loud):
        return "loudness", None
    x *= 10 ** ((-23.0 - loud) / 20)
    if abs(x).max() > 0.999:
        return "peak", None
    mel = log_mel(x)
    n = len(mel)
    pros = pitch(x, n)
    if n < len(ids) + sum(a == b for a, b in zip(ids, ids[1:])):
        return "ctc", None
    if (pros[:, 0] > 0).mean() < 0.08:
        return "unvoiced", None
    a = np.concatenate([mel, pros], axis=1).astype("<f2")
    if not np.isfinite(a).all():
        return "nonfinite", None
    wav = np.rint(np.clip(soxr.resample(x, 24000, 16000), -1, 0.99996) * 32768).astype(
        "<i2"
    )
    r.update(
        sr=sr,
        seconds=len(x) / 24000,
        tokens=ids,
        frames=n,
        pcm=len(wav),
        hash=hashlib.sha256(wav).hexdigest(),
        gain_db=round(-23.0 - loud, 4),
    )
    return r, (a, x)
