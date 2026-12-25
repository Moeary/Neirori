"""24 kHz reference frontend. The window and filter bank are shared with JS."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

BANK = np.fromfile(Path(__file__).with_name("mel.f32"), "<f4")


def read_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    g = gcd(sr, 24000)
    if sr != 24000:
        x = resample_poly(x, 24000 // g, sr // g)
    if len(x) < 28800 or not np.isfinite(x).all() or np.max(np.abs(x)) < 0.003:
        raise ValueError("Expected at least 1.2 s of audible speech")
    return x


def log_mel(x):
    spec = torch.stft(
        torch.as_tensor(x, dtype=torch.float64),
        1024,
        256,
        window=torch.from_numpy(BANK[-1024:]).double(),
        return_complex=True,
    )
    return (
        (spec.abs().T @ torch.from_numpy(BANK[:-1024]).reshape(513, 100).double())
        .clamp_min(1e-7)
        .log()
        .float()
        .numpy()
    )


def pitch(x, n):
    j = np.arange(-48, 49)
    filt = np.sinc(j * 0.315) * 0.315 * np.blackman(97)
    sig = np.convolve(np.pad(x, 48, mode="reflect"), filt / filt.sum(), "valid")[::3]
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(sig, 192, mode="reflect"), 384
    )[np.arange(n) * 256 // 3]
    f0 = np.zeros(n, np.float32)
    for i, r in enumerate(frames):
        if (r * r).mean() < 0.004**2:
            continue
        y = r - r.mean()
        ac = np.correlate(y, y, "full")[383:]
        ix = (
            np.flatnonzero(
                (ac[16:146] > 0.35 * ac[0])
                & (ac[16:146] > ac[15:145])
                & (ac[16:146] >= ac[17:147])
            )
            + 16
        )
        if len(ix):
            f0[i] = 8000 / ix[ac[ix].argmax()]
    return f0


def pitch_stats(f):
    a = np.log(f[f > 0].astype(float))
    return np.array([a.mean() - 5.2, a.std()] if len(a) else [0, 0.2], np.float32)


def reference(x):
    length = len(x) // 256 + 1
    mid = max(0, (length - 512) // 2)
    start = max(0, mid - 2)
    pcm = x[start * 256 : (mid + 514) * 256]
    mel = log_mel(pcm)
    sl = slice(mid - start, mid - start + min(512, length))
    ref = np.zeros((512, 100), "f")
    ref[: min(length, 512)] = mel[sl]
    return ref, np.arange(512)[:, None] < length, pitch_stats(pitch(pcm, len(mel))[sl])
