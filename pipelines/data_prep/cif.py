"""Offline supervised timing. Keep the online token map independent of audio."""

import numpy as np

from neirori.frontend import VOC, words
from neirori.frontend.vocabulary import LP, SP, W

INIT = VOC[4:27]


def groups(ids):
    units = []
    buf = []
    for t in ids:
        if t < 4:
            continue
        buf.append(t)
        if t >= 4 + len(INIT):
            if len(buf) > 2:
                raise ValueError("phone_layout")
            units.append(buf)
            buf = []
    if buf or not units:
        raise ValueError("phone_layout")
    return units


def flatten(chunks):
    ids = [1]
    for x in chunks:
        ids.extend(x)
        ids.append(2)
    ids[-1] = 3
    return ids


def split(s, e, ph, en, voice):
    # Consonants are limited by articulation class, not by a long rime.
    n = e - s
    phone = VOC[ph]
    fric = phone in ("zh", "ch", "sh", "s", "x", "f", "c", "z", "q", "h", "p", "t", "k")
    short = phone in ("y", "w", "l", "r", "m", "n")
    upper = min(9 if fric else (6 if short else 8), n - 2, max(1, n // 2))
    lo = min(3, upper)
    center = min(7.5 if fric else (4.0 if short else 5.0), n * (0.39 if fric else 0.3))
    return max(
        range(s + lo, s + upper + 1),
        key=lambda j: (
            min(1.75, float(en[min(e - 1, j + 1)] - en[max(s, j - 2)]))
            + 0.85 * (int(voice[j]) - int(voice[j - 1]))
            - 0.115 * (j - s - center) ** 2
        ),
    )


def refine(edges, alpha):
    if alpha is None:
        return edges
    if not len(alpha) or not np.isfinite(alpha).all() or alpha.min() < 0:
        raise ValueError("alpha_invalid")
    # A fire is an inclusive bin index. Interpolate the crossing inside that
    # bin, keeping the vendor 30 ms latency offset. Never move >10 ms.
    cum = np.cumsum(alpha, dtype=np.float64)
    if abs(cum[-1] - len(edges)) > 0.02:
        raise ValueError("alpha_mass")
    ix = np.rint((edges + 30.0) / 20.0).astype(int)
    if ix.min() < 0 or ix.max() >= len(alpha):
        raise ValueError("alpha_range")
    target = np.arange(1, len(edges) + 1) * 0.9999
    w = alpha[ix]
    frac = 1.0 - (cum[ix] - target) / np.maximum(w, 1e-6)
    adj = np.where((w > 1e-4) & (frac >= 0.0) & (frac <= 1.0), 20.0 * (frac - 0.5), 0.0)
    return edges + adj


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)


def supervise(row, z, alpha, y):
    n = row["n"]
    chunks = groups(row["ids"])
    k = len(chunks)
    if len(row["text"].replace(",", "")) != k or len(z["edges"]) != k + 1:
        raise ValueError("count")
    ids = flatten(chunks)
    if len(ids) > 192:
        raise ValueError("length")
    edges = np.asarray(z["edges"], dtype=float)
    if not np.isfinite(edges).all() or np.min(np.diff(edges)) <= 0:
        raise ValueError("monotone")
    edge = np.rint(refine(edges, alpha) * (24 / 256)).astype(int)
    if edge[0] < -3 or edge[-1] > n + 3:
        raise ValueError("extent")
    edge = edge.clip(0, n)
    if np.min(np.diff(edge)) < 3:
        raise ValueError("window")
    en = y[:, 101]
    voice = y[:, 100] > 0
    if len(y) != n or not np.isfinite(en).all():
        raise ValueError("energy")
    p10, p90 = np.percentile(en, [10, 90])
    if p90 - p10 < 1.12:
        raise ValueError("low_contrast")
    strong = (en > max(-5.1, p90 - 2.45)) | (voice & (en > max(-5.35, p90 - 3.05)))
    # Suppress isolated noise spikes and permit a two-frame acoustic margin.
    core = np.flatnonzero(
        np.convolve(strong.astype(np.int16), np.ones(5, dtype=np.int16), "same") >= 3
    )
    if len(core) < 12:
        raise ValueError("inactive")
    first = max(0, int(core[0]) - 2)
    last = min(n, int(core[-1]) + 3)
    if first > edge[1] - 3 or last < edge[-2] + 3:
        raise ValueError("edge_conflict")
    if edge[0] - first > 25 or last - edge[-1] > 52:
        raise ValueError("unexplained_activity")
    a = edge[:-1].copy()
    b = edge[1:].copy()
    a[0] = first
    b[-1] = last
    quiet = (en < max(-9.0, p90 - 3.15)) & ~voice
    # An internal break needs contiguous silence, a nearby boundary and
    # nonempty windows on both sides. Never infer a pause from length alone.
    for l, r in spans(quiet):
        l = max(int(l), first)
        r = min(int(r), last)
        if r - l < 9:
            continue
        j = int(np.argmin(abs(edge - (l + r) * 0.5)))
        if j == 0 or j == k or edge[j] < l - 6 or edge[j] > r + 6:
            if r - l >= 14:
                raise ValueError("ambiguous_silence")
            continue
        if l - a[j - 1] < 3 or b[j] - r < 3:
            raise ValueError("pause_conflict")
        if b[j - 1] != edge[j] or a[j] != edge[j]:
            raise ValueError("duplicate_pause")
        b[j - 1] = l
        a[j] = r
    width = b - a
    if width.min() < 3 or width.max() > 78:
        raise ValueError("window")
    if n > 1536 or (last - first) / n < 0.5:
        raise ValueError("coverage")
    dur = [int(a[0])]
    bounds = []
    for j, (l, h, unit) in enumerate(zip(a.tolist(), b.tolist(), chunks)):
        mid = None
        if len(unit) == 2:
            mid = split(l, h, unit[0], en, voice)
            dur.extend((mid - l, h - mid))
        else:
            dur.append(h - l)
        dur.append(int((a[j + 1] if j + 1 < k else n) - h))
        bounds.append([l, mid, h])
    assert len(ids) == len(dur) and min(dur) >= 0 and sum(dur) == n
    return dict(ids=ids, dur=dur, bounds=bounds)


def convert(r):
    ids, dur = r["ids"], r["dur"]
    syll = []
    buf = []
    for i, (p, n) in enumerate(zip(ids, dur)):
        if p in (2, 3):
            syll.append((buf, n))
            buf = []
        elif p > 3:
            buf.append((p, n))
    seq = words(r["text"], "zh")
    if len(syll) != sum(len(w) for w, _, _ in seq):
        raise ValueError("counts")
    ii = [1]
    dd = [dur[0]]
    j = 0
    for m, (word, phones, gap) in enumerate(seq):
        if m:
            n = syll[j - 1][1]
            # Preserve written punctuation. Weak boundaries may be zero-length.
            ii.append(gap)
            dd.append(n)
        chars = syll[j : j + len(word)]
        flat = [(p, n) for b, g in chars for p, n in b]
        if len(flat) != len(phones):
            raise ValueError("phones")
        ii.extend(phones)
        for t, (b, g) in enumerate(chars):
            dd.extend(n for p, n in b)
            if t + 1 < len(chars):
                dd[-1] += g
        j += len(word)
    ii.append(3)
    dd.append(syll[-1][1])
    assert (
        sum(dd) == r["n"]
        and len(ii) == len(dd) <= 192
        and all(n >= 1 or p in (1, 3, W, SP, LP) for p, n in zip(ii, dd))
    )
    r.update(ids=ii, dur=dd)
    return r
