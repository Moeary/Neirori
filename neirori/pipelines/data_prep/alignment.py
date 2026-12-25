"""CTC Viterbi paths and English phone durations. Emissions are log probabilities."""

import numpy as np

from neirori.frontend import words
from neirori.frontend.vocabulary import VOC


def align_ctc(scores, labels, blank=0):
    t, v = scores.shape
    if not labels or len(labels) > t or not np.isfinite(scores).all():
        raise ValueError("invalid emissions")
    seq = np.full(2 * len(labels) + 1, blank, dtype=int)
    seq[1::2] = labels
    if np.any(seq < 0) or np.any(seq >= v) or blank in labels:
        raise ValueError("invalid labels")
    prev = np.full(len(seq), -np.inf)
    prev[0] = 0
    skip = seq != blank
    skip[:2] = False
    skip[2:] &= seq[2:] != seq[:-2]
    back = np.zeros((t, len(seq)), np.uint8)
    for j, frame in enumerate(scores):
        choices = np.stack(
            [prev, np.r_[-np.inf, prev[:-1]], np.where(skip, np.roll(prev, 2), -np.inf)]
        )
        back[j] = choices.argmax(0)
        prev = choices.max(0) + frame[seq]
    k = len(seq) - 1 - int(prev[-2] > prev[-1])
    if not np.isfinite(prev[k]):
        raise ValueError("no path")
    path = np.empty(t, int)
    for j in reversed(range(t)):
        path[j] = k
        k -= back[j, k]
    centers = []
    conf = []
    for i, l in enumerate(labels):
        ix = np.flatnonzero(path == 2 * i + 1)
        centers.append(ix.mean() + 0.5)
        conf.append(scores[ix, l].max())
    return np.asarray(centers) / t, float(np.exp(np.mean(conf)))


def allocate(width, phones):
    weights = np.array([1.65 if VOC[p][-1].isdigit() else 1 for p in phones])
    if width < len(phones):
        raise ValueError("short phone window")
    ideals = (width - len(phones)) * weights / weights.sum()
    durations = 1 + np.floor(ideals).astype(int)
    durations[np.argsort(durations - ideals)[: width - durations.sum()]] += 1
    return durations.tolist()


def english(text, scores, vocabulary, n, threshold=0.55):
    seq = words(text, "en")
    chars = "|".join(w.upper() for w, _, _ in seq)
    try:
        labels = [vocabulary[c] for c in chars]
    except KeyError as e:
        raise ValueError("unsupported transcript") from e
    centers, confidence = align_ctc(scores, labels)
    if confidence < threshold:
        raise ValueError("CTC confidence")
    centers *= n
    ids = [1]
    dur = []
    i = 0
    last = 0
    for j, (word, p, break_id) in enumerate(seq):
        end = i + len(word) - 1
        lo = max(0, round(centers[i] - 6))
        hi = min(n, round(centers[end] + 7))
        if j:
            ids.append(break_id)
            lo = max(last, lo)
        if end + 2 < len(chars):
            hi = min(hi, round((centers[end] + centers[end + 2]) / 2))
        dur.append(lo - last)
        dur.extend(allocate(hi - lo, p))
        ids.extend(p)
        i = end + 2
        last = hi
    return ids + [3], dur + [n - last]


def windows(items, limit=15.0):
    """Split timestamped words before annotation, preferring a silence over a hard cut."""
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and items[j]["end"] - items[i]["start"] <= limit:
            j += 1
        if j == i:
            raise ValueError("word longer than limit")
        if j < len(items) and j > i + 1:
            j = max(
                range(i + 1, j + 1),
                key=lambda k: (
                    min(0.4, items[k]["start"] - items[k - 1]["end"])
                    + 0.04 * (items[k - 1]["end"] - items[i]["start"])
                ),
            )
        yield items[i]["start"], items[j - 1]["end"], items[i:j]
        i = j
