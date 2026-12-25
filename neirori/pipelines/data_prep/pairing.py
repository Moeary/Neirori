"""Split noisy speaker IDs by cosine similarity before searching for a reference."""

import numpy as np


def clusters(vectors, threshold):
    centers = []
    groups = []
    for i, v in enumerate(vectors):
        scores = np.asarray(centers) @ v if centers else None
        if not centers or scores.max() < threshold:
            centers.append(v.copy())
            groups.append([i])
            continue
        j = int(scores.argmax())
        center = centers[j] * len(groups[j]) + v
        centers[j] = center / max(1e-6, np.linalg.norm(center))
        groups[j].append(i)
    return groups


def references(rows, vectors, canonical):
    """Bound similarity memory. Never combine nominal speaker IDs or splits."""
    if len(rows) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("invalid speaker vectors")
    if len({r["speaker"] for r in rows}) != 1 or any(
        r["split"] != "train" for r in rows
    ):
        raise ValueError("inconsistent speaker or split")
    threshold = 0.78 if all(r["corpus"] == "aishell3" for r in rows) else 0.86
    for cid, group in enumerate(clusters(vectors, threshold)):
        if len(group) < 2:
            continue
        for start in range(0, len(group), 128):
            cand = group[start : start + 128]
            sims = vectors[cand] @ vectors[group].T
            for i, scores in zip(cand, sims, strict=True):
                target = rows[i]
                for j in np.argsort(-scores, kind="stable")[:64]:
                    if scores[j] < 0.80:
                        break
                    ref = rows[group[j]]
                    if (
                        target["hash"] == ref["hash"]
                        or target["ids"] == ref["ids"]
                        or canonical(target["text"]) == canonical(ref["text"])
                    ):
                        continue
                    yield dict(
                        target, ref=ref["key"], cluster=cid, similarity=float(scores[j])
                    )
                    break
