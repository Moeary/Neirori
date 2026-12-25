"""Two passes. First clean and split, then import aligned ASR and speaker observations."""

import argparse
import collections
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from neirori.frontend import encode

from .alignment import english, windows
from .cif import convert, supervise
from .clean import process
from .pairing import references


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def rows(source):
    for row in lines(source):
        p = (source.parent / row["audio"]).resolve()
        if row["corpus"] not in (
            "aishell3",
            "libritts-r",
            "emilia-zh",
            "emilia-en",
            "emilia-yodas-zh",
        ) or any(s.casefold() in ("cv3-eval", "seed-tts-eval") for s in p.parts):
            raise ValueError("unapproved source")
        if row["split"] not in ("train", "dev", "test", "valid"):
            raise ValueError("unknown split")
        if not row.get("words"):
            yield row, p.read_bytes()
            continue
        with sf.SoundFile(p) as f:
            for i, (start, end, words) in enumerate(windows(row["words"])):
                f.seek(round(start * f.samplerate))
                x = f.read(round((end - start) * f.samplerate))
                buf = io.BytesIO()
                sf.write(buf, x, f.samplerate, format="WAV")
                text = (" " if row["lang"] == "en" else "").join(
                    w["text"] for w in words
                )
                yield dict(row, id=f"{row['id']}-{i}", text=text), buf.getvalue()


def clean(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    count = collections.Counter()
    with (dest / "clean.jsonl").open("x", encoding="utf8") as out:
        for row, raw in rows(source):
            meta, pair = process((row, raw))
            if pair is None:
                count[meta] += 1
                continue
            z, x = pair
            k = hashlib.sha256((row["corpus"] + "/" + row["id"]).encode()).hexdigest()
            with (dest / (k + ".npz")).open("xb") as f:
                np.savez(f, features=z, pcm=x)
            doc = {
                key: row[key]
                for key in (
                    "corpus",
                    "split",
                    "speaker",
                    "lang",
                    "text",
                    "hash",
                    "frames",
                )
            }
            doc.update(key=k, studio=row["corpus"] in ("aishell3", "libritts-r"))
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count["accepted"] += 1
    print(count)


def canonical(s):
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]", s.lower()))


def build(dest, labels):
    seen = {}
    groups = collections.defaultdict(list)
    accepted = set()
    counts = collections.Counter()
    for r in lines(dest / "clean.jsonl"):
        for key in [("speaker", r["speaker"]), ("audio", r["hash"])]:
            if seen.setdefault(key, r["split"]) != r["split"]:
                raise ValueError("split leakage")
        if r["split"] != "train":
            continue
        if r["hash"] in accepted:
            counts["duplicate"] += 1
            continue
        k = r["key"]
        n = r["frames"]
        with np.load(labels / (k + ".npz"), allow_pickle=False) as a:
            if not canonical(r["text"]) or canonical(a["hyp"].item()) != canonical(
                r["text"]
            ):
                counts["transcript"] += 1
                continue
            try:
                if r["lang"] == "en":
                    ids, dur = english(
                        r["text"], a["log_probs"], json.loads(a["vocabulary"].item()), n
                    )
                else:
                    text = canonical(r["text"])
                    if not all("\u3400" <= c <= "\u9fff" for c in text):
                        raise ValueError("mixed")
                    ids = [p for p in encode(r["text"], "zh") if p < 207]
                    with np.load(dest / (k + ".npz")) as z:
                        timing = supervise(
                            dict(text=text, ids=ids, n=n),
                            a,
                            a.get("alpha"),
                            z["features"].astype("f"),
                        )
                    timed = convert(dict(**timing, n=n, text=r["text"]))
                    ids, dur = timed["ids"], timed["dur"]
                if (
                    sum(dur) != n
                    or min(dur) < 0
                    or len(ids) != len(dur)
                    or n > 1536
                    or len(ids) > 192
                ):
                    raise ValueError("layout")
            except (ValueError, AssertionError):
                counts["timing"] += 1
                continue
            for name, d in [("sv", 512), ("eres", 192)]:
                emb = a[name].reshape(-1).astype("f")
                if (
                    len(emb) != d
                    or not np.isfinite(emb).all()
                    or np.linalg.norm(emb) < 1e-5
                ):
                    raise ValueError("invalid speaker observations")
                r[name] = emb / np.linalg.norm(emb)
            with (dest / (k + ".vectors.npz")).open("xb") as f:
                np.savez(f, sv=r.pop("sv"), eres=r.pop("eres"))
            accepted.add(r["hash"])
            groups[r["speaker"]].append(dict(r, ids=ids, dur=dur))
    with (dest / "pairs.jsonl").open("x", encoding="utf8") as out:
        for group in groups.values():
            if len(group) < 2:
                continue
            vectors = []
            for row in group:
                with np.load(dest / (row["key"] + ".vectors.npz")) as x:
                    vectors.append(x["sv"])
            for pair in references(group, np.stack(vectors), canonical):
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                counts["pairs"] += 1
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["clean", "pair"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "clean":
        clean(a.source, a.out)
    else:
        build(a.out, a.source)
