"""Check the working tree, including generated web assets, without echoing a secret."""

import gzip
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP = {".git", ".pixi", "node_modules", "hf_release", "hf_space"}
RULES = {
    "private IPv4": rb"(?<![\w.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\w.])",
    "machine alias": rb"(?<![\da-z])91" + rb"0c(?![\da-z])",
    "private path": rb"(?:[a-z]:[\\/]+(?:worksp[a]ce|us[e]rs|code[\\/]+python)[\\/]|/da[t]a1/|/ho[m]e/[^/ ]+/|/j[o]b/)",
    "secrets": rb'(?i:BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|(?:passw[o]rd|sudo_passw[o]rd|api[_-]?key|access_token)\s*[:=]\s*["\x27]?[A-Za-z\d/+._~-]{6,}|h[f]_[a-zA-Z0-9]{28,}|gh[p]_[0-9a-zA-Z]{30,})',
    "experiment label": rb"(?<!\w)r1[456]_(?:[a-z]\w*)",
}


def walk():
    for d, folders, files in os.walk(ROOT):
        folders[:] = [x for x in folders if x not in SKIP]
        for f in files:
            yield Path(d) / f


def audit():
    errors = []
    n = 0
    for p in walk():
        rel = p.relative_to(ROOT)
        if SKIP.intersection(rel.parts) or not p.is_file():
            continue
        n += 1
        if p.suffix == ".gz":
            buf = gzip.decompress(p.read_bytes())
        else:
            buf = p.read_bytes()
        # NVIDIA publishes four-part wheel versions that resemble network addresses.
        if p.name == "pixi.lock":
            buf = re.sub(
                rb"nvidia[-_]curand[-_]cu12(?:-|==)\d+\.\d+\.\d+\.\d+(?=[ -])",
                b"nvidia-curand-cu12",
                buf,
            )
            buf = re.sub(
                rb"(name: nvidia-curand-cu12\s+version: )\d+(?:\.\d+){3}\b",
                rb"\1<version>",
                buf,
            )
        if b"\0" in buf:
            buf = b"\n".join(re.findall(rb"[ -~]{7,}", buf))
        for rule, raw in RULES.items():
            match = re.search(raw, buf, re.I)
            if match:
                errors.append((rel.as_posix(), rule, match.start()))
        if any(x.lower() in ("seed-tts-eval", "cv3-eval") for x in rel.parts):
            errors.append((str(rel), "test data directory", 0))
    return n, errors


if __name__ == "__main__":
    n, errors = audit()
    print("Files checked", n, "findings", len(errors))
    for issue in errors:
        print(*issue)
    raise SystemExit(bool(errors))
