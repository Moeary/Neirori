import gzip

"""Deterministic bilingual word segmentation, tone sandhi, ARPAbet and pauses."""
import json
from pathlib import Path

lex = json.loads(
    gzip.decompress(Path(__file__).with_name("lexicon.json.gz").read_bytes())
)
VOC = lex["vocab"]
IDX = {v: i for i, v in enumerate(VOC)}
W, SP, LP = [IDX[t] for t in ("<w>", "<sp>", "<lp>")]
CMU = dict(line.split(" ") for line in lex.pop("cmu").splitlines())
