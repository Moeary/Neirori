import json

import numpy as np

from neirori.training.backends import schedule
from neirori.pipelines.benchmarks.bootstrap import compare
from neirori.pipelines.benchmarks.evaluate import summary
from neirori.pipelines.data_prep.alignment import align_ctc, windows


def test_repeated_ctc():
    x = np.full((6, 3), -10.0)
    x[np.arange(6), [0, 1, 0, 1, 2, 0]] = 0.0
    t, c = align_ctc(x, [1, 1, 2])
    assert c == 1 and (np.diff(t) > 0).all()
    items = [dict(start=2 * i, end=2 * i + 1) for i in range(12)]
    pieces = list(windows(items))
    assert sum(len(x[2]) for x in pieces) == 12 and all(
        e - s <= 15 for s, e, _ in pieces
    )


def test_bootstrap(tmp_path):
    file = tmp_path / "rows.jsonl"
    rows = [
        dict(
            id=i,
            prompt=i // 2,
            fallback=False,
            scores=dict(para=i / 100, sim=0.5, utmos=3),
        )
        for i in range(8)
    ]
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert summary(rows)["count"] == 8
    assert compare(file, file)["para"]["ci95"] == [0.0, 0.0]
    assert schedule(900, 40000, 0.00019, 0.000018, 900, 10000) == 0.00019


def test_cross_sentence_pairing():
    import pytest

    from neirori.pipelines.data_prep.pairing import references

    rows = [
        dict(
            key=str(i),
            hash=i,
            ids=[i],
            text=str(i),
            corpus="emilia-zh",
            speaker="one",
            split="train",
        )
        for i in range(4)
    ]
    vectors = np.array([[1.0, 0], [1, 0], [0.99, 0.1], [0, 1]])
    rows[1]["text"] = "0"
    pairs = list(references(rows, vectors, str))
    assert [(x["key"], x["ref"]) for x in pairs] == [("0", "2"), ("1", "2"), ("2", "0")]
    rows[3]["split"] = "test"
    with pytest.raises(ValueError):
        list(references(rows, vectors, str))
