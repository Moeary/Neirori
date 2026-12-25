import re
import unicodedata

from .english import eng, ennum
from .mandarin import DIG, integer, mandarin
from .vocabulary import LP, SP, W, lex

ZH = r"[\u3400-\u4dbf\u4e00-\u9fff]"
PAT = re.compile(
    ZH
    + r"+|(?:[A-Za-z]\.){2,}|[A-Za-z]+(?:'[A-Za-z]+)*|-?[0-9]+(?:\.[0-9]+)?%?|[.,!?。！？、…;:，；：—~+/=&×-]"
)


def words(text, lang="auto"):
    t = unicodedata.normalize("NFKC", text).replace("’", "'")
    t = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", t)
    t = re.sub(
        r"(?<![A-Za-z])([a-zA-Z]+)\.",
        lambda m: lex["abbrev"].get(m[1].lower(), m[0]) + " ",
        t,
    )
    zh = lang == "zh" or (
        lang == "auto" and (bool(re.search(ZH, t)) or not re.search("[A-Za-z]", t))
    )
    res = []
    gap = W

    def emit(k, p):
        nonlocal gap
        if p:
            res.append((k, p, gap))
            gap = W

    for m in PAT.finditer(t):
        x = m[0]
        if re.match(ZH, x):
            for k, p in mandarin(x):
                emit(k, p)
        elif x[0].isalpha():
            y = x.replace(".", "")
            if x.endswith("."):
                y = y.upper()
            emit(y.lower(), eng(y))
        elif x[-1].isdigit() or x.endswith("%"):
            a, _, b = x.strip("-%").partition(".")
            left = t[: m.start()].rstrip()[-1:]
            right = t[m.end() :].lstrip()[:1]
            if zh and (re.match(ZH, right) or not re.search("[A-Za-z]", left + right)):
                z = (
                    ("负" if x[0] == "-" else "")
                    + ("百分之" if x[-1] == "%" else "")
                    + integer(a, right == "年")
                    + ("点" + "".join(DIG[int(c)] for c in b) if b else "")
                )
                for k, p in mandarin(z):
                    emit(k, p)
            else:
                for k in (
                    (["minus"] if x[0] == "-" else [])
                    + ennum(a)
                    + (["point"] + [lex["digit"][int(c)] for c in b] if b else [])
                    + (["percent"] if x[-1] == "%" else [])
                ):
                    emit(k, eng(k))
        elif x in "+&=×":
            if zh:
                for k, p in mandarin(
                    {"+": "加", "&": "和", "=": "等于", "×": "乘以"}[x]
                ):
                    emit(k, p)
            else:
                k = {"+": "plus", "&": "and", "=": "equals", "×": "times"}[x]
                emit(k, eng(k))
        elif x in ".!?。！？…":
            gap = LP
        elif x not in "-/" and gap != LP:
            gap = SP
    if not res:
        raise ValueError("empty")
    return res


def encode(text, lang="auto"):
    ids = [1]
    for i, (k, p, g) in enumerate(words(text, lang)):
        if i:
            ids.append(g)
        ids.extend(p)
    return ids + [3]
