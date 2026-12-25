from .vocabulary import IDX, lex

DIG = "零一二三四五六七八九"


def integer(s, year=False):
    if len(s) > 12 or s[0] == "0" or year:
        return "".join(DIG[int(c)] for c in s)
    out = ""
    gap = False
    for k, c in enumerate(s):
        d = int(c)
        pos = len(s) - k - 1
        g = pos // 4
        u = pos % 4
        if d:
            if out and gap:
                out += "零"
            gap = False
            if not (d == 1 and u == 1 and not out):
                out += DIG[d]
            out += ["", "十", "百", "千"][u]
        else:
            gap = True
        if not u and g and int(s[max(0, k - 3) : k + 1]):
            out += ["", "万", "亿"][g]
    return out


def mandarin(x):
    pos = 0
    py = []
    ends = []
    while pos < len(x):
        for n in range(min(len(x) - pos, lex["maxlen"]), 0, -1):
            sub = x[pos : pos + n]
            if sub in lex["words"]:
                py.extend(lex["words"][sub])
                pos += n
                ends.append(pos)
                break
        else:
            raise ValueError("Chinese OOV " + x[pos])
    # Adjacent unknown monosyllables form a short prosodic foot.
    cuts = []
    q = 0
    while q < len(ends):
        if q + 1 < len(ends) and ends[q + 1] - (ends[q - 1] if q else 0) == 2:
            q += 1
        cuts.append(ends[q])
        q += 1
    ends = cuts
    prev = 0
    for end in ends:
        phones = []
        for i in range(prev, end):
            c = x[i]
            v = py[i]
            t = v[-1]
            n = py[i + 1][-1] if i + 1 < len(py) else ""
            if t == "3" and n == "3" or c == "不" and n == "4":
                t = "2"
            if c == "一" and n in ("1", "2", "3", "4") and (i == 0 or x[i - 1] != "第"):
                t = "2" if n == "4" else "4"
            phones.extend(IDX[p] for p in lex["phones"][v[:-1] + t])
        yield x[prev:end], phones
        prev = end
