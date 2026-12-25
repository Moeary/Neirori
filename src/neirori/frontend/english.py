import functools

from .vocabulary import CMU, IDX, LP, lex


def ennum(a):
    d = lex["digit"]

    def say(n):
        if n < 20:
            return [d[n]]
        for base, word in (
            (10**9, "billion"),
            (10**6, "million"),
            (1000, "thousand"),
            (100, "hundred"),
            (10, ""),
        ):
            if n >= base:
                return (say(n // base) + [word] if word else [d[18 + n // 10]]) + (
                    say(n % base) if n % base else []
                )

    if a.startswith("0") or len(a) > 12:
        return [d[int(x)] for x in a]
    if len(a) == 4 and (1100 <= int(a) <= 1999 or 2010 <= int(a) <= 2099):
        b = int(a[2:])
        return (
            say(int(a[:2]))
            + (["oh"] if 0 < b < 10 else [])
            + (say(b) if b else ["hundred"])
        )
    return say(int(a))


@functools.lru_cache(150000)
def eng(x):
    if (
        x.isupper()
        and len(x) <= 5
        and (
            x not in ("A", "I")
            and (
                x
                in (
                    "AI",
                    "US",
                    "UK",
                    "USA",
                    "API",
                    "GPU",
                    "CPU",
                    "TTS",
                    "IT",
                    "EU",
                    "AI",
                    "TV",
                    "CEO",
                    "USB",
                    "PC",
                    "ID",
                    "BBC",
                    "OK",
                    "HTML",
                    "HTTP",
                    "NPU",
                    "GPT",
                    "UI",
                    "ASR",
                )
                or x.lower() not in CMU
            )
        )
    ):
        return [
            IDX[p]
            for c in x
            if "A" <= c <= "Z"
            for p in lex["letters"][ord(c) - 65].split()
        ]
    x = x.lower()
    if x in CMU:
        return [LP + 1 + lex["alpha"].index(c) for c in CMU[x]]
    o = []
    s = x.replace("'", "")
    while s:
        if s == "e" and len(x) > 3 and o:
            break
        a, p = next((a, p) for a, p in lex["rules"] if s.startswith(a))
        o += p.replace("+", " ").split()
        s = s[len(a) :]
    return [IDX[v] for v in o]
