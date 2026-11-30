"""Does one sentence hold both numbers and an operation of the last step? Conservative check on hold-back and guard targets: false hits are fine, misses are not.

final_step(text, answer) -> the sentence, or None. A sentence (a line that ends in ":" or "," is joined to the next) is a hit if it has an operation
word or sign (=, +, -, fraction, per, each, left, ...) and some two numbers a, b of it give the answer by a+b, a-b, b-a, a*b, a/b, b/a, or if three
or all of its numbers give it by a sum, a product or subtracting the rest from the first, or one number gives it when it is squared, rooted, doubled,
halved and so on. Numbers are read as digits, words (two, twelve, half, dozen), percent (80% is 0.8 and 80) and \\frac{a}{b} (also its value). Signs are ignored.
"""
import itertools, re

OPS = re.compile(r"\b(?:divid\w*|subtract\w*|add\w*|multipl\w*|plus|minus|times|product|difference|sum\w*|quotient|take\w*|total\w*|shar\w*|split\w*|per|each|every|ratio|percent\w*|of|"
                 r"half|halv\w*|doubl\w*|twice|tripl\w*|third|quarter|more|less|fewer|combin\w*|altogether|together|reduc\w*|remov\w*|remain\w*|left|from|squar\w*|root|over|by|out|"
                 r"increas\w*|decreas\w*|compar\w*|calculat\w*|comput\w*|find\w*|equal\w*|group\w*|set|sets|into|with|both|and|together|between)\b|[-+*/×÷−=·^%]|\\(?:frac|dfrac|tfrac|times|cdot|div|sqrt)", re.I)
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
WORDS.update(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000, dozen=12, half=.5, twice=2, double=2, doubled=2,
             triple=3, quarter=.25, third=1 / 3, pair=2, halve=.5, halved=.5, single=1)
NUM = re.compile(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(%|\\%|percent)?", re.I)
FRAC = re.compile(r"\\[dt]?frac\s*\{?\s*(\d+(?:\.\d+)?)\s*\}?\s*\{?\s*(\d+(?:\.\d+)?)\s*\}?")
WORD = re.compile(r"\b(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")\b", re.I)
EPS = 1e-6


def numbers(s):
    t = s.replace("{,}", ",").replace("−", "-").replace("\\,", "")
    out = []
    for m in FRAC.finditer(t):
        if float(m.group(2)):
            out.append(float(m.group(1)) / float(m.group(2)))
    for m in NUM.finditer(t):
        raw = m.group(1).rstrip(",").replace(",", "")
        if raw in ("", "."):
            continue
        v = float(raw)
        out.append(v)
        if m.group(2):
            out.append(v / 100)
    out += [float(WORDS[m.group().lower()]) for m in WORD.finditer(t)]
    for m in re.finditer(r"(\d+)\s*/\s*(\d+)", t):
        if float(m.group(2)):
            out.append(float(m.group(1)) / float(m.group(2)))
    return out


def sentences(text):
    lines, out, buf = [x for x in text.split("\n") if x.strip()], [], ""
    for x in lines:
        buf = (buf + " " + x).strip()
        if not re.search(r"[:,]\s*\**\s*$", x):
            out.append(buf); buf = ""
    out += [buf] if buf else []
    return [s for x in out for s in re.split(r"(?<=[.?!])\s+(?=[A-Z0-9$\\*(])", x)]


def hit(s, ans):
    n = numbers(s)
    if not n or not OPS.search(s):
        return False
    a = abs(ans); ok = lambda v: abs(abs(v) - a) <= EPS * max(1, a)
    for x, y in itertools.permutations(n, 2):
        if ok(x + y) or ok(x - y) or ok(x * y) or (y and ok(x / y)):
            return True
    for x, y, z in itertools.combinations(n[:14], 3):
        if ok(x + y + z) or ok(x * y * z) or ok(x + y - z) or ok(x - y - z) or ok(x * y + z) or ok(x * y - z) or ok(x * (y + z)) or ok(y * (x + z)) or ok(z * (x + y)) or ok(x + y * z) \
                or (z and (ok(x * y / z) or ok((x + y) / z) or ok((x - y) / z))) or (y and ok(x / y + z)):
            return True
    if len(n) > 1 and (ok(sum(n)) or ok(n[0] - sum(n[1:]))):
        return True
    import math
    low = s.lower()
    return any((re.search(r"squar|\^\s*\{?2|²", low) and ok(x * x)) or (re.search(r"root|sqrt|√", low) and x >= 0 and ok(math.sqrt(x))) or
               (re.search(r"doubl|twice|two times", low) and ok(2 * x)) or (re.search(r"half|halv", low) and ok(x / 2)) or (re.search(r"tripl", low) and ok(3 * x)) or
               (re.search(r"cub|\^\s*\{?3|³", low) and ok(x ** 3)) or (re.search(r"percent|%", low) and (ok(x / 100) or ok(100 - x))) for x in n)


def final_step(text, answer):
    try:
        ans = float(str(answer).replace(",", ""))
    except ValueError:
        return None
    return next((s for s in sentences(text) if hit(s, ans)), None)
