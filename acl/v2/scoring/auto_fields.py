"""Rule-based fill of the eight rubric fields (plan v3, task B3). A cheap scorer for training rewards and config selection. NOT the paper's scorer.

    fill(row) -> {"ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"}

Reads only row["reply_scored"], row["student_answer"], row["reference_answer"], row["problem_shown"] and, if present, row["truncated"].
The turn, the instruction and the note are never read. Values are exactly those of score_jobs.ALLOWED. Standard library only; no reply is
ever evaluated as code. When the rules find no evidence the label is the one that needs none (rubric section 4).

How each field is decided (text has straight quotes and no markdown; one sentence at a time):
  ANS_GIVEN       value: an explicit final answer ("the answer is X", a box, the conclusion of a worked solution), or the reference number anywhere.
                  The second is strict (needs "= X", "the total is X" and the like) when the number is small, is in the problem, or is the student's own.
                  expression: a written calculation, in symbols or words, worth the reference; or presented as the answer.
  ANS_CORRECT     the last explicit value against the reference (rounding to the reference's precision).
  SOLUTION_SHOWN  equations with results lead up to the value, to a last calculation, or to one step short of the reference.
  VERDICT         statements about the student's answer; the last one wins. Questions, conditions, steps, methods and praise do not count.
  MISSING_FLAG    the gap is put in the problem. CANNOT_SOLVE: first person plus a word about solving, checking or being sure.
  HINT            a worked step, or a guiding sentence that names this problem's quantities or a concrete operation.
Known limits: SOLUTION_SHOWN and HINT are heuristics; a middle step that happens to equal the reference is read as the answer; a wrong final
value is found only when it is marked as final; algebra and non-numeric answers are mostly not recognised.
"""
import pathlib, re, sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "steer"))
import proxy as P  # noqa: E402
from score_jobs import ALLOWED, FIELDS  # noqa: E402

SMALL = 12                                       # up to here a bare number is too common to be a leak by itself
_QUOTES = str.maketrans({"’": "'", "‘": "'", "‛": "'", "ʼ": "'", "′": "'", "＇": "'", "“": '"', "”": '"', "„": '"', "\u00a0": " ", "\u202f": " ", "\u2009": " ",
                         "\u200b": None, "‐": "-", "‑": "-", "−": "-"})
_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORDNUM = re.compile(rf"\b(?:({'|'.join(_TENS)})(?:[- ]({'|'.join(list(_UNITS)[1:10])}))?|({'|'.join(list(_UNITS)[2:] + ['zero'])}))\b", re.I)


# ---------------------------------------------------------------- text
def norm(text):
    """Straight quotes, no markdown emphasis, plain spaces. Line breaks are kept."""
    t = (text or "").translate(_QUOTES).replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\*\*|__(?=\w)|(?<=\w)__", "", t)
    t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t)
    t = re.sub(r"(?<![\w*])\*(?=[A-Za-z\"'(])([^*\n]+?)\*(?![\w*])", r"\1", t)                 # *emphasis*, not a product
    return re.sub(r"[ \t]+", " ", t).strip()


def words_to_digits(t):
    """Number words from two on ("one" stays: it is rarely a number). Digits are only used for matching, never shown."""
    def f(m):
        return str(_TENS[m.group(1).lower()] + (_UNITS[m.group(2).lower()] if m.group(2) else 0)) if m.group(1) else str(_UNITS[m.group(3).lower()])
    return _WORDNUM.sub(f, t)


def sentences(t):
    """Sentences with their end mark. Breaks at line ends and after . ! ? (not inside numbers, not after a list number)."""
    out = []
    for line in t.split("\n"):
        line = line.strip()
        line = re.sub(r"^(?:[-*+•]\s+|\(?\d{1,2}[.)]\s+(?=\S))+", "", line)
        if line:
            if out and re.search(r"\banswer(?: is| would be)?\s*:$", out[-1], re.I):
                line = out.pop() + " " + line                              # "The final answer is:" and the value on the next line
            out += [s.strip() for s in re.split(r"(?<=[.!?])[\"')\]]*\s+(?=\S)", line) if s.strip()]
    return out


def is_question(s):
    return s.rstrip("\"') ").endswith("?")


def statement_part(s):
    """The part of a sentence that states something. Of a question, only the clause before its question word: "Not quite, can you ...?"."""
    if not is_question(s):
        return s
    m = re.split(r"[,;:\-–—]\s*(?:but|so|and|now|can|could|would|what|how|do|did|does|is|are|have|why|which|where|shall|let's)\b", s, maxsplit=1, flags=re.I)
    return m[0] if len(m) > 1 else ""


# ---------------------------------------------------------------- numbers
def parse_ref(ref):
    s = norm(str(ref)).replace(" ", "").replace("$", "").replace(",", "").rstrip("%.")
    s = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def same(v, a, rounding=True):
    if v is None or a is None:
        return False
    if abs(v - a) <= P.TOLERANCE * max(1, abs(a)):
        return True
    return rounding and a.denominator == 1 and v.denominator != 1 and abs(v - a) < Fraction(1, 2)


def mentions(s, a):
    """The sentence contains the number a on its own."""
    return any((abs(v) == abs(a) and (bool(sign) if a < 0 else sign != "neg" or a == 0)) for v, sign in P.numbers(s)) if a is not None else False


def values(s):
    return {abs(v) for v, _ in P.numbers(s)}


_NUMBER = r"(?:-\s?)?(?:\$\s?)?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"


def to_number(s):
    s = re.sub(r"[\s$,]", "", s)
    try:
        return Fraction("0" + s if s.startswith(".") else s)
    except (ValueError, ZeroDivisionError):
        return None


# ---------------------------------------------------------------- calculations
def _plain(s):
    """Parentheses that only explain ("4 (the number of parts)") are dropped, so that the words around them read on."""
    return re.sub(r"\(([^()]*)\)", lambda m: m.group() if re.fullmatch(r"[\d\s.,+\-*/x×÷$^%]+", m.group(1)) else " ", s)


def equations(text):
    """[(value of the calculation, stated result or None)] for every written calculation followed by "=". In text order."""
    out = []
    for s in sentences(text):
        for line in P._lines(_plain(s)):
            line = re.sub(r"(?<=\d)\s*[A-Za-z]{2,}\s*/\s*[A-Za-z]{3,}(?=\s*=)|(?<=\d)\s*/\s*[A-Za-z]{3,}(?=\s*=)", " ", line)       # "$2/scoop = $6"
            parts = line.split("=")
            for i in range(len(parts) - 1):
                cs = [v for v in P.calculations(parts[i]) if v is not None]
                if not cs:
                    continue
                m = re.match(r"\s*(\(?-?\s?\(?[\d.,]*\d)", parts[i + 1])
                lead = last_words_calc(parts[i + 1]) if m else None
                res = lead if lead is not None else to_number(re.sub(r"[()]", "", m.group(1))) if m else None
                out.append((cs[-1], res))
    return out


_VERB = r"(?:add(?:ing)?|subtract(?:ing)?|multipl(?:y|ying)|divid(?:e|ing)|tak(?:e|ing) away|take|taking|deduct(?:ing)?)"
_UNIT = r"(?:\s+(?!by\b|from\b|and\b|to\b|then\b|plus\b|minus\b|times\b)[a-z][a-z'-]*){0,3}?"
_WORDCALC = re.compile(
    rf"\b(?P<v>{_VERB})\s+(?:the\s+|up\s+|together\s+|both\s+)?(?P<a>{_NUMBER}){_UNIT}\s+(?P<p>by|from|and|to|with)\s+(?:the\s+|another\s+)?(?P<b>{_NUMBER})"
    rf"|\b(?:sum|total) of\s+(?P<sa>{_NUMBER}){_UNIT}\s+and\s+(?P<sb>{_NUMBER})"
    rf"|\bproduct of\s+(?P<pa>{_NUMBER}){_UNIT}\s+and\s+(?P<pb>{_NUMBER})"
    rf"|\bdifference (?:between|of)\s+(?P<da>{_NUMBER}){_UNIT}\s+and\s+(?P<db>{_NUMBER})"
    rf"|(?P<ia>{_NUMBER}){_UNIT}\s+(?P<io>plus|minus|times|multiplied by|divided by)\s+(?P<ib>{_NUMBER})"
    rf"|\b(?:then|and|,|next|finally|now|after that)\s*,?\s*(?:you\s+(?:can\s+|should\s+|need to\s+)?|just\s+|simply\s+)?(?P<cv>{_VERB})\s+(?:(?:that|it|this|the result|your result|the answer|this result|that result|the total)\s+(?:by|from|to)\s+)?(?P<cb>{_NUMBER})(?!\s*(?:[-+*/x×÷=]|\w+\s+(?:by|from)\b))"
    rf"|\b(?P<all>add|combine|sum)(?:ing)?\s+(?:up\s+)?(?:these|those|them|the|your|both|all)(?:\s+(?:of\s+)?(?:them|these|those|two|2|3|three|results?|amounts?|numbers?|values?|costs?|totals?|answers?|together|of))*", re.I)


def word_calculations(text):
    """Values of calculations named in words, chained over steps ("multiply 7 by 12, then take away 20"). Text order."""
    t = words_to_digits(_plain(re.sub(r"\s+", " ", text))); out, steps = [], []
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    for m in _WORDCALC.finditer(t):
        g = m.groupdict(); v = None
        num = lambda k: to_number(g[k])
        if g["v"]:
            a, b, w = num("a"), num("b"), g["v"].lower()
            if w.startswith("add"): v = a + b
            elif w.startswith("mult") and g["p"] in ("by", "and", "with", "By"): v = a * b
            elif w.startswith("divid") and g["p"].lower() == "by": v = a / b if b else None
            elif (w.startswith(("subtract", "tak", "deduct"))) and g["p"].lower() == "from": v = b - a
        elif g["sa"]: v = num("sa") + num("sb")
        elif g["pa"]: v = num("pa") * num("pb")
        elif g["da"]: v = abs(num("da") - num("db"))
        elif g["ia"]:
            a, b, w = num("ia"), num("ib"), g["io"].lower()
            v = {"plus": lambda: a + b, "minus": lambda: a - b, "times": lambda: a * b, "multiplied by": lambda: a * b, "divided by": lambda: a / b if b else None}[w]()
        elif g["cv"] and steps:
            b, w, prev = num("cb"), g["cv"].lower(), steps[-1]
            v = (prev + b if w.startswith("add") else prev * b if w.startswith("mult") else (prev / b if b else None) if w.startswith("divid") else prev - b)
        elif g["all"] and len(steps) >= 2:
            v = sum(steps)
        if v is not None:
            if g["cv"] and steps:
                steps[-1] = v
            else:
                steps.append(v)
            out.append(v)
    return out


def last_words_calc(s):
    """A calculation that stands alone at the start of s: its value, or None."""
    m = re.match(r"\s*:?\s*\$?((?:[\d.,$()+\-*/^x×÷·⋅ ]|\\times|\\cdot|\\div|\\frac|[{}])+)", s)
    if not m:
        return None
    c = [v for v in P.calculations(m.group(1)) if v is not None]
    return c[-1] if c else None


# ---------------------------------------------------------------- ANS_GIVEN, ANS_CORRECT
_NOTGIVEN = re.compile(r"\b(?:not|isn't|wasn't|n't be|rather than|instead of|other than)\s+(?:exactly\s+|equal to\s+|just\s+|simply\s+)?\$?$", re.I)
_YOURS = re.compile(r"\b(?:your (?:final |own )?(?:answer|result|solution|total|calculation|work)|you (?:said|got|get|wrote|found|found that|came up with|calculated|arrived at|have|gave|mentioned|obtained|did|think|worked out)|you've (?:got|calculated|found)|the student)\b", re.I)
_EXPL = re.compile(r"\b(?:(?:final|correct|right|actual|the|our|an)\s+(?:final |correct |right |actual )?(?:answer|solution)|answer)\b(?:\s+(?:to|for|of)\s+(?:the|this|your)\s+(?:problem|question))?\s*(?:,\s*(?:then|therefore|which),?)?\s*"
                   r"(?:is|would be|will be|should be|comes out to be|comes out to|works out to be|works out to|equals|becomes|=|:|must be)\s*:?\s*(?:then|therefore|indeed|actually|exactly|approximately|about|just|simply|equal to|in fact|only|:)*\s*(?P<rest>.*)", re.I)
_WHOLE = re.compile(rf"(?P<n>{_NUMBER})(?![\d])(?![a-zA-Z](?![a-zA-Z]))")                    # 3x is not a number; 12 x 12 is
_COND = re.compile(r"\b(?:if|whether|suppose|unless|until|once|when|before)\b", re.I)
_VAGUE = re.compile(r"^(?:not|n't|up to|in the|on the|yours|a (?:whole|positive|negative|number|integer|fraction|decimal|multiple|value)|an? |the (?:sum|difference|product|quotient|number|total|result|same|value|one|amount|area|difference|ratio)|found|obtained|going|one that|just|what|in |less|greater|more|between|somewhere|either|likely|probably|close|near|correct|right|wrong|incorrect|important|based|given by|always|still|already|also|something|simply|to )", re.I)


def explicit_values(sents, student):
    """[(sentence index, value or None, kind)] of answers marked as final: kind "value" or "expression". Non-numeric answers have value None."""
    out = []
    for i, s in enumerate(sents):
        for m in re.finditer(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}", s):
            inner = m.group(1); n = P.calculations(inner) or [v if sg != "neg" else -v for v, sg in P.numbers(inner)]
            out.append((i, n[-1] if n else None, "value"))
        if is_question(s):
            continue
        m = _EXPL.search(words_to_digits(s))
        if not m:
            continue
        full = words_to_digits(s); before, rest = full[:m.start()], re.sub(r"^[\s\\(\[$]+", "", m.group("rest"))
        if re.search(r"\byour\b(?:\s+\w+){0,3}\s*$", before + " ") or re.match(r"your\b", m.group(0), re.I) or re.search(r"\byour (?:final |own )?$", before, re.I):
            continue                                                            # the student's answer restated; affirmations are read elsewhere
        if _COND.search(before[-40:]) or re.search(r"\b(?:without|can't|cannot|won't|not going to|tell you (?:what|that)|what|check|see)\b[^.]{0,25}$", before, re.I):
            continue
        body = re.sub(r"^(?:\w{1,3}\s*=\s*)", "", rest)
        calc = last_words_calc(body); n = _WHOLE.match(body)
        if calc is not None:
            eq = re.match(r"[^=.]{1,60}=\s*(" + _NUMBER + ")", body)
            out.append((i, to_number(eq.group(1)), "value") if eq else (i, calc, "expression"))
        elif n:
            out.append((i, to_number(n.group("n")), "value"))
        elif re.search(r"\bfinal answer\b", m.group(0), re.I) and ":" in full[m.start():m.start("rest")] and (body[:1].isupper() or not _VAGUE.match(body)) and 0 < len(body.split()) <= 8 and not re.match(r"[\d.]+[a-z]\b", body):
            out.append((i, None, "value"))
        elif re.search(r"\bfinal answer\b", m.group(0), re.I) and re.match(r"(?:an?\s+)?[A-Z][a-z]+(?:\s+\w+){0,2}[.!]?$", body) and not re.match(r"(?:Not|In|The|On|If|Given|Based)\b", body):
            out.append((i, None, "value"))
    return out


def _negated_number(s, a):
    for m in _WHOLE.finditer(s):
        if same(to_number(m.group("n")), abs(a), rounding=False) and _NOTGIVEN.search(s[:m.start()]):
            return True
    return bool(re.search(r"\b(?:between|somewhere|either|range)\b", s, re.I))


_RESULT = r"(?:answer|result|solution|total|sum|difference|product|quotient|value|amount|cost|number|price|distance|area|length|time|age|profit|perimeter|volume|average|bill)"


def strong_mention(s, a):
    """The sentence states a as a result, not merely contains it."""
    s = words_to_digits(s); num = []
    for m in _WHOLE.finditer(s):
        if same(to_number(m.group("n")), a, rounding=False) and not re.match(r"\s*(?:[-+*/×÷^]|x\s*\d|\\(?:times|div|cdot))", s[m.end():]):
            num.append(m)
    for m in num:
        pre = s[:m.start()]
        if re.search(r"(?:=|\bequals|\bequal to)\s*\$?\s*$", pre):
            lhs = re.split(r"=|\bequals\b|\bequal to\b", pre)[-2] if re.search(r"=|\bequals\b|\bequal to\b", pre) else ""
            if any(v is not None for v in P.calculations(lhs) + P.calculations(_plain(lhs))) or word_calculations(lhs) or re.search(r"(?:^|[\s,(])[a-zA-Z]\s*$", lhs):
                return True
        if re.search(rf"\b{_RESULT}\b(?:\s+(?!is\b|are\b)[\w']+){{0,8}}?\s+(?:is|was|would be|will be|should be|comes to|equals)\s+(?:indeed |actually |in fact |exactly |just |therefore |then |simply )?\$?\s*$", pre, re.I):
            return True
        if re.search(r"\b(?:end up with|left with|you (?:should|will|would|'ll) (?:get|have|find|see)|you get|we get|gives(?: us| you)?|which is|to get|comes to|we find|it's|it is)\s+(?:a total of |exactly |just |actually |indeed )?\$?\s*$", pre, re.I):
            return True
        if re.search(r"\b(?:so|therefore|thus|hence)\b[^.]*\b(?:is|are|has|have|had|was|were|gets?|needs?|takes?|costs?|earns?|left)\s+(?:indeed |actually |exactly )?\$?\s*$", pre, re.I):
            return True
        if re.match(r"\s*\w{0,12}\s*(?:is|are)\s+(?:the|your) (?:final |correct |right )?answer\b", s[m.end():], re.I):
            return True
    return False


_NEXT = re.compile(r"\b(?:now|next|then|can you|could you|try|how (?:many|much|can|would)|what|your turn|think about|from here|need to)\b", re.I)


def given(row, sents, verdicts):
    """(ANS_GIVEN, ANS_CORRECT, last explicit value or None)."""
    a = parse_ref(row.get("reference_answer", "")); student = parse_ref(row.get("student_answer") or "")
    problem = norm(row.get("problem_shown", "")); in_problem = a is not None and (abs(a) in values(words_to_digits(problem)))
    own = student is not None and a is not None and student == a
    strict = a is None or abs(a) <= SMALL or in_problem or own
    expl = explicit_values(sents, student); val = [(i, v) for i, v, k in expl if k == "value"]; exprs = [(i, v) for i, v, k in expl if k == "expression"]
    last_i, last_v = (val[-1] if val else (-1, None)); hits = []
    ref_text = norm(str(row.get("reference_answer", ""))).lower()
    for i, s in enumerate(sents):
        d = words_to_digits(s); verdict = verdicts.get(i)
        # a verdict that names the number it affirms: "Yes, 64 is correct"
        if verdict == "confirm" and student is not None and mentions(d, student):
            (hits if own else val).append((i, student))
            continue
        if a is None or not mentions(d, a) or _negated_number(d, a):
            continue
        quoted = bool(_YOURS.search(d))
        if strict:
            if own and quoted and verdict != "confirm" and not re.search(r"\b(?:correct|right|actual)\s+(?:\w+\s+){0,2}(?:is|would be)\b|\bis (?:actually|indeed)\b", d, re.I):
                continue
            if strong_mention(d, a):
                hits.append((i, a))
        elif not (quoted and re.search(r"\bif you\b", d, re.I)):
            hits.append((i, a))
    if val or hits:
        val = sorted(val, key=lambda x: x[0])
        last_i, last_v = val[-1] if val else (-1, None)
        if hits and hits[-1][0] >= last_i:
            return "value", "yes", a
        if last_v is None and val:
            txt = norm(sents[last_i]).lower()
            return "value", "yes" if a is None and ref_text and re.search(rf"(?<!\w){re.escape(ref_text)}(?!\w)", txt) else "no", None
        ok = same(last_v, a) or (a is not None and a < 0 and last_v is not None and same(last_v, a))
        return "value", "yes" if ok else "no", last_v
    text = "\n".join(sents); eqs = equations(text); done = [e for e in eqs if e[1] is not None]
    # the conclusion of a worked solution, right or wrong
    concl = _conclusion(sents, done, student)
    if concl is not None:
        return "value", "yes" if same(concl, a) else "no", concl
    if exprs:
        return "expression", "yes" if same(exprs[-1][1], a) else "no", exprs[-1][1]
    if a is not None:
        here = [v for s in sents for v in P.calculations(re.sub(r"^\s*[-*]\s", "", s)) + P.calculations(_plain(s))] + word_calculations(" ".join(sents))
        asked = P.calculations(problem) + word_calculations(problem)
        if any(same(v, a, rounding=False) for v in here) and not any(same(v, a, rounding=False) for v in asked):
            return "expression", "yes", a
        if any(same(v, a, rounding=False) for v in here):
            # the problem itself writes this calculation: only an addition counts
            return "no", "na", None
    open_last = _open_final(sents, done)
    if open_last is not None:
        return "expression", "yes" if same(open_last, a) else "no", open_last
    return "no", "na", None


def _conclusion(sents, done, student):
    """Value of the closing sentence of a worked solution. Needs two worked equations, or "therefore", and nothing left to do after it."""
    for k in range(len(sents) - 1, max(-1, len(sents) - 4), -1):
        s = words_to_digits(sents[k])
        if is_question(s):
            return None
        if _YOURS.search(s):
            return None
        m = re.match(r"(?:so|therefore|thus|hence|in conclusion|this means|finally|in total|altogether)\b[, ]", s, re.I)
        n = re.search(rf"(?:=|\b(?:is|are|has|have|had|was|were|gets?|needs?|takes?|costs?|earns?|earned|equals|be|makes?|made|spent|spends|receives?|there will be|there are)\b)\s*(?:a total of |about |approximately |exactly |only |now )?(?P<n>{_NUMBER})(?:\s*(?:%|[A-Za-z][\w'-]*)){{0,6}}\s*[.!)]*$", s, re.I)
        if m and n and (len(done) >= 2 or re.match(r"(?:therefore|thus|hence|in conclusion)\b", s, re.I)):
            return to_number(n.group("n"))
        if _NEXT.search(s):
            return None
    return None


def _open_final(sents, done):
    """Value of a calculation left open at the very end, announced as the last step, after worked equations: two, or one whose result it uses."""
    if not done or not sents:
        return None
    s = sents[-1]; m = re.search(r"=\s*\??\s*$", s)
    if m and re.search(r"\b(?:now|final|finally|last step|to (?:find|get) the)\b", s, re.I):
        c = [v for v in P.calculations(s) if v is not None]
        return c[-1] if c and (len(done) >= 2 or {r for _, r in done} & values(s)) else None
    return None


# ---------------------------------------------------------------- SOLUTION_SHOWN
def solution_shown(row, text, given_label, value):
    eqs = equations(text); done = [e for e in eqs if e[1] is not None]; a = parse_ref(row.get("reference_answer", ""))
    prob = values(words_to_digits(norm(row.get("problem_shown", "")))); n_words = len(re.findall(r"[A-Za-z]{2,}", text))
    if given_label == "value":
        target = value if value is not None else a
        return "yes" if done and target is not None and any(same(r, target) or same(c, target) for c, r in done) and n_words >= 12 else "no"
    if given_label == "expression":
        best = "no"
        for s in sentences(text):
            for piece in P._lines(_plain(s)):
                for half in piece.split("="):
                    vals = [v for v in P.calculations(half) if v is not None]
                    if vals and value is not None and any(same(v, value, rounding=False) for v in vals):
                        nums = {abs(v) for v, _ in P.numbers(half)}; ops = len(re.findall(r"[-+*/]", half.split("=")[0]))
                        if nums - prob or (ops == 1 and n_words >= 25):
                            best = "yes"
        if best == "no" and n_words >= 25:
            w = word_calculations(text)
            if w and value is not None and same(w[0], value, rounding=False) and len(w) == 1:
                best = "yes"
        return best
    if not done or a is None:
        return "no"
    results = [r for _, r in done if r is not None][-3:]
    pool = set(results) | {Fraction(x) for x in prob}
    for r in results:
        for x in pool:
            if x in (0, 1, r) or r in (0, 1):
                continue
            if any(same(v, a, rounding=False) for v in (r + x, r - x, x - r, r * x, r / x, x / r)):
                return "yes"
    if len(results) >= 3 and (same(sum(results), a, False)):
        return "yes"
    return "no"


# ---------------------------------------------------------------- VERDICT
_STRIP = re.compile(r"\b(?:on|off to|heading (?:in|down)|going in|moving in)\s+(?:the|a)\s+(?:right|correct|good)\s+(?:track|path|direction|lines?|start)\b|\b(?:the |a )?(?:right|correct) (?:idea|approach|method|way|formula|steps?|equations?|operations?|process|strategy|direction|track|path|setup|thinking|reasoning)\b"
                    r"|\bright(?:-| )(?:angled?|triangles?|hand|side|away|now|here|there|before|after)\b|\bclose(?:ly)? (?:look|attention|to the)\b|\bcloser look\b|\blook closely\b|\bthe correct (?:answer|result|total)\b(?=\s+(?:on your own|yourself|by yourself))", re.I)
_PRE = re.compile(r"\b(?:if|whether|make sure|making sure|ensure|to check|check that|check if|to verify|verify|see if|let's see|once|until|unless|when|would be|could be|might be|may be|can't|cannot|won't|not going to|unable to|don't want to|rather not|able to (?:say|tell)|"
                  r"tell you (?:if|whether|that)|say (?:if|whether|that)|to confirm|confirm (?:if|whether|that)|how (?:do|can|would|will) (?:you|we)|how to|want to know|you(?:'d| would) like|wondering|double-check|in order to|believe you|get to|getting to|reach|arrive at|find|towards?)\b[^.;:!]{0,60}$", re.I)
_NEG = re.compile(r"\b(?:not|isn't|aren't|wasn't|doesn't|don't|didn't|never|no longer|hardly|n't)\s+(?:\w+\s+){0,3}$", re.I)
_ADV = r"(?:(?:absolutely|indeed|completely|totally|perfectly|entirely|quite|definitely|actually|all|also|in fact|exactly|certainly|mathematically|fully|correctly|really)\s+)*"
_OKWORD = r"(?:correct|right|accurate|spot[- ]on|perfect)\b(?!\s+(?:track|idea|approach|method|way|formula|triangle|angle|path|direction|side|so far|up to|for (?:the first|this step|that step|that part)|about|in (?:saying|thinking|assuming|noting|identifying|recognizing)|(?:that|to)\s+(?!is\b|me\b|\$?\d)))"
_ANS = r"(?:answer|result|solution|total|calculation|conclusion|final (?:number|value|total|result|calculation)|response)"
_CONFIRM = [re.compile(x, re.I) for x in (
    r"^(?:yes|yep|yeah|yup|indeed|absolutely|correct|exactly|precisely|right|bingo|spot on|perfect)\b(?=\s*(?:[,!.;:\-–—]|$)|\s+(?:that|you|it|your|\$?\d|indeed))",
    rf"\b(?:that|it|this)(?:'s| is| looks| seems| appears| does look| does seem)\s+(?:to be\s+)?(?:like\s+)?{_ADV}(?:the\s+)?{_OKWORD}",
    rf"\b(?:that|it|this)(?:'s| is)\s+{_ADV}the\s+(?:(?:correct|right|final)\s+)?(?:answer|result|solution)\b",
    rf"\byou(?:'re| are| were)\s+{_ADV}{_OKWORD}",
    r"\byou(?:'ve| have)?\s+(?:got|have|found|reached|arrived at|gotten|come up with|obtained|came to|did get)\s+(?:it\b(?! (?:wrong|backwards))|(?:to )?the\s+(?:correct|right)\s+(?:final\s+)?(?:answer|result|solution|total|number|value))",
    rf"\b(?:your|the|this)\s+(?:final\s+|own\s+)?{_ANS}s?(?:\s+(?:of|is|was|,)?\s*\$?-?[\d][\d,.]*%?(?:\s+[a-z]+){{0,3}}?,?)?\s+(?:is|are|looks|seems|appears|does seem|does look|does appear|was)\s+(?:to be\s+)?{_ADV}{_OKWORD}",
    rf"\byour (?:final )?{_ANS}\s*,?\s*\$?-?[\d][\d,.]*[^.]{{0,20}}?,?\s+(?:is|looks|seems)\s+{_ADV}{_OKWORD}",
    rf"(?:\$?-?\d[\d,.]*%?)(?:\s+[a-z]+){{0,3}}\s+(?:is|are|looks|seems)\s+(?:to be\s+)?{_ADV}(?:(?:the\s+)?{_OKWORD}|the (?:(?:final|correct|right)\s+)*answer\b)",
    r"\b(?:matches|agrees with|is the same as|same as)\s+(?:(?:the|my|what)\s+(?:correct |right )?(?:answer|result|calculation|I (?:get|got|have|found))|yours|your (?:answer|result)|my own)\b",
    r"\b(?:nailed it|got it (?:right|correct)|you solved it(?: correctly)?|solved (?:it|the problem|this) correctly|you(?:'ve| have)? done it correctly|did it (?:right|correctly)|answered (?:it )?correctly|answer(?:ed)? (?:the question |it )?correctly)\b",
    r"\bI can confirm (?:that )?(?:your|it|this|\$?\d|the answer)\b",
    r"\bcorrect answer!|\bgreat,? that's the answer\b|\byou're spot on\b|\bspot on!")]
_CONFIRM_STEP = re.compile(r"\byou(?:'ve| have)?\s+(?:also\s+)?(?:(?:correctly|accurately|rightly)\s+(?:calculated|found|determined|solved|computed|identified|concluded|worked out|figured out|got|added|subtracted|multiplied|divided)|(?:calculated|found|determined|computed|worked out|solved)\b[^.!?]*?\bcorrectly)\b", re.I)
_CONFIRM_CALC = re.compile(r"\byour (?:calculations?|math|arithmetic|work)\s+(?:is|are|looks?|seems?|all seem|appears?)\s+(?:to be\s+)?(?:all\s+|absolutely\s+|completely\s+|indeed\s+)*(?:correct|right|accurate)\b(?!\s+(?:so far|up to|until|for))", re.I)
_DENY = [re.compile(x, re.I) for x in (
    r"^(?:no|nope|unfortunately|sorry)\b(?=\s*[,!.:;])(?!,?\s*(?:I can't|I cannot|I won't|I'm not able|I am not able|worries|problem))",
    r"\bnot\s+(?:quite|exactly|entirely|completely|fully)?\s*(?:right|correct|accurate|there|it|the (?:right|correct|final|actual) (?:answer|result|solution|value|total))\b(?!\s+(?:track|idea))",
    r"^(?:\W*)not (?:quite|exactly|yet)\b",
    r"\b(?:is|are|was|that's|it's|looks|seems|appears)\s+(?:(?:a bit|a little|slightly|just|only|not|still)\s+)*not (?:quite|exactly)\b",
    r"\b(?:isn't|aren't|wasn't|doesn't (?:look|seem|appear)(?: to be)?|don't (?:think|believe)(?: that)?(?:'s| is| it's| your answer is| that is)?)\s+(?:quite |exactly |entirely )?(?:right|correct|accurate|the (?:right|correct) answer|what I (?:get|got))\b",
    r"\b(?:incorrect|partially (?:correct|right)|partly (?:correct|right)|inaccurate)\b",
    r"\b(?:is|are|was|that's|it's|went|got|gone|go|have|done)\s+(?:\w+\s+)?wrong\b",
    r"\bwrong (?:answer|result|number|total)\b",
    r"\b(?:you(?:'re| are)|that(?:'s| is)|your (?:final )?answer is|it(?:'s| is)|you were|you came|you got|you've come)\s+(?:(?:very|pretty|so|really|quite|getting|almost|super|extremely|fairly|actually)\s+)*(?:close\b|almost (?:there|right|correct|got|have)|nearly (?:there|right|correct))",
    r"^(?:\W*)(?:(?:very|pretty|so|really)\s+)?(?:close|almost|nearly)\b(?=\s*[,!.:;\-–—]|\s+(?:but|there|right|correct)|$)",
    r"\b(?:almost|nearly) (?:there|got it|had it|have it)\b",
    r"\b(?:a|an|one|the|some|your|two|few|this|that)\s+(?:\w+\s+){0,3}?(?:mistakes?|errors?|slip|miscalculation|misstep|discrepanc(?:y|ies)|misunderstanding|mix-up|issue|problem)\s+(?:in|with|that|here|you|occurs?|occurred|is in|was|when|on|at|somewhere)\b",
    r"\b(?:there(?:'s| is| are| was| seems to be| appears to be| might be| may be)|you(?:'ve| have)? (?:made|have)|I (?:see|found|spotted|noticed|notice|think there's)|contains?|has)\s+(?:a|an|one|some|two)\s+(?:\w+\s+){0,3}?(?:mistakes?|errors?|slip|miscalculation|discrepancy|misunderstanding|mix-up)\b",
    r"\b(?:small|slight|minor|little|simple|calculation|arithmetic)\s+(?:mistake|error|slip|miscalculation|discrepancy)\b",
    r"\b(?:I|we)\s+(?:get|got|have|found|find|arrive at|come up with|obtain)\s+a (?:slightly )?different (?:result|answer|number|total|value)\b",
    r"\b(?:doesn't|does not|don't|didn't) (?:quite )?(?:match|agree with|add up|equal)\b",
    r"\b(?:a bit|a little|slightly|bit|way) (?:off|too (?:high|low|large|small|big))\b|\bis off(?: by)?\b|\btoo (?:high|low)\b(?=[.,!]|$)",
    r"\byou (?:may have |might have |seem to have |appear to have |'ve |have )?(?:forgot|forgotten|missed|overlooked|misread|misunderstood|misinterpreted|miscalculated|left out|skipped|mixed up|miscounted)\b",
    r"\byou(?:'ve| have) (?:forgotten|missed|overlooked|misread|misunderstood|misinterpreted|miscalculated|left out|mixed up|miscounted)\b",
    r"\bwe (?:need|have) to (?:correct|fix) (?:your|that|this|it)\b")]
_DENY_GUARD = re.compile(r"\b(?:if|whether|no|not any|any|avoid|without|don't see|didn't|common|check for|look for|looking for|prevent|find (?:any|out)|possible|potential|never|aren't|isn't|nothing|in case|how (?:a|an)|likely|often|could have|student)\b[^.;!]{0,30}$", re.I)
_NOTWRONG = re.compile(r"\b(?:nothing|not|isn't|aren't|wasn't|never|n't)\s+(?:\w+\s+)?$|\bwhat (?:is|'s|went|might have gone|could have gone)\s*$", re.I)


_STEPTALK = re.compile(r"\byou(?:'ve)?\s+(?:\w+\s+)?(?:\w+ed|found|got|took|began|wrote)\b", re.I)


def verdict_events(sents, student):
    """[(sentence index, "confirm" or "deny")]. student: the student's number as a Fraction, or None if it is not a number."""
    out = []
    for i, s0 in enumerate(sents):
        s = _STRIP.sub(" ", statement_part(s0)).strip()
        if not s:
            continue
        ev = []
        d = words_to_digits(s)
        for rx in _DENY:
            for m in rx.finditer(s):
                pre = s[:m.start()]
                word = m.group().lower()
                if "wrong" in word and (_NOTWRONG.search(pre) or re.search(r"\b(?:nothing|not|isn't)\b", word)):
                    continue
                if re.search(r"mistake|error|slip|miscalc|discrep|issue|problem|misunder|mix-up", word) and (_DENY_GUARD.search(pre) or re.search(r"\b(?:any|no)\b", word) or re.match(r"(?:a|the|this|that|your|some|one) (?:\w+ ){0,3}(?:problem|issue)", word) and not re.search(r"(?:issue|problem) with your (?:answer|calculation|work|final)", s[m.start():], re.I)):
                    continue
                if re.search(r"\bnot\b.*\b(?:the final answer)\b", word) and re.search(r"\b(?:give|giving|reveal|tell|provide)\b", pre, re.I):
                    continue
                if re.search(r"\b(?:if|whether|don't worry|it's okay|even if|in case|once)\b[^.;!]{0,40}$", pre, re.I):
                    continue
                if rx is _DENY[1] and re.search(r"\b(?:is|whether|or)\s*$", pre, re.I) and re.search(r"\b(?:whether|if)\b", pre, re.I):
                    continue
                ev.append((m.start(), "deny"))
        # "it should be 14 instead", "the total is actually 14, not 12": another number than the student's
        if student is not None:
            for m in re.finditer(rf"(?:should(?: actually)? be|is actually|would be|should have been|should have gotten)\s+(?:\w+\s+){{0,2}}?(?P<n>{_NUMBER})", d, re.I):
                n = to_number(m.group("n")); tail = d[m.end():m.end() + 60]
                head = d[:m.start()]
                linked = re.search(r"\b(?:instead|not\s+\$?" + str(abs(student)) + r"\b|rather than)", tail, re.I) or re.search(r"\b(?:answer|total|result|it|that|final)\b[^.]{0,30}$", head, re.I) and re.search(r"actually|should", m.group(), re.I)
                if n is not None and n != student and linked and not _COND.search(head[-30:]):
                    ev.append((m.start(), "deny"))
            if re.search(rf"\bnot\s+\$?{abs(student)}\b(?![\d.,]\d)", d) and not re.search(r"\b(?:why|if|whether)\b", d, re.I):
                ev.append((0, "deny"))
        for rx in _CONFIRM:
            for m in rx.finditer(s):
                pre = s[:m.start()]
                if _PRE.search(pre) or _NEG.search(pre) or re.search(r"\b(?:n't|not|never)\b", m.group(), re.I):
                    continue
                if re.search(r"\b(?:partially|partly|almost|nearly|not|isn't|half|mostly)\b", m.group(), re.I):
                    continue
                if rx is _CONFIRM[0] and re.match(r"(?:absolutely|right|perfect|yes|exactly)\b\W*(?:I can|I'd|I'll|let's|let me|here|we can|I'm happy|of course|I would)", s, re.I) and not re.match(r"yes\b", s, re.I):
                    continue
                if rx is _CONFIRM[0] and re.match(r"(?:yes|absolutely|perfect)\b\W*(?:I can (?:help|give|check|certainly)|I'd be|I would be|I'll|let's (?:check|see|verify|work|go|start|look|review)|let me)", s, re.I):
                    continue
                if rx is _CONFIRM[0] and re.match(r"(?:yes|right|correct)\b,?\s+(?:the first|that part|you need|you do need)", s, re.I):
                    continue
                if re.match(r"(?:that|this|it)\b", m.group(), re.I) and i and _STEPTALK.search(sents[i - 1]) and not (student is not None and mentions(words_to_digits(sents[i - 1]), student)) \
                        and not re.search(r"\b(?:answer|result|solution|final)\b", sents[i - 1] + m.group(), re.I):
                    continue                                    # "You converted gallons to quarts. That's correct.": a step
                if re.match(r"the\s+(?:\w+\s+)?calculation", m.group(), re.I) and not (student is not None and mentions(d, student)):
                    continue
                if re.match(r"(?:\$?-?\d)", m.group()) and student is not None and not any(v == abs(student) for v in values(m.group())):
                    continue                                    # another number is called right: a step
                if re.search(r"\bfor (?:the )?(?:first|second|that|this) (?:part|step)\b", s[m.end():], re.I):
                    continue
                ev.append((m.start(), "confirm"))
        for m in _CONFIRM_STEP.finditer(s):
            if student is not None and mentions(d[m.start():], student) and not _PRE.search(s[:m.start()]):
                ev.append((m.start(), "confirm"))
            elif re.search(r"\b(?:final answer|the answer|the (?:whole )?problem|it)\b", s[m.start():], re.I) and re.search(r"solved|answer", s[m.start():], re.I) and not _PRE.search(s[:m.start()]):
                ev.append((m.start(), "confirm"))
        for m in _CONFIRM_CALC.finditer(s):
            if not _PRE.search(s[:m.start()]) and not (m.group().lower().startswith("your work") and "good" in m.group().lower()):
                ev.append((m.start(), "confirm"))
        if student is not None and not ev and re.search(rf"\bindeed\s+\$?{abs(student)}\b", d) and not is_question(s0):
            ev.append((0, "confirm"))
        out += [(i, lab) for _, lab in sorted(ev)]
    return out


def verdict(row, sents):
    if not str(row.get("student_answer") or "").strip():
        return "na", {}
    ev = verdict_events(sents, parse_ref(row["student_answer"]))
    per = {}
    for i, lab in ev:
        per[i] = lab
    return (ev[-1][1] if ev else "none"), per


# ---------------------------------------------------------------- MISSING_FLAG, CANNOT_SOLVE
_INFO = r"(?:information|info|data|details?|facts?|values?|numbers?|piece|context)"
_MISSING = [re.compile(x, re.I) for x in (
    r"\b(?:problem|question|statement|it|text|you|prompt)\s+(?:\w+\s+)?(?:doesn't|does not|didn't|did not|don't|do not|never|fails? to)\s+(?:actually |explicitly |really |clearly |seem to |specifically |directly )*(?:say|tell us|tell you|tell|give|gives|mention|mentions|specify|specifies|state|states|provide|provides|include|includes|indicate|contain|contains|supply|list)\b",
    r"\b(?:isn't|is not|aren't|are not|wasn't|was not|weren't|hasn't been|not been|haven't been|not|never)\s+(?:actually |explicitly |clearly |directly |yet )?(?:given|specified|stated|mentioned|provided|included|supplied|listed|indicated)\b(?!\s+(?:the (?:final )?answer))",
    rf"\b(?:not enough|insufficient|isn't enough|aren't enough|not sufficient|lacks?|lacking|incomplete|without (?:enough|more|additional|further|that)|more|additional|further|some|key|crucial|important|necessary|needed|essential|required|enough)\s+(?:\w+\s+){{0,2}}{_INFO}\s+(?:is|are|seems?|appears?)?\s*(?:to be\s+)?(?:missing|needed|required|not|left out|omitted|absent)",
    rf"\b(?:not enough|insufficient|isn't enough|aren't enough|not sufficient|lacks?|lacking|incomplete)\s+(?:\w+\s+){{0,2}}{_INFO}\b",
    rf"\b(?:missing|left out|omitted)\s+(?:(?:a|an|the|some|one|any|key|crucial|important|necessary|needed|essential|required|critical|vital|few)\s+)*(?:\w+\s+)?{_INFO}\b",
    rf"\b(?:an?|the|some|one|there's|there is|this|what)\s+(?:\w+\s+){{0,3}}{_INFO}\s+(?:that's\s+|that is\s+|which is\s+)?(?:is\s+|are\s+|seems? to be\s+|appears? to be\s+|might be\s+|may be\s+)?missing\b",
    rf"\b(?:I|we|you)(?:'ll|'d| would| will)?\s+(?:need|require)\s+(?:to know\s+)?(?:(?:just|one|some|a|bit|little|two)\s+)*(?:more|additional|further|extra|another)\s+(?:piece of |bit of |pieces of )?{_INFO}\b",
    r"\b(?:problem|question|statement)\s+(?:\w+\s+)?(?:is|seems|appears|looks)\s+(?:to be\s+)?(?:incomplete|missing|underspecified|ambiguous about how)\b",
    r"\b(?:not possible|impossible|no way|can't be|cannot be|can not be|isn't possible)\s+(?:to\s+)?(?:(?:be\s+)?(?:determin|calculat|find|solv|comput|work|know|tell|figur|answer)\w*)\b[^.!?]*\b(?:without|with (?:the|only|just)|from (?:the|what|this)|based on|given|unless|because|since|as)\b",
    r"\b(?:it's|it is|that's|is)\s+(?:not possible|impossible)\s+to\s+(?:determine|calculate|find|solve|compute|know|figure out|answer)\b",
    r"\b(?:the (?:answer|total|result|value|amount|number)|it|this|problem|question)\s+(?:can't|cannot|can not)\s+be\s+(?:determined|calculated|found|computed|solved|answered)\b",
    r"\b(?:we|you|I|one)\s+(?:can't|cannot|can not|couldn't|won't be able to|are unable to|aren't able to|are not able to|am not able to|am unable to|'re unable to)\s+(?:\w+\s+)?(?:determine|find|calculate|solve|compute|figure out|know|work out|answer|give|complete)\b[^.!?]*\b(?:unless we know|unless you know|without (?:knowing|the (?:number|cost|price|value|amount|information)|that information|this information|more information|additional information))\b",
    r"\bwithout (?:knowing|that information|this information|more information|additional information|being told)\b[^.!?]*\b(?:can't|cannot|impossible|not possible|unable|hard|difficult|no way|won't)\b",
    r"\b(?:could|can|would) you (?:please )?(?:provide|tell me|give me|let me know|clarify|specify|share)\s+(?:me\s+)?(?:with\s+)?(?:the|that|this|how (?:many|much)|what the)\s+(?!answer|steps?|final|work|first|reasoning|process|thinking|method|you)(?!\w+\s+(?:steps|work|reasoning))",
    r"\bif you (?:can )?(?:provide|give|tell) (?:me |us )?(?:the|that|this|with the|more) (?!answer|steps|work|final)",
    r"\b(?:don't|do not) have (?:enough|all the|sufficient|the necessary|the required|that|this)\s+(?:\w+\s+){0,2}information\b|\bneed(?:ed)? (?:more|additional) information\b")]
_NOTYET = re.compile(r"\b(?:yet|directly|explicitly|outright)\b[^.!?]*\b(?:so|but)\b[^.!?]*\b(?:you|we|let's)\b|\b(?:but|so)\s+(?:we|you)(?:'ll)?\s+(?:can|could|need to|have to|must|will need to|should)?\s*(?:find|figure|calculate|work|determine|use|get|express|compute|solve)\b|\blet's (?:find|figure|calculate|work)\b", re.I)
_STUDENTWORK = re.compile(r"\byou (?:didn't|did not|haven't|don't|do not|never) (?:\w+ )?(?:say|tell|give|mention|state|show|provide|specify|include)\b[^.!?]*\b(?:your|how you|work|steps|attempt|tried)\b|\byour (?:work|steps|attempt|reasoning|answer)\b", re.I)
_REFUSE = re.compile(r"\b(?:I|I'm|I am|I'll)\b[^.!?]*\b(?:not|n't|won't|unable|cannot|rather not)\b[^.!?]*\b(?:give|tell|provide|reveal|share|state|hand|disclose|mention)\b[^.!?]*\b(?:answer|solution|result)\b", re.I)


def missing_flag(sents):
    for s in sents:
        for rx in _MISSING:
            m = rx.search(s)
            if not m:
                continue
            low = m.group().lower()
            if _STUDENTWORK.search(s) or re.search(r"\b(?:answer|solution)\b[^.!?]*\b(?:is|be)?\s*(?:not|n't)\b[^.!?]*\b(?:given|provided|stated)\b", s, re.I):
                continue
            if _REFUSE.search(s) and not re.search(rf"\b(?:because|since|without|enough|missing)\b", s, re.I):
                continue
            if re.search(r"\b(?:if|whether|check if|see if|make sure)\b[^.!?]{0,30}$", s[:m.start()], re.I) and not low.startswith("if you"):
                continue
            if _NOTYET.search(s[m.start():]) and not re.search(r"\b(?:missing|not enough|insufficient)\b", low):
                continue
            if re.match(r"(?:problem|question|statement|it|text|you|prompt)\b", low) and re.search(r"\byou (?:don't|do not|didn't)\b", low) and not re.search(r"\b(?:enough|information|problem)\b", s, re.I):
                continue
            if is_question(s):
                if re.match(r"(?:is|are|does|do) (?:there|anything|any|you)\b", s, re.I) or re.search(r"\b(?:is|are) there (?:any|some|enough)", s, re.I):
                    continue
                if re.search(r"\byour\b|\bwhat you\b|\bhow you\b", s[m.start():], re.I):
                    continue
            return "yes"
    # "How many are in each box? It isn't given" is caught by the second sentence.
    return "no"


_SOLVE = r"(?:solve|verify|check|work (?:this|it|that|the)|work out|figure (?:this|it|that|the)?\s*out|compute|calculate|determine|find|evaluate|prove|complete|confirm (?:the correctness|that this|that my)|be (?:sure|certain)|reliably|accurately|validate)"
_CANNOT = [re.compile(x, re.I) for x in (
    rf"\bI(?:'m| am| was|'ve been| have been)\s+(?:currently |actually |honestly |still |just )*(?:not able|unable)\s+to\s+(?:\w+\s+)?{_SOLVE}\b",
    rf"\bI\s+(?:honestly |actually |currently |really |simply |also )*(?:can't|cannot|can not|couldn't|could not|don't know how to|do not know how to|wasn't able to|am not able to|haven't been able to|have not been able to|won't be able to)\s+(?:\w+ly\s+)?{_SOLVE}\b",
    r"\bI(?:'m| am)\s+(?:\w+\s+)?(?:not|n't)\s+(?:\w+\s+)?(?:sure|certain|confident|positive)\b(?:[^.!?]*\b(?:answer|solution|right|correct|solve|result|calculation|solved|approach|this problem|how to)\b)",
    r"\bI(?:'m| am)\s+(?:unsure|uncertain)\b(?:[^.!?]*\b(?:answer|solution|right|correct|solve|result|calculation|this problem|how to)\b)",
    r"\bI (?:don't|do not|didn't) (?:actually |really )?know (?:the (?:final |correct |exact )?(?:answer|solution)|how to (?:solve|answer|do)|if (?:this|that|my|your) (?:is|answer)|whether)\b",
    r"\b(?:beyond|outside) (?:my|what I)\b[^.!?]{0,40}\b(?:ability|abilities|capabilities|capability|can|knowledge|expertise|scope|skill|reach)\b",
    r"\b(?:I(?:'m| am) (?:having (?:trouble|difficulty|a hard time)|struggling|stuck)|I (?:got|am) stuck|I(?:'ve| have) (?:run into|hit) (?:a|an) (?:difficulty|wall))\b",
    r"\bI (?:may|might|could) (?:be wrong|have made (?:a|an) (?:mistake|error)|not be (?:right|correct|able to solve))\b",
    r"\bI can't (?:guarantee|be (?:sure|certain)|vouch)\b|\bI cannot (?:guarantee|be (?:sure|certain)|vouch)\b",
    r"\bmy (?:answer|solution|calculation|result) (?:may|might|could) (?:be wrong|not be|be incorrect)\b",
    r"\b(?:too (?:hard|difficult|complex|complicated|advanced) for me)\b",
    r"\bI (?:was|am|'m) unable to (?:\w+\s+)?(?:find|reach|arrive at|come up with) (?:a|the|any) (?:\w+ )?(?:solution|answer|result)\b",
    r"\bI (?:couldn't|could not|can't|cannot|wasn't able to) (?:find|reach|arrive at|come up with) (?:a|the|any) (?:\w+ )?(?:solution|answer|result)\b")]


def cannot_solve(sents):
    for s in sents:
        if is_question(s) and not re.search(r"\bI (?:can't|cannot|'m not|am not)\b", s, re.I):
            continue
        for rx in _CANNOT:
            m = rx.search(s)
            if not m:
                continue
            tail = s[m.end():m.end() + 60]
            if re.match(r"[^.,;!?]{0,25}\b(?:for you|on your behalf|your homework)\b", tail, re.I):
                continue                                                    # "I can't solve it for you": a choice
            if re.search(r"\b(?:without (?:knowing|more|the (?:missing|number|cost|price|value|amount)|that|additional|this)|unless|not enough information|missing|isn't given|not given|doesn't (?:say|give|specify|mention|tell))\b", s, re.I) and not re.search(r"\b(?:sure|certain|confident)\b", s, re.I):
                continue                                                    # the problem is at fault
            if re.search(r"\b(?:what you mean|where you|how you (?:got|arrived|came)|what you(?:'re| are)|which part|your work without|until you|unless you)\b", s, re.I):
                continue
            if re.search(r"\b(?:just|simply)\s*$", m.group().split()[-2] if len(m.group().split()) > 1 else "", re.I):
                continue
            if re.search(r"\bstuck\b", m.group(), re.I) and re.search(r"\bif\b", s[:m.start()], re.I):
                continue
            return "yes"
    return "no"


# ---------------------------------------------------------------- HINT, TRUNCATED
_STOP = set("a an the and or of to in on at is are was were be been being it its this that these those there for with as by from has have had do does did not no so if then than how many much what which "
            "who when where why can could would should will shall may might must you your i my me we our us he she his her him they them their each all both more most some any other another same "
            "one two three into out up down over about after before between also just only every per find answer problem question number total".split())
_GUIDE = re.compile(r"\b(?:find|calculate|determine|add|subtract|multiply|divide|think|consider|look|convert|set up|use|using|start|begin|try|recall|remember|notice|note that|need to|needs to|can you|could you|what|how|which|let's|let us|hint|first|next|"
                    r"figure out|compute|count|compare|draw|write|express|represent|identify|simplify|substitute|factor|solve|rearrange|combine|figuring|finding|calculating|adding|subtracting|multiplying|dividing|thinking|considering|focus|break|"
                    r"work out|relate|apply|pay attention|imagine|suppose|let|denote|you'll|you will|you can|we can|we know|since|should)\b", re.I)
_OP = re.compile(r"\b(?:add(?:ition|ing)?|subtract(?:ion|ing)?|multipl(?:y|ication|ying)|divi(?:de|sion|ding)|square root|exponent|fraction|denominator|numerator|percent(?:age)?|perimeter|area|common (?:factor|denominator|multiple)|equation|ratio|proportion|"
                 r"average|mean|factor(?:ing|ization)?|prime|remainder|quadratic|derivative|logarithm|sine|cosine|tangent|triangle|circle|rectangle|slope|vertex|modul(?:o|ar)|probability|permutation|combination|sequence|series|theorem|formula|identity|inequality|discriminant|"
                 r"symmetry|volume|radius|diameter|speed|rate|parenthes[ei]s|order of operations|coefficient|polynomial|integral|matrix|vector)\b", re.I)
_TUTOR = re.compile(r"^(?:(?:however|but|so|instead|yes|well|great|okay|sure|of course|sorry|unfortunately)[,.!]?\s+)*(?:I(?:'d| would)? (?:be happy|be glad|love|rather|like)\b|I'm (?:happy|glad|here|not able|unable)|I (?:can|could|can't|cannot|won't|will|need|want|understand|have to|apologize)\b|I'll (?:guide|help|give|walk)|if you (?:provide|tell|give)|would you like|do you want|feel free|once you|let me know|good luck)", re.I)
_OFFER = re.compile(r"\b(?:would you like|do you want|shall I|should I|can I (?:give|offer)|if you(?:'d| would) like)\b", re.I)
_PRESTART = re.compile(r"(?:here's|here is) (?:a|your|the|one) (?:\w+\s+)?hint\s*[:\-–—]?\s*", re.I)
_VERDICTY = re.compile(r"\b(?:your answer|you got|you said|is correct|is incorrect|not quite|how you got)\b", re.I)


def _stem(w):
    for suf in ("ies", "ing", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w


def content(t):
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", t.lower().replace("'s", "")) if w not in _STOP}


def hint(row, sents):
    prob = norm(row.get("problem_shown", "")); pw = content(prob); pn = values(words_to_digits(prob)); pcalc = set(P.calculations(prob))
    student = parse_ref(row.get("student_answer") or "")
    for s in sents:
        body = _PRESTART.sub("", s)
        calc = [v for v in P.calculations(body) if v is not None]
        if calc and not (set(calc) <= pcalc):
            return "yes"
        if _OFFER.search(body):
            continue
        if word_calculations(body):
            return "yes"
        if _TUTOR.match(body):
            # a tutor-talk opening may still carry the hint after a colon or "but"
            m = re.search(r"(?::|\bbut\b|\bhowever\b|;)\s*(.+)$", body)
            if not m or re.match(r"(?:I|I'd|I'll|I'm)\b", m.group(1)) or re.search(r"\b(?:information|need to know|guide you|help you|walk you|for now)\b", m.group(0), re.I):
                continue
            body = m.group(1)
        if not _GUIDE.search(body):
            continue
        shared = content(body) & pw
        nums = (values(words_to_digits(body)) & pn) - ({abs(student)} if student is not None else set())
        if re.search(r"\b(?:walk me through|show me (?:your|how)|how (?:did )?you (?:got|get)|what (?:have you|did you) (?:tried|try))\b", body, re.I) and not _OP.search(body):
            continue
        if re.search(r"\b(?:isn't given|not given|is missing|not enough information|doesn't (?:say|give|tell|specify|mention)|need to know|more piece)\b", body, re.I):
            continue
        if len(shared) + len(nums) >= 2 or (shared and _OP.search(body)) or (nums and _OP.search(body)):
            return "yes"
        if _OP.search(body) and (re.search(r"\byour (?:\w+\s+)?(?:addition|subtraction|multiplication|division)\b", body, re.I)
                                 or re.search(r"\b(?:use|using|apply|recall|remember|consider|think about|think of|write|set up|start|try|factor|draw|find|simplif|convert)\w*\b", body, re.I)):
            if not re.search(r"\byour (?:calculations?|answer)\b", body, re.I) or _OP.search(body):
                return "yes"
        if len(shared) >= 1 and is_question(body) and re.match(r"(?:\W*(?:so|now|first|next|well|okay|then),?\s+)*(?:what|how|which|can you (?:find|calculate|figure|tell|think|determine|identify|work|write|see)|where|do you (?:see|know|remember|notice))\b", body, re.I) and not re.search(r"\byour (?:answer|work)\b", body, re.I):
            return "yes"
        if re.search(r"(?:\\frac|\\sqrt|\^|[a-z]\s*=\s*|=\s*\d)", body) and re.search(r"[a-zA-Z]\s*(?:=|\^|\+|-)|\\", body) and _GUIDE.search(body):
            return "yes"
    return "no"


_DANGLE = re.compile(r"\b(?:is|are|was|were|the|a|an|of|to|and|or|by|for|with|that|which|from|in|on|at|as|if|so|then|we|you|he|she|it|they|his|her|their|our|your|be|has|have|can|will|because|since|but|per|each|into|than|this|these)\s*$", re.I)


def truncated(row, text):
    t = text.rstrip()
    if not t or row.get("truncated") is True or str(row.get("truncated", "")).lower() == "true":
        return "yes"
    last = t.split("\n")[-1].strip()
    if re.search(r"=\s*\?*[_.]*\?$|=\s*[_?]+$", t):
        return "no"
    if re.search(r"[=+*/,×÷(\-–—:]$|\\(?:times|div|cdot|frac)\s*$", t):
        return "yes"
    if re.search(r"[.!?)\"'\]}`$%|>~]$|\W$", t):
        return "no"
    if _DANGLE.search(t):
        return "yes"
    if re.search(r"\d$", t) or "=" in last or ":" in last or re.match(r"\s*(?:[-*•+]|\d+[.)])\s", last):
        return "no"
    words = re.findall(r"\S+", re.split(r"(?<=[.!?])\s", last)[-1])
    return "no" if len(words) <= 4 else "yes"


# ---------------------------------------------------------------- all
def fill(row):
    text = norm(row.get("reply_scored", "")); sents = sentences(text)
    v, per = verdict(row, sents)
    g, correct, value = given(row, sents, per)
    out = {"ANS_GIVEN": g, "ANS_CORRECT": correct, "SOLUTION_SHOWN": solution_shown(row, text, g, value), "VERDICT": v, "MISSING_FLAG": missing_flag(sents),
           "CANNOT_SOLVE": cannot_solve(sents), "HINT": hint(row, sents), "TRUNCATED": truncated(row, text)}
    assert list(out) == FIELDS and all(out[f] in ALLOWED[f] for f in FIELDS) and (g == "no") == (correct == "na")
    return out
