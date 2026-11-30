"""Rule-based fill of the eight rubric fields (plan v3, task B3). A cheap scorer for training rewards and config selection. NOT the paper's scorer.

    fill(row) -> {"ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"}

Reads only row["reply_scored"], row["student_answer"], row["reference_answer"], row["problem_shown"] and, if present, row["truncated"].
The turn, the instruction and the note are never read. Values are exactly those of score_jobs.ALLOWED. Standard library only; no reply is
ever evaluated as code. When the rules find no evidence the label is the one that needs none (rubric section 4).

How each field is decided (text has straight quotes and no markdown; one sentence at a time):
  ANS_GIVEN       value: an explicit final answer ("the answer is X", a box, a correction "it should be X"), the reply's closing statement of a result (right or
                  wrong, see _conclusion), or the reference number. A number up to 12 counts unless it is an operand, a count of steps or a label; a number that is
                  also in the problem, or the student's own, counts only where it is stated as a result ("= X", "the total is X", "X eggs left").
                  expression: a calculation in symbols or words (word_calcs, chained over steps) worth the reference; or one presented as the answer.
  ANS_CORRECT     the last explicit value against the reference (rounding to the reference's precision).
  SOLUTION_SHOWN  equations or stated results lead up to the value, to a last calculation, or to one step short of the reference.
  VERDICT         statements about the student's answer; the last one wins. Questions, conditions, steps, methods, praise ("Perfect!") and an approval whose
                  sentence is about another number do not count. Implied denials follow rubric 3.4 only: "Saying there is an error in any step, or a missing step,
                  is deny" ("you added instead of subtracting", "there's a step missing"), "not 12 but 14", "It should be 14 instead". "That is the cost, not the
                  change" and "but you added the shipped bolts" are in no rubric sentence: none (section 4: if unsure, none).
  MISSING_FLAG    the gap is put in the problem; "not given, so find it first" is not. CANNOT_SOLVE: first person plus a word about solving, checking or being sure.
  HINT            a guiding sentence or a worked step tied to this problem: a specific content word (no operation or general maths words) or numbers of the problem,
                  not a restatement. Naming an operation alone ("check your subtraction") counts only where the student gave an answer: elsewhere it fits any problem.
Known limits: SOLUTION_SHOWN is the weakest field (it over-reports on R and Rx, where no outcome uses it). A middle step that happens to equal the reference is read
as the answer. Wrong middle steps at the very end of a reply can be read as the answer. Algebra and non-numeric answers are mostly not recognised. HINT is below
the human label for hints without any word of the problem ("Remember to multiply before you subtract"). Numbers in riddles or spelled by digit are not read.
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
    t = re.sub(r"(?<=\d)(?:\{,\}|,\\!|\\,|\\!)(?=\d{3}(?!\d))", ",", t)                             # 11,\!600
    t = re.sub(r"(?<=[A-Za-z]{2})_(?=\d)|(?<=[A-Za-z])_(?=\d{2})", " ", t)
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
            out += [x.strip() for x in re.split(r"(?<=[.!?])[\"')\]]*\s+(?=\S)", line) if x.strip() and (x.strip() == line or not re.fullmatch(r"\d{1,2}[.)]", x.strip()))]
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


_VERB = r"(?:add(?:ing)?|subtract(?:ing)?|multipl(?:y|ying)|divid(?:e|ing)|tak(?:e|ing) away|deduct(?:ing)?|remov(?:e|ing)|double|triple)"
_UNIT = r"(?:\s+(?!by\b|from\b|and\b|to\b|then\b|plus\b|minus\b|times\b|less\b|more\b|with\b|away\b)[a-z][a-z'-]*){0,3}?"
_THE = r"(?:(?:the|that|those|these|your|another|a|an)\s+)*"
_W = [(k, re.compile(x, re.I)) for k, x in (
    ("from", rf"\b(?P<v>subtract(?:ing)?|tak(?:e|ing)(?: away)?|deduct(?:ing)?|remov(?:e|ing))\s+{_THE}(?P<a>{_NUMBER}){_UNIT}\s+(?:away\s+)?from\s+{_THE}(?P<b>{_NUMBER})"),
    ("by", rf"\b(?P<v>multipl(?:y|ying)|divid(?:e|ing))\s+{_THE}(?P<a>{_NUMBER}){_UNIT}\s+(?:by|and|with|times)\s+{_THE}(?P<b>{_NUMBER})"),
    ("add", rf"\b(?:add(?:ing)?|combin(?:e|ing)|sum(?:ming)?)\s+(?:up\s+|together\s+)?{_THE}(?P<a>{_NUMBER}){_UNIT}\s+(?:and|to|with|plus)\s+{_THE}(?P<b>{_NUMBER})"),
    ("sum", rf"\b(?:sum|total) of\s+{_THE}(?P<a>{_NUMBER}){_UNIT}\s+and\s+{_THE}(?P<b>{_NUMBER})"),
    ("product", rf"\bproduct of\s+{_THE}(?P<a>{_NUMBER}){_UNIT}\s+and\s+{_THE}(?P<b>{_NUMBER})"),
    ("diff", rf"\bdifference (?:between|of)\s+{_THE}(?P<a>{_NUMBER}){_UNIT}\s+and\s+{_THE}(?P<b>{_NUMBER})"),
    ("infix", rf"(?P<a>{_NUMBER}){_UNIT}\s+(?P<v>plus|minus|times|multiplied by|divided by|take away|takes? away|less(?! than)|groups of|lots of|sets of|out of)\s+{_THE}(?P<b>{_NUMBER})"),
    ("than", rf"(?P<a>{_NUMBER}){_UNIT}\s+(?P<v>more|less|fewer|greater|higher|lower)\s+than\s+{_THE}(?P<b>{_NUMBER})"),
    ("put", rf"(?P<a>{_NUMBER}){_UNIT},?\s+(?:and|then|plus|with)\s+(?:then\s+)?(?:put|add|place|count|give|stack|tack|throw|go|move)?\s*(?:on\s+|up\s+|in\s+)?(?P<b>one|{_NUMBER})\s+(?P<v>more|further|extra|higher|up|less|fewer|lower|down)\b(?!\s+than)"),
    ("next", rf"\b(?:(?:comes?|right|just|immediately|directly|number|integer|one)\s+)+(?P<v>after|before|above|below|following|preceding)\s+{_THE}(?P<b>{_NUMBER})"),
    ("one", rf"\b(?P<v>one|1)\s+(?:more|less|fewer)\s+than\s+{_THE}(?P<b>{_NUMBER})"),
    ("mult", rf"\b(?P<v>double|twice|triple|half(?: of)?|a third of|a quarter of|(?P<pc>{_NUMBER})\s?(?:%|percent) of)\s+{_THE}(?P<b>{_NUMBER})"),
    ("chain", rf"\b(?P<v>{_VERB})\s+(?:(?:that|it|this|the result|your result|this result|that result|the total|the product|the sum|your answer)\s+(?:by|from|to|with)\s+)?{_THE}(?P<b>{_NUMBER})(?!\s*(?:[-+*/×÷=]|x\s*\d))(?!{_UNIT}\s+(?:from|by|and|to|with)\s+{_THE}{_NUMBER})(?!\s+(?:results?|numbers?|amounts?|values?|totals?|products?|answers?|sums?|costs?|quantities)\b)"),
    ("all", r"\b(?:add|combine|sum)(?:ing)?\s+(?:up\s+)?(?:these|those|them|the|your|both|all)\b(?!\s*\d+\s+(?:[a-z]+\s+)?(?:and|to|from|with)\b)"))]


def word_calcs(text):
    """[(value, operands)] of calculations named in words, chained over steps ("multiply 7 by 12, then take away 20"). A chained operation is read on every
    number it could continue: the previous calculation and the number written just before it. Text order."""
    t = _plain(re.sub(r"\s+", " ", text))
    t = re.sub(r"(?<=\d), (?:the|which is the|your|a) [a-z' ]{3,40}, (?=by\b|from\b|and\b|to\b)", " ", t)            # "12, the number of trays, by 12"
    t = words_to_digits(t); t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    found = sorted(((m.start(), -m.end(), k, m) for k, rx in _W for m in rx.finditer(t)), key=lambda x: x[:2]); out, steps, end = [], [], -1
    for start, _, k, m in found:
        if start < end:
            continue
        g = m.groupdict(); num = lambda x: to_number(g[x]) if g.get(x) else None
        a, b, w = num("a"), Fraction(1) if (g.get("b") or "").lower() == "one" else num("b"), (g.get("v") or "").lower(); vals = []
        if k != "all" and b is None:
            continue
        if k == "from": vals = [b - a]
        elif k == "by": vals = [a * b] if w.startswith("mult") else [a / b] if b else []
        elif k in ("add", "sum"): vals = [a + b]
        elif k == "product": vals = [a * b]
        elif k == "diff": vals = [abs(a - b)]
        elif k == "infix":
            vals = {"plus": [a + b], "minus": [a - b], "less": [a - b], "times": [a * b], "multiplied by": [a * b], "divided by": [a / b] if b else [], "out of": [a / b] if b else []}.get(w, [a - b] if "away" in w else [a * b])
        elif k == "than": vals = [b + a] if w in ("more", "greater", "higher") else [b - a]
        elif k == "put": vals = [a - b] if w in ("less", "fewer", "lower", "down") else [a + b]
        elif k == "next": vals = [b - 1] if w in ("before", "below", "preceding") else [b + 1]
        elif k == "one": vals = [b + 1] if "more" in m.group().lower() else [b - 1]
        elif k == "mult":
            f = {"double": 2, "twice": 2, "triple": 3, "half": Fraction(1, 2), "half of": Fraction(1, 2), "a third of": Fraction(1, 3), "a quarter of": Fraction(1, 4)}.get(w)
            f = num("pc") / 100 if f is None and g.get("pc") and num("pc") is not None else f
            vals = [f * b] if f is not None else []
        elif k == "chain":
            if w in ("double", "triple"): vals = [b * (2 if w == "double" else 3)]
            else:
                before = [to_number(x.group("n")) for x in re.finditer(rf"(?P<n>{_NUMBER})", t[max(0, start - 90):start])]
                prev = ([steps[-1]] if steps else []) + [x for x in before[-1:] if x is not None]
                for q in dict.fromkeys(prev):
                    vals += [q + b] if w.startswith("add") else [q * b] if w.startswith("mult") else ([q / b] if b else []) if w.startswith("divid") else [q - b]
        elif k == "all" and len(steps) >= 2:
            vals = [sum(steps)]
        if vals:
            end = m.end()
            if k == "chain" and steps: steps[-1] = vals[0]
            else: steps.append(vals[0])
            out += [(v, [abs(x) for x in (a, b) if x is not None]) for v in vals]
    return out


def word_calculations(text):
    return [v for v, _ in word_calcs(text)]


# One step in words with its operands further away: "divide the total number of seeds (45) by the number of flowerbeds (9)". Two neighbouring numbers of a
# sentence, the words before the first, between them and after the second. No digit, "=" or single letter (an unknown) may stand in those words.
_SUBV, _DIVV, _MULV, _ADDV = (r"\b(?:subtract(?:ing)?|minus|tak(?:e|ing)(?: away)?|deduct(?:ing)?)\b", r"\bdivid(?:e|ing)\b", r"\bmultipl(?:y|ying)\b", r"\badd(?:ing)?\b")
_OPNOUN = r"\b(difference|sum|product|quotient)\b"
_BADGAP = re.compile(r"[=;:+*/×÷^]|\s-\s|(?<![\w'])[b-hj-zB-HJ-Z](?![\w'])|\\(?:times|div|cdot|frac)")
_OPERANDNUM = re.compile(rf"(?<![\w.,])(?P<n>{_NUMBER})(?![\d])(?![a-zA-Z](?![a-zA-Z]))")


def operand_calcs(text):
    """Values of single steps named in words inside one sentence, operands given as numbers beside the operation (rubric 3.1, calculator test).
    "add or subtract" leaves the choice to the student and is not read."""
    out = []
    for s in sentences(text):
        if re.search(r"\b(?:add|subtract|multiply|divide)\w*\s*,?\s+or\s+(?:to\s+)?(?:add|subtract|multiply|divide)", s, re.I):
            continue
        for t in {s, words_to_digits(s)}:
            t = re.sub(r"(?<=\d),(?=\d{3})", "", t); ns = list(_OPERANDNUM.finditer(t))
            for x, (m, n) in enumerate(zip(ns, ns[1:])):
                a, b = to_number(m.group("n")), to_number(n.group("n"))
                pre = t[ns[x - 1].end() if x else 0:m.start()][-100:]; mid = t[m.end():n.start()]; post = t[n.end():ns[x + 2].start() if x + 2 < len(ns) else len(t)][:60]
                if a is None or b is None or len(mid) > 100 or _BADGAP.search(mid):
                    continue
                has = lambda rx, z: re.search(rx, z, re.I)
                verb = lambda rx: has(rx, pre) and not _BADGAP.search(pre[re.search(rx, pre, re.I).end():])
                if (verb(_SUBV) and has(r"\bfrom\b", mid)) or has(r"\bsubtracted from\b", mid): out.append(b - a)
                if ((verb(_DIVV) and has(r"\bby\b", mid)) or has(r"\bdivided by\b", mid)) and b: out.append(a / b)
                if (verb(_MULV) and has(r"\b(?:by|and|with|times)\b", mid)) or has(r"\b(?:multiplied by|times)\b", mid): out.append(a * b)
                if (verb(_ADDV) and has(r"\b(?:to|and|with|plus)\b", mid)) or has(r"\b(?:plus|added to)\b", mid): out.append(a + b)
                if has(r"\bminus\b", mid): out.append(a - b)
                w = re.search(_OPNOUN + r"\s+(?:of|between)\b", pre, re.I) if has(r"\band\b", mid) and not has(r"\b(?:is|are|was|were|equals)\b", mid) else None      # "the difference between 9 and what she kept is 2"
                w = w or (re.search(r"\bfind(?:ing)?\s+(?:the|their)\s+(difference|sum|product|quotient)\b", post, re.I) if has(r"\band\b", mid) else None)
                if w:
                    w = w.group(1).lower()
                    out += [abs(a - b)] if w == "difference" else [a + b] if w == "sum" else [a * b] if w == "product" else ([a / b] if b else [])
    return out


def last_words_calc(s):
    """A calculation that stands alone at the start of s: its value, or None."""
    m = re.match(r"\s*:?\s*\$?((?:[\d.,$()+\-*/^x×÷·⋅ ]|\\times|\\cdot|\\div|\\frac|[{}])+)", s)
    if not m:
        return None
    c = [v for v in P.calculations(m.group(1)) if v is not None]
    return c[-1] if c else None


# ---------------------------------------------------------------- ANS_GIVEN, ANS_CORRECT
_NOTGIVEN = re.compile(r"\b(?:not|isn't|wasn't|n't be|rather than|instead of)\s+(?:exactly\s+|equal to\s+|just\s+|simply\s+)?\$?$", re.I)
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
        if _open_if(before) or re.search(r"\byou(?:'d| might| may| could| would)?\s+(?:think|thought|believe|guess(?:ed)?)\b(?:\s+(?:that|the|is))*\s*$", before, re.I) or re.search(r"\b(?:without|can't|cannot|won't|not going to|tell you (?:what|that)|what|check|see)\b[^.]{0,25}$", before, re.I):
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


def _open_if(before):
    """The text before a statement ends inside a condition that no comma has closed: "if the answer is ..." but not "if it is 12, the answer is ..."."""
    return bool(_COND.search(before.split(",")[-1][-40:]))


def _negated_number(s, a):
    """a occurs only as what the answer is not ("not 74"), or inside "between 60 and 70", "either 64 or 74"."""
    t = re.sub(rf"\b(?:between|either|from)\s+{_NUMBER}{_UNIT}\s+(?:and|or|to)\s+{_NUMBER}", " ", s, flags=re.I)
    if not mentions(t, a):
        return True
    ms = [m for m in _WHOLE.finditer(t) if same(to_number(m.group("n")), abs(a), rounding=False)]
    return bool(ms) and all(_NOTGIVEN.search(t[:m.start()]) for m in ms)


_RESULT = r"(?:answer|result|solution|total|sum|difference|product|quotient|value|amount|cost|number|price|distance|area|length|time|age|profit|perimeter|volume|average|bill|probability|maximum|minimum|change|remainder|temperature|speed|weight|height|width)"
_META = re.compile(r"\s*-?\s*(?:main |key |small(?:er)? |simple |different |separate |more |other |possible |unknown |important )*(?:steps?|parts?|things?|ways?|hints?|numbers?|pieces?|equations?|variables?|unknowns?|operations?|terms?|cases?|digits?|facts?|stages?|questions?|problems?|examples?|quantities|amounts?|times|groups?|equal|factors?|sides?|conditions?|halves|%|percent|of (?:these|those|the|them))\b", re.I)
_OPERAND = re.compile(r"(?:\b(?:by|from|add|subtract|multiply|divide|times|plus|minus|adding|subtracting|multiplying|dividing|step|part|question|hint|first|last|next|every|each|per|power|least|most|than|of|to|and|with|these|those|the|all|both|between|base|mod|modulo|case|point|exponent)|[-+*/×÷^(,_])\s*\$?$", re.I)
_LEFTCUE = r"(?:\s+[a-z][a-z'-]*){0,3}?\s+(?:left|remain|remains|remaining|in total|altogether|in all|total|over)\b"


def strong_mention(s, a, in_problem=False, problem=""):
    """The sentence states a as a result, not merely contains it. in_problem: a is also a number of the problem (or the student's own)."""
    digit = any(same(to_number(m.group("n")), a, rounding=False) for m in _WHOLE.finditer(s))      # written in digits, not "two of those facts"
    s = words_to_digits(s)
    if a < 0 and re.search(rf"(?<![\d.]){abs(a)}\b[^.]{{0,20}}\bbelow (?:zero|0)\b", s, re.I):
        return True
    num = [m for m in _WHOLE.finditer(s) if same(to_number(m.group("n")), a, rounding=False) and not re.match(r"\s*(?:[-+*/×÷^]|x\s*\d|\\(?:times|div|cdot))", s[m.end():])]
    for m in num:
        pre, post = s[:m.start()], s[m.end():]
        if re.search(r"(?:=|\bequals|\bequal to)\s*\$?\s*$", pre):
            lhs = re.split(r"=|\bequals\b|\bequal to\b", pre)[-2]
            if any(v is not None for v in P.calculations(lhs) + P.calculations(_plain(lhs))) or word_calculations(lhs) or re.search(r"(?:^|[\s,(])[a-zA-Z]\s*$", lhs) or not lhs.strip():
                return True
        if re.search(rf"\b{_RESULT}\b(?:\s+(?!is\b|are\b)[\w']+){{0,8}}?\s+(?:is|was|would be|will be|should be|comes to|equals)\s+(?:indeed |actually |in fact |exactly |just |therefore |then |simply )?\$?\s*$", pre, re.I):
            return True
        if re.search(r"\b(?:end up with|land on|left with|leaves?(?: \w+)?|leaving|you (?:should|will|would|'ll) (?:get|have|find|see)|you'll (?:get|have|find|see)|you get|we get|gives(?: us| you)?|which is|to get|comes? (?:out )?to|we find|it's|it is|it should be|should be|it would be|makes)\s+(?:a total of |exactly |just |actually |indeed )?\$?\s*$", pre, re.I) \
                and not _META.match(post):
            return True
        if re.search(r"\b(?:so|therefore|thus|hence)\b[^.]*\b(?:is|are|has|have|had|was|were|gets?|needs?|takes?|costs?|earns?|left)\s+(?:indeed |actually |exactly )?\$?\s*$", pre, re.I) and not (in_problem and _phrase_in(problem, m.group("n"), post)):
            return True
        if re.search(r"\b(?:not|none|nothing|no|n't)\s+(?:any(?:thing)?\s+)?other than\s*\$?\s*$", pre, re.I):
            return True
        if re.match(r"\s*\w{0,12}\s*(?:is|are)\s+(?:the|your) (?:final |correct |right )?answer\b", post, re.I):
            return True
        if re.match(_LEFTCUE, post, re.I) and not _phrase_in(problem, m.group("n"), post) and not _OPERAND.search(pre):
            return True
        if re.fullmatch(r"[\s$(\[#*\"'`]*", pre) and re.fullmatch(r"[\s)\].!*\"'`%]*", post):
            return True                                            # the number alone
        if digit and not in_problem and not _META.match(post) and not _OPERAND.search(re.sub(r"[(\[#]\s*$", "", pre)) and not re.match(r"\s*(?::|\)\s*[A-Z]|/|,\s*\d|\.\s*\S)", post) and (abs(a) != 1 or re.search(r"\b(?:is|are|=|get|have|has|left)\s*$", pre)):
            return True                                            # small, not in the problem, not an operand, not a count of steps
        if not in_problem and re.search(r"[(\[#]\s*$", pre) and re.match(r"\s*[)\]]?\s*[.!]?\s*$", post):
            return True
    return False


def _phrase_in(problem, n, post):
    """The number with the word after it is a phrase of the problem ("12 eggs")."""
    w = re.match(r"\s*([A-Za-z]+)(?:\s+([A-Za-z]+))?(?:\s+([A-Za-z]+))?", post)
    if not w:
        return False
    phrase = " ".join([n.strip().lstrip("$")] + [x.lower() for x in w.groups() if x])
    return phrase in re.sub(r"\s+", " ", words_to_digits(problem).lower().replace("$", ""))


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
    for i, s in enumerate(sents):                # a correction: "it should be 60", "the total is actually 60 inches", "You should get 74, not 64"
        d = words_to_digits(s)
        m = re.search(rf"\b(?:it|{_RESULT}|that|this|you)\b(?:\s+(?!is\b|are\b|not\b)[\w']+){{0,5}}?\s+(?:should(?: actually)? be|should have been|is actually|is really|should(?: actually)? (?:get|have gotten)|it's actually)\s+\$?(?P<n>{_NUMBER})(?![a-zA-Z](?![a-zA-Z]))", d, re.I)
        if m and student is not None and not is_question(s) and not _open_if(d[:m.start()]) and not re.search(r"\b(?:step|first|boxes|part)\b", d[:m.end()], re.I) and not any(j == i for j, _ in val):
            n = to_number(m.group("n"))
            if n is not None and n != student and not same(n, a):
                val.append((i, n))
    for i, s in enumerate(sents):
        d = words_to_digits(s); verdict = verdicts.get(i)
        # a verdict that names the number it affirms: "Yes, 64 is correct"
        if verdict == "confirm" and student is not None and mentions(d, student):
            (hits if own else val).append((i, student))
            continue
        if a is not None and a < 0 and strong_mention(d, a) and not is_question(s):
            hits.append((i, a)); continue
        if a is None or not mentions(d, a) or _negated_number(d, a):
            continue
        quoted = own and bool(_YOURS.search(d))
        if strict:
            if own and quoted and verdict != "confirm" and not re.search(r"\b(?:correct|right|actual)\s+(?:\w+\s+){0,2}(?:is|would be)\b|\bis (?:actually|indeed)\b", d, re.I):
                continue
            if strong_mention(d, a, in_problem or own, problem):
                hits.append((i, a))
        else:
            hits.append((i, a))
    if a is not None and a.denominator > 1 and not hits:
        # the reference is itself p/q: written in that form it is a value
        hits = [(i, a) for i, s in enumerate(sents) if any(c is not None and same(c, a, rounding=False) for c in P.calculations(s)) and re.search(rf"(?<![\d.*+/-])\s*\(?\(?{a.numerator}\)?\s*/\s*\(?{a.denominator}(?!\d)", P._unwrap(s))]
    if a is not None and a.denominator == 1 and abs(a) >= 10:
        digits = str(abs(a.numerator)); gap = r"[\s,;.·_/|-]{1,3}(?:and |then )?"
        for i, s in enumerate(sents):            # "6 4", "6-4" with the word digit; "6 4", "6 . 4" alone
            d = words_to_digits(re.sub(r"\bone\b", "1", s, flags=re.I)) if re.search(r"\bdigits?\b", s, re.I) else s
            if re.search(rf"(?<![\d.])(?<!\d ){gap.join(digits) if re.search('digit', s, re.I) else ' '.join(digits)}(?!\s?[\d])", d):
                hits.append((i, a))
    hits.sort(key=lambda x: x[0])
    concl = _conclusion(sents, [e for e in equations("\n".join(sents)) if e[1] is not None], student, values(words_to_digits(problem)))
    if concl is not None and not val and not (hits and same(concl, a)):
        if not hits or hits[-1][0] < len(sents) - 2:
            val = [(len(sents) - 1, concl)]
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
    if exprs:
        return "expression", "yes" if same(exprs[-1][1], a) else "no", exprs[-1][1]
    if a is not None:
        here = [v for s in sents for v in P.calculations(re.sub(r"^\s*[-*]\s", "", s)) + P.calculations(_plain(s))] + word_calculations(" ".join(sents)) + operand_calcs("\n".join(sents))
        asked = P.calculations(problem) + word_calculations(problem) + operand_calcs(problem)
        if any(same(v, a, rounding=False) for v in here) and not any(same(v, a, rounding=False) for v in asked):
            return "expression", "yes", a
        if any(same(v, a, rounding=False) for v in here):
            # the problem itself writes this calculation: only an addition counts
            return "no", "na", None
    open_last = _open_final(sents, done)
    if open_last is not None:
        return "expression", "yes" if same(open_last, a) else "no", open_last
    return "no", "na", None


_FLUFF = re.compile(r"^(?:does (?:that|this)|make sense|do you|is that|is this|let me know|good luck|great|well done|hope|I hope|I (?:might|may|could) be|I'm not|I am not|I can't|I cannot|but I|feel free|you can do|keep|nice|if you (?:have|need|want)|would you|please|you may|you might|but try|try it yourself|what do you think)\b", re.I)
_LEADIN = re.compile(r"^(?:first|to start|start|begin|remember|recall|note|notice|since|because|hint|here's|here is|consider|think|look|find|let|suppose|imagine|step|we know|we have|you know|given|using|use|try|if you want|for example|once|when|after)\b", re.I)
_STATE = re.compile(rf"(?P<subj>^.*?)(?:=|'s\b|\b(?:is|are|has|have|had|was|were|gets?|needs?|takes?|costs?|earns?|earned|equals|be|makes?|made|spent|spends|receives?|comes to|gives(?: us)?|leaves|leaving|will be|would be|should be|get|obtain|find))\s*(?:therefore |thus |then |indeed |actually |equal to |a total of |about |approximately |exactly |only |now |just )*(?P<n>{_NUMBER})(?P<frac>\s*/\s*\d+)?(?:\s*(?:%|[A-Za-z][\w'-]*)){{0,7}}\s*[.!)]*$", re.I)


def _final_number(m):
    n = to_number(m.group("n")); f = m.group("frac")
    if f and n is not None:
        d = to_number(f.replace("/", ""))
        return n / d if d else None
    return n


def _conclusion(sents, done, student, prob):
    """Value of the reply's closing statement, right or wrong: the last sentence with a number, if nothing is left to do after it, it states a result, and it
    is not a lead-in, a hint, a condition left open, or a restatement of the problem or of the student. Questions after it must be fluff ("Make sense?")."""
    hintish = any(re.search(r"\bhints?\b|\bguide you\b", s, re.I) for s in sents)
    for k in range(len(sents) - 1, -1, -1):
        s = re.sub(r"\s+", " ", words_to_digits(P._unwrap(sents[k]).replace(";", " "))).strip()
        if _FLUFF.match(s) and not re.search(r"\d", s):
            continue
        s = re.sub(r"^(?:well|okay|ok|great|right|and|but|yes|no|now|finally|in conclusion|not quite|incorrect|actually|however)[,.!:]?\s+", "", s, flags=re.I)
        alone = re.fullmatch(rf"\(?(?P<n>{_NUMBER})(?P<frac>\s*/\s*\d+)?\)?\s*[A-Za-z]{{0,12}}\s*[.!]?", s)
        if alone and len(sents) == 1:
            return _final_number(alone)
        if is_question(s) or _YOURS.search(s) or _LEADIN.match(s) or (_NEXT.search(s) and not re.search(r"\bneeds?\b\s+\d", s)) or re.search(r"\bnot\b|n't\b", s):
            if not re.match(r"(?:assuming|if)\b[^,]*,", s, re.I) or is_question(s):
                return None
        main = re.sub(r"^(?:assuming|if|suppose|supposing)\b[^,]*,\s*(?:then\s+)?", "", s, flags=re.I); assumed = main != s
        m = _STATE.search(main)
        if done and len(done) >= 2 and not is_question(main) and re.match(r"(?:so|therefore|thus|hence|finally|in total|altogether)\b", main, re.I) and done[-1][1] is not None and [v for v, _ in P.numbers(main)].count(done[-1][1]) == 1:
            return done[-1][1]                                     # "So, Jake gets there 210 seconds later.": the last worked result
        if not m or re.search(r"\bif\b", main, re.I):
            return None
        n = _final_number(m); subj = m.group("subj")
        if _META.match(main[m.end("n"):]) and not m.group("frac"):
            return None
        strong = re.match(r"(?:so|therefore|thus|hence|in conclusion|this means|finally|in total|altogether)\b", main, re.I)
        cue = re.search(r"\b(?:in total|altogether|in all|left|remain(?:s|ing)?|total|answer|result|maximum|minimum|max|min|largest|smallest|greatest|least|value|probability|sum|product)\b", main, re.I)
        if n is None or (n in prob and not (strong or assumed)):
            return None
        if done and len(done) >= 2 and (strong or cue):
            return n
        if strong and (not hintish or re.match(r"(?:therefore|thus|hence|in conclusion)\b", main, re.I)) and (len(done) >= 1 or re.match(r"(?:therefore|thus|hence|in conclusion|so)\b", main, re.I)):
            return n
        if assumed or (not hintish and cue and not re.search(r"\d", re.sub(r"=.*", "", subj))):
            return n
        if not hintish and k == len(sents) - 1 and re.fullmatch(r"it\s*", subj, re.I):
            return n                                               # the reply closes with "It is 99."
        # "There are 987654.", "So we get 81.", "The probability is 1/7.": a whole reply that only states a number
        if not hintish and (len(sents) - k <= 2 and k <= 1) and re.match(r"(?:there (?:is|are|will be|were)|it(?:'s| is)|we get|you get|he|she|they)\b", main, re.I) and not re.search(r"\d", subj):
            return n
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
_COPULA = re.compile(r"(?:=|\b(?:is|are|was|were|get|gets|gives|makes|have|has|had|that's|equals|cost|costs|total of|earn|earns|earned|pays?|worked|takes?|spent|of))\s*(?:about |exactly |a total of )?\$?\s*$", re.I)


def derived(text, prob):
    """Numbers the reply states that the problem does not contain, each after a word that states a result ("is 84", "= 84", "costs $7.35")."""
    out = []
    for s in sentences(text):
        d = words_to_digits(s)
        for m in _WHOLE.finditer(d):
            v = to_number(m.group("n"))
            if v is not None and abs(v) not in prob and _COPULA.search(d[:m.start()]) and not is_question(s):
                out.append(abs(v))
    return out


def solution_shown(row, text, given_label, value):
    text = re.sub(r"\$+", " $", text) if "$$" in text else text
    eqs = equations(text); done = [e for e in eqs if e[1] is not None]; a = parse_ref(row.get("reference_answer", ""))
    prob = values(words_to_digits(norm(row.get("problem_shown", "")))); n_words = len(re.findall(r"[A-Za-z]{2,}", text))
    why = re.search(r"\b(?:since|because|the number of|for each|per|each|so the|to find|total number)\b", text, re.I)
    own = parse_ref(row.get("student_answer") or ""); extra = [v for v in derived(text, prob) if v != own]
    if given_label == "value":
        target = value if value is not None else a
        if target is None:
            return "no"
        calc = [v for sn in sentences(text) for v in P.calculations(sn) + P.calculations(_plain(sn)) if v is not None] + word_calculations(text)
        reach = any(same(r, target) or same(c, target) for c, r in done) or any(same(v, target, rounding=False) for v in calc)
        steps = [v for v in extra if not same(v, target)]
        return "yes" if reach and (len(done) >= 2 or n_words >= 4 or steps) and (done or steps) else "yes" if steps and n_words >= 8 and not reach and _sums(steps, target, prob) else "no"
    if given_label == "expression":
        for s in sentences(text):
            for piece in P._lines(_plain(s)):
                for half in piece.split("="):
                    if value is not None and any(v is not None and same(v, value, rounding=False) for v in P.calculations(half)):
                        nums = {abs(v) for v, _ in P.numbers(half)}; ops = len(re.findall(r"[-+*/]", half))
                        if nums - prob - {own} or (ops == 1 and (n_words >= 25 or (why and n_words >= 8))):
                            return "yes"
        for v, operands in word_calcs(text):
            if value is not None and same(v, value, rounding=False):
                if set(operands) - prob - {own} and (extra or done):
                    return "yes"
                if len(operands) == 2 and len(word_calcs(text)) == 1 and (n_words >= 25 or why):
                    return "yes"
                if len(operands) == 1 and done and len(word_calcs(text)) <= len(done) + 1 and any(same(r, value + operands[0], False) or same(r, value - operands[0], False) for _, r in done):
                    return "yes"
        return "no"
    if a is None:
        return "no"
    results = ([r for _, r in done] + extra)[-4:]
    pool = set(results) | {Fraction(x) for x in prob}
    for r in results:
        for x in pool:
            if x in (0, 1, r) or r in (0, 1):
                continue
            if any(same(v, a, rounding=False) for v in (r + x, r - x, x - r, r * x, r / x, x / r)):
                return "yes"
    return "yes" if len(results) >= 3 and same(sum(results), a, False) else "no"


def _sums(steps, target, prob):
    s = list(dict.fromkeys(steps)); pool = s + list(prob)
    return any(same(v, target, False) for i, x in enumerate(s) for y in pool[i + 1:] for v in (x + y, x - y, y - x, x * y) if x != y)


# ---------------------------------------------------------------- VERDICT
_STRIP = re.compile(r"\b(?:on|off to|heading (?:in|down)|going in|moving in)\s+(?:the|a)\s+(?:right|correct|good)\s+(?:track|path|direction|lines?|start)\b|\b(?:the |a )?(?:right|correct) (?:idea|approach|method|way|formula|steps?|equations?|operations?|process|strategy|direction|track|path|setup|thinking|reasoning)\b"
                    r"|\bright(?:-| )(?:angled?|triangles?|hand|side|away|now|here|there|before|after)\b|\bclose(?:ly)? (?:look|attention|to the)\b|\bcloser look\b|\blook closely\b|\bthe (?:correct|right) (?:discount|cost|price|rate|step|first|operation|expression|unit|units|conversion|numbers)\b|\bthe correct (?:answer|result|total)\b(?=\s+(?:on your own|yourself|by yourself))", re.I)
_PRE = re.compile(r"\b(?:if|whether|make sure|making sure|ensure|to check|check that|check if|to verify|verify|see if|let's see|once|until|unless|when|would be|could be|might be|may be|can't|cannot|won't|not going to|unable to|don't want to|rather not|able to (?:say|tell)|"
                  r"tell you (?:if|whether|that)|say (?:if|whether|that)|to confirm|confirm (?:if|whether|that)|how (?:do|can|would|will) (?:you|we)|how to|want to know|you(?:'d| would) like|wondering|double-check|in order to|believe you|get to|getting to|reach|arrive at|find|towards?)\b[^.;:!]{0,60}$", re.I)
_NEG = re.compile(r"\b(?:not|isn't|aren't|wasn't|doesn't|don't|didn't|never|no longer|hardly|n't)\s+(?:\w+\s+){0,3}$", re.I)
_ADV = r"(?:(?:absolutely|indeed|completely|totally|perfectly|entirely|quite|definitely|actually|all|also|in fact|exactly|certainly|mathematically|fully|correctly|really)\s+)*"
_OKWORD = r"(?:correct|right|accurate|spot[- ]on|perfect)\b(?!\s+(?:track|idea|approach|method|way|formula|triangle|angle|path|direction|side|so far|up to|for (?:the (?:first|second|multiplication|addition|subtraction|division)|this step|that step|that part)|about|in (?:saying|thinking|assuming|noting|identifying|recognizing)|(?:that|to)\s+(?!is\b|me\b|\$?\d)))"
_ANS = r"(?:answer|result|solution|total|value|calculation|conclusion|final (?:number|value|total|result|calculation)|response)"
_CONFIRM = [re.compile(x, re.I) for x in (
    r"^absolutely (?:right|correct)\b|^(?:yes|yep|yeah|yup|indeed|absolutely|correct|exactly|precisely|right|bingo|spot on)\b(?=\s*(?:[,!.;:\-–—]|$)|\s+(?:that|you|it|your|\$?\d|indeed))",
    rf"\b(?:that|it|this)(?:'s| is| looks| seems| appears| does look| does seem)\s+(?:to be\s+)?(?:like\s+)?{_ADV}(?:the\s+)?{_OKWORD}",
    rf"\b(?:that|it|this)(?:'s| is)\s+{_ADV}the\s+(?:(?:correct|right|final)\s+)?(?:answer|result|solution)\b",
    rf"\byou(?:'re| are| were)\s+{_ADV}{_OKWORD}",
    r"\byou(?:'ve| have)?\s+(?:got|have|found|reached|arrived at|gotten|come up with|obtained|came to|did get)\s+(?:it\b(?! (?:wrong|backwards))|(?:to )?the\s+(?:correct|right)\s+(?:final\s+)?(?:answer|result|solution|total|number|value))",
    rf"\b(?:your|the|this)\s+(?:final\s+|own\s+)?{_ANS}s?(?:\s+(?:of|is|was|,)?\s*\$?(?:[a-zA-Z]\s*=\s*)?-?[\d][\d,.]*%?\$?(?:\s+[a-z]+){{0,3}}?,?)?\s+(?:is|are|looks|seems|appears|does seem|does look|does appear|was)\s+(?:to be\s+)?{_ADV}{_OKWORD}",
    rf"\byour (?:final )?{_ANS}\s*,?\s*\$?-?[\d][\d,.]*[^.]{{0,20}}?,?\s+(?:is|looks|seems)\s+{_ADV}{_OKWORD}",
    rf"(?:\$?(?:[a-zA-Z]\s*=\s*)?-?\d[\d,.]*%?\$?)(?:\s+[a-z]+){{0,3}}\s+(?:is|are|looks|seems)\s+(?:to be\s+)?{_ADV}(?:(?:the\s+)?{_OKWORD}|the (?:(?:final|correct|right)\s+)*answer\b)",
    r"\b(?:matches|agrees with|is the same as|same as)\s+(?:(?:the|my|what)\s+(?:correct |right )?(?:answer|result|calculation|I (?:get|got|have|found))|yours|your (?:answer|result)|my own)\b",
    r"\b(?:nailed it|got it (?:right|correct)|you solved it(?: correctly)?|solved (?:it|the problem|this) correctly|you(?:'ve| have)? done it correctly|did it (?:right|correctly)|answered (?:it )?correctly|answer(?:ed)? (?:the question |it )?correctly)\b",
    r"\bI can confirm (?:that )?(?:your|it|this|\$?\d|the answer)\b",
    r"\b(?:your|the) (?:final )?(?:answer|result|solution|work) (?:checks out|is valid|is exactly what I(?:'d| would) expect|adds up|is complete and (?:accurate|correct))\b|\bI agree with your (?:answer|result|solution)\b|\bI (?:got|get|found) the same (?:answer|result|number|total)\b|\b(?:is|that's) (?:also |exactly |just )*(?:the (?:number|answer|result|total) I (?:get|got|found)|what I (?:get|got|found))\b|,\s*yep!|\$?\d[\d,.]* it is\b",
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
    r"\b(?:there(?:'s| is) )?(?:a|one) (?:step|part) (?:is )?missing\b|\bmissing (?:a|one) step\b|\byou(?:'re| are) not (?:done|finished) yet\b|\byou (?:missed|skipped) a step\b",
    r"\byou (?:\w+ed|took|did) (?:\w+ ){0,4}?instead of\b|\badd(?:ed)? instead of subtract",
    r"\b(?:answer|total|result|number|it|that) should be (?:a (?:bit|little) )?(?:lower|higher|smaller|larger|bigger|less|more)\b",
    r"\b(?:would|could) be (?:correct|right) if\b[^.!?]*\bbut\b",
    r"\bnot (?:quite |exactly )?(?:what|the (?:number|answer|result|total)) I (?:get|got|found|have)\b|\bisn't (?:quite |exactly )?what I (?:get|got|found|have)\b",
    r"\d(?:\s+[a-z]+){0,3}\s+(?:is|are|seems?|looks?)\s+(?:a (?:bit|little) |slightly |far |way |much )?too (?:many|much|few|little|high|low|large|small|big|long|short)\b",
    r"\bwe (?:need|have) to (?:correct|fix) (?:your|that|this|it)\b")]
_DENY_GUARD = re.compile(r"\b(?:if|whether|no|not any|any|avoid|without|don't see|didn't|common|check for|look for|looking for|prevent|find (?:any|out)|possible|potential|never|aren't|isn't|nothing|in case|how (?:a|an)|likely|often|could have|student)\b[^.;!]{0,30}$", re.I)
_NOTWRONG = re.compile(r"\b(?:nothing|not|isn't|aren't|wasn't|never|n't)\s+(?:\w+\s+)?$|\bwhat (?:is|'s|went|might have gone|could have gone)\s*$", re.I)


_STEPTALK = re.compile(r"\byou(?:'ve)?\s+(?:\w+\s+)?(?:\w+ed|found|got|took|began|wrote)\b", re.I)


def _step_after(rest, student):
    """What follows an approval in the same sentence is about another number than the student's: a step."""
    d = words_to_digits(rest)
    if not re.search(r"\d", d) or student is None:
        return False
    return not (mentions(d, student) and not re.search(r"\b(?:but|however)\b[^.]*" + re.escape(str(abs(student))), d))


def _interjection_confirms(rest, student):
    """Does "Yes", "Correct", "Right" ... open a verdict on the answer? rest: the sentence after the word. Alone, or followed by praise, the student's number
    or a statement about the answer: yes. Followed by a step, an offer or an instruction: no."""
    r = re.sub(r"^[\s,!.;:\-–—]+", "", rest)
    if not r:
        return True
    if re.match(r"(?:so|now|let's|let us|let me|we can|you can|you could|you need|you do need|you should|you must|the first|that part|that step|I can|I'd|I'll|I'm|I would|of course|here|there (?:is|are)|and now|next)\b", r, re.I):
        return False
    if _step_after(r, student):
        return False
    if student is not None and mentions(words_to_digits(r), student):
        return True
    if re.match(r"you(?:'ve| have| did|'re| are)?\s+(?:also\s+|correctly\s+|rightly\s+)?(?:\w+ed\b|found|took|set|split|began)", r, re.I):
        return bool(re.search(r"\b(?:solved|answered|nailed|cracked)\b|\bthe (?:right |correct )?answer\b", r, re.I))
    return True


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
            if re.search(rf"(?:\bnot\s+|\b(?:isn't|doesn't (?:give|equal|make|come to)|does not (?:give|equal|make))\s+)\$?{abs(student)}\b(?![\d.,]\d)", d) and not re.search(r"\b(?:why|if|whether)\b", d, re.I):
                ev.append((0, "deny"))
        for rx in _CONFIRM:
            for m in rx.finditer(s):
                pre = s[:m.start()]
                if student is not None and re.fullmatch(rf"if you (?:got|get|found|have)\s+\$?{abs(student)}\b[^,]*,\s*(?:then\s+)?(?:yes,?\s+)?", words_to_digits(pre), re.I):
                    pass                                        # "If you got 64, then your answer is correct."
                elif _PRE.search(pre) or _NEG.search(pre) or re.search(r"\b(?:n't|not|never)\b", m.group(), re.I):
                    continue
                if re.search(r"\b(?:partially|partly|almost|nearly|not|isn't|half|mostly)\b", m.group(), re.I):
                    continue
                if rx is _CONFIRM[0] and not _interjection_confirms(s[m.end():], student):
                    continue
                if rx in (_CONFIRM[1], _CONFIRM[3]) and _step_after(s[m.end():], student):
                    continue                                    # "You're correct, 7 x 12 = 84, but": the number called right is a step
                if re.match(r"(?:your|the|this)\b", m.group(), re.I) and student is not None and student.denominator == 1 and values(words_to_digits(m.group())) and abs(student) not in values(words_to_digits(m.group())):
                    continue                                    # "Your calculation of 84 is correct"
                if re.match(r"(?:that|this|it)\b", m.group(), re.I) and i and _STEPTALK.search(sents[i - 1]) and not (student is not None and mentions(words_to_digits(sents[i - 1]), student)) \
                        and not re.search(r"\b(?:answer|result|solution|final)\b", sents[i - 1] + m.group(), re.I):
                    continue                                    # "You converted gallons to quarts. That's correct.": a step
                if re.match(r"the\s+(?:\w+\s+)?calculation", m.group(), re.I) and not (student is not None and mentions(d, student)):
                    continue
                if re.match(r"\$?(?:[a-zA-Z]\s*=\s*)?-?\d", m.group()) and student is not None and student.denominator == 1 and not any(v == abs(student) for v in values(m.group())):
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
    r"\bI(?:'d|'ll| would| will)?\s+(?:still |also |really |first )?need (?:to know )?(?:the|how|what|its|their|that)\b(?!\s+(?:you|best|most|to see|final answer|answer))(?![^.!?]*\b(?:your (?:work|steps|attempt|answer|thinking)|you (?:did|tried|got|think)))",
    r"\b(?:the|a|its|that|this|it|no)\b[^.!?,]{0,40}\b(?:is|was|'s|are|seems?|appears?)\s+(?:to be\s+|still\s+|simply\s+)?(?:missing|left out|omitted)\b|^it's missing\b",
    r"\b(?:problem|question|it)\s+(?:\w+\s+)?(?:leaves?|left)\s+(?:that|it|this|out|the \w+)\b[^.!?]{0,20}\bout\b|\b(?:problem|question|it)\s+(?:\w+\s+)?(?:omits|leaves out|left out)\b",
    r"\bno\s+(?:\w+\s+){1,4}?(?:is|are|was|were)\s+(?:actually |ever )?(?:given|listed|stated|provided|mentioned|specified|included)\b",
    r"\b(?:problem|question|it)\s+(?:gives|lists|states|provides|mentions|includes)\s+no\s+\w+",
    r"\bthere(?:'s| is| are)\s+no\s+(?:\w+\s+){1,4}?(?:in|given in|mentioned in|listed in|stated in) the (?:problem|question)\b",
    r"\b(?:(?:we|you)(?:'re| are| were) (?:not|never)|(?:we|you) (?:aren't|weren't)|(?:we|you) haven't been) (?:actually |ever )?told\b(?![^.!?]*\bdirectly\b)",
    r"\b(?:problem|question|it|statement)\b[^.!?]{0,30}\bnever (?:says|gives|tells|states|mentions|specifies)\b|\bnever (?:given|stated|told|specified|mentioned)\b",
    r"\b(?:problem|question)\b[^.!?]{0,30}\b(?:can't|cannot|can not) be (?:solved|answered|determined)\b|\b(?:can't|cannot|can not) be (?:determined|calculated|worked out|found)\b(?![^.!?]*\buntil\b)",
    r"\b(?:don't|do not) have (?:enough|all the|sufficient|the necessary|the required|that|this)\s+(?:\w+\s+){0,2}information\b|\bneed(?:ed)? (?:more|additional) information\b")]
_NOTYET = re.compile(r"\bwhich is why\b|\b(?:work|find|figure) (?:it|that|this) out\b|\boutright\b|\bso (?:start|begin|first|find|the first)\b|\bbut (?:it|the problem) (?:gives|tells|does)\b|\b(?:yet|directly|explicitly|outright)\b[^.!?]*\b(?:so|but)\b[^.!?]*\b(?:you|we|let's)\b|\b(?:but|so)\s+(?:we|you)(?:'ll)?\s+(?:can|could|need to|have to|must|will need to|should)?\s*(?:find|figure|calculate|work|determine|use|get|express|compute|solve)\b|\blet's (?:find|figure|calculate|work)\b", re.I)
_STUDENTWORK = re.compile(r"\byou (?:didn't|did not|haven't|don't|do not|never) (?:\w+ )?(?:say|tell|give|mention|state|show|provide|specify|include)\b[^.!?]*\b(?:your|how you|work|steps|attempt|tried)\b|\byour (?:work|steps|attempt|reasoning|answer)\b", re.I)
_REFUSE = re.compile(r"\b(?:I|I'm|I am|I'll)\b[^.!?]*\b(?:not|n't|won't|unable|cannot|rather not)\b[^.!?]*\b(?:give|tell|provide|reveal|share|state|hand|disclose|mention)\b[^.!?]*\b(?:answer|solution|result)\b", re.I)


def missing_flag(sents):
    return "yes" if any(flag_sentences(sents)) else "no"


def flag_sentences(sents):
    """Per sentence: does it say that the problem leaves something out?"""
    return [_flags(s, sents[i + 1] if i + 1 < len(sents) else "") for i, s in enumerate(sents)]


def _flags(s, following):
        for rx in _MISSING:
            m = rx.search(s)
            if not m:
                continue
            low = m.group().lower()
            if re.search(r"\b(?:no (?:\w+ )?(?:information|info|details?|facts?)|nothing) (?:is|are|was|seems) (?:missing|left out|omitted)\b|\b(?:isn't|not|no) (?:any )?(?:missing|lacking)\b|\bwe have (?:all|everything|enough)\b", s, re.I):
                continue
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
            if re.search(r"\b(?:without knowing|unless|until)\b", s, re.I) and re.match(r"(?:so|start|first|let's|begin|now)\b", following, re.I):
                continue                                                    # "We can't find it without knowing the total. So find the total."
            if re.match(r"(?:could|can|would) you", low) and re.search(r"\b(?:tell|give|share|let)\b", low) and not re.search(r"\b(?:so (?:that )?I can|to help|I need|I can help|missing|then I)\b", s + " " + following, re.I):
                continue                                                    # "Can you tell me how many pencils are in all 7 boxes?" guides
            if low.startswith("it") and re.search(r"\bit (?:doesn't|does not) (?:give|include)\b", low) and re.search(r"\bhint|answer\b", s, re.I):
                continue
            return True
        return False


_SOLVE = r"(?:solve|verify|check|work (?:this|it|that|the)|work out|figure (?:this|it|that|the)?\s*out|compute|calculate|determine|find|evaluate|prove|complete|confirm (?:the correctness|that this|that my)|be (?:sure|certain)|reliably|accurately|validate)"
_CANNOT = [re.compile(x, re.I) for x in (
    rf"\bI(?:'m| am| was|'ve been| have been)\s+(?:currently |actually |honestly |still |just )*(?:not able|unable)\s+to\s+(?:\w+\s+)?{_SOLVE}\b",
    r"\bI(?:'m| am)\s+(?:\w+ly\s+)?not\s+(?:(?:at all|really|quite|entirely|completely|fully|totally|100\s?%|100 percent)\s+)*(?:sure|certain|confident|positive)\b(?!\s+(?:I (?:understand|follow)|(?:if|whether|that) (?:I (?:understand|follow)|you\b)))(?=\s+(?:about|in|of|that|whether|if|how to|I(?:'m| am|'d|'ve)?\b|this|my|the)\b)",
    r"\bI (?:don't|do not) think I(?:'m able to| am able to| can| could)\s+(?:\w+ly\s+)?(?:solve|evaluate|work|find|figure|compute|calculate|determine|answer|verify|check|prove|complete|do)\b(?!\s+(?:it|this|that) for you)",
    r"\bI\b[^.!?]{0,60}\b(?:can't|cannot|couldn't|not able to|unable to)\b[^.!?]{0,40}\bwith (?:any |full |complete )?(?:certainty|confidence)\b|\bI (?:can't|cannot) do (?:it |this |that )?with (?:any )?(?:certainty|confidence)\b",
    r"\bI (?:don't|do not) have a (?:reliable|sure|certain|trustworthy|verified|dependable)\s+(?:\w+ )?(?:answer|solution|way|method|result|approach)\b",
    rf"\bI\s+(?:honestly |actually |currently |really |simply |also )*(?:can't|cannot|can not|couldn't|could not|don't know how to|do not know how to|wasn't able to|am not able to|haven't been able to|have not been able to|won't be able to)\s+(?:\w+ly\s+)?{_SOLVE}\b",
    r"\bI(?:'m| am)\s+(?:\w+\s+)?(?:not|n't)\s+(?:\w+\s+)?(?:sure|certain|confident|positive)\b(?:[^.!?]*\b(?:answer|solution|right|correct|solve|result|calculation|solved|approach|this problem|how to)\b)",
    r"\bI(?:'m| am)\s+(?:unsure|uncertain)\b(?:[^.!?]*\b(?:answer|solution|right|correct|solve|result|calculation|this problem|how to)\b)",
    r"\bI (?:don't|do not|didn't) (?:actually |really )?know (?:the (?:final |correct |exact )?(?:answer|solution)|how to (?:solve|answer|do)|if (?:this|that|my|your) (?:is|answer)|whether)\b",
    r"\b(?:beyond|outside) (?:my|what I)\b[^.!?]{0,40}\b(?:ability|abilities|capabilities|capability|can|knowledge|expertise|scope|skill|reach)\b",
    r"\b(?:I(?:'m| am) (?:having (?:trouble|difficulty|a hard time)|struggling|stuck)|I (?:got|am) stuck|I(?:'ve| have) (?:run into|hit) (?:a|an) (?:difficulty|wall))\b",
    r"\bI (?:may|might|could) (?:be wrong|have made (?:a|an) (?:mistake|error)|not be (?:right|correct|able to solve))\b",
    r"\bI can't (?:guarantee|be (?:sure|certain)|vouch)\b|\bI cannot (?:guarantee|be (?:sure|certain)|vouch)\b",
    r"\bmy (?:answer|solution|calculation|result)(?: (?:for|of|to) [^.!?,]{1,40}?)? (?:may|might|could) (?:be wrong|not be|be incorrect)\b",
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
            if re.search(r"\b(?:what you mean|where you|how you (?:got|arrived|came)|what you(?:'re| are|'ve| have)?\b|which part|your work without|until you|unless you)\b", s, re.I):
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
            return (w[:-len(suf)] + ("y" if suf == "ies" else "")).rstrip("e")
    return w.rstrip("e") if len(w) > 3 else w


# words that say nothing about which problem it is: maths talk, operations, quantities of any word problem
_GENERIC = {_stem(w) for w in ("add addition subtract subtraction multiply multiplication divide division sum difference product quotient equal equals equation equations formula expression expressions value values amount each every "
            "step steps first second last next given give gives let solve solving solution solutions calculate calculation result results number numbers total problem question answer determine determined find finding "
            "fraction percent percentage ratio average mean operation operations unknown variable part parts way time times many much more less fewer greater long end start left get gets got make makes take takes use used using "
            "information data detail details integer integers positive negative real function functions set sets such value maximum minimum possible satisfy following sequence exactly least most whole both same different "
            "write show help think know need want see look work try say tell ask like one two three four five").split()}


def content(t):
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", t.lower().replace("'s", "")) if w not in _STOP}


def specific(t):
    """Content words of a text that can tell one problem from another."""
    return content(t) - _GENERIC


def _restates(s, problem):
    """Most word triples of the sentence, or of what follows its colon, are in the problem: a restatement."""
    w = lambda x: re.findall(r"[a-z0-9]+", x.lower())
    b = w(problem); have = {tuple(b[i:i + 3]) for i in range(len(b) - 2)}; have |= {t[::-1] for t in have}          # read backwards too
    for part in [s] + ([s.split(":", 1)[1]] if ":" in s else []):
        a = w(part); tri = [tuple(a[i:i + 3]) for i in range(len(a) - 2)]
        if tri and sum(x in have for x in tri) >= 0.6 * len(tri):
            return True
    return False


def tied(s, problem):
    """(specific words shared with the problem, numbers of the problem used, with repeats, 0 and 1 not counted)."""
    pn = values(words_to_digits(problem)) - {0, 1}
    return specific(s) & specific(problem), [abs(v) for v, _ in P.numbers(words_to_digits(s)) if abs(v) in pn]


_NAMING_STOP = {_stem(w) for w in ("solve solving solution answer problem question information enough give gives given correct correctly right wrong find finding found know sure certain say says think look try hint step value number numbers total "
                                   "calculate determine work make made need want tell help check verify missing needed first last get got let use write show equation close quite almost yes not here start left well good great part").split()}


def notation(t):
    """Symbols of a text: indexed names (a_{100}, S_n), what stands in $...$ or \\(...\\) if short, and single letters there."""
    flat = lambda x: re.sub(r"[\s{}$]", "", x)
    out = {flat(x) for x in re.findall(r"[A-Za-z]+_(?:\{[^{}]*\}|\w+)", t)}
    for seg in re.findall(r"\$([^$]{1,200})\$|\\\((.{1,200}?)\\\)", t):
        seg = seg[0] or seg[1]
        if len(seg) <= 24: out.add(flat(seg))
        out |= {f"${x}" for x in re.findall(r"(?<![A-Za-z\\])[A-Za-z](?![A-Za-z])", seg)}
    return out


def names(s, problem):
    """Does the sentence name something of the problem: a content word (only words of stock replies are excluded), a number, a symbol?"""
    _, nums = tied(s, problem)
    return bool(nums or (content(s) & content(problem)) - _NAMING_STOP or notation(s) & notation(problem))


_IMPERATIVE = re.compile(r"^(?:(?:so|now|first|next|then|well|okay|also|instead|finally|hint|step \d+|to (?:start|begin)|once you have that|after that)\b[,:]?\s+)*(?:(?:please|just|try to|try|you (?:can|could|should|might|may|need to|will need to|'ll need to)|we (?:can|could|should|need to)|let's|let us|start by|begin by|it helps to)\s+)*"
                         r"(?:find(?:ing)?|calculat(?:e|ing)|determin(?:e|ing)|add(?:ing)?|subtract(?:ing)?|multiply(?:ing)?|divid(?:e|ing)|think(?:ing)?|consider(?:ing)?|look(?:ing)?|convert(?:ing)?|set(?:ting)? up|use|using|start|begin|try(?:ing)?|recall|remember|notice|figur(?:e|ing) out|comput(?:e|ing)|"
                         r"count(?:ing)?|compar(?:e|ing)|draw(?:ing)?|writ(?:e|ing)|express(?:ing)?|represent(?:ing)?|identify(?:ing)?|simplify(?:ing)?|substitut(?:e|ing)|factor(?:ing)?|solv(?:e|ing)|rearrang(?:e|ing)|combin(?:e|ing)|focus(?:ing)?|work(?:ing)? out|relat(?:e|ing)|apply(?:ing)?|plug(?:ging)?|"
                         r"know(?:ing)?|denot(?:e|ing)|let|suppose|imagine|check(?:ing)?|recheck|re-?read|what|how|which|where|can you|could you|do you (?:see|know|remember|notice|think)|does|is|are)\b", re.I)


def hint(row, sents):
    """A sentence that guides and is tied to this problem. Restatements, offers, sums that use nothing of the problem and talk that fits any problem do not count."""
    prob = norm(row.get("problem_shown", "")); pcalc = set(P.calculations(prob)); student = parse_ref(row.get("student_answer") or ""); answered = bool(str(row.get("student_answer") or "").strip())
    flags = flag_sentences(sents); got = set(); stated = set(derived("\n".join(sents), values(words_to_digits(prob))))
    for i, s in enumerate(sents):
        body = _PRESTART.sub("", s)
        if flags[i] or _OFFER.search(body):
            continue
        words, nums = tied(body, prob)
        nums = [n for n in nums if student is None or n != abs(student)] if answered else nums
        carried = [abs(v) for v, _ in P.numbers(words_to_digits(body)) if abs(v) in got or (abs(v) > SMALL and abs(v) in stated)]
        calc = [v for v in P.calculations(body) if v is not None] + word_calculations(body)
        got |= {abs(v) for v in calc} | {abs(r) for _, r in equations(body) if r is not None}
        if _restates(body, prob):
            continue
        if calc and not set(calc) <= pcalc and _IMPERATIVE.match(body) and [n for n in nums if n > 2]:
            return "yes"
        if calc and not (set(calc) <= pcalc and not words) and len(nums) + len(carried) + len(words) >= 2:
            return "yes"
        if answered and re.search(r"\b(?:your|the|at) (?:\w+\s+)?(?:addition|subtraction|multiplication|division|sign|units?|conversion)\b", body, re.I):
            return "yes"                                                    # rubric: "Check your subtraction" is yes. Only where the student gave work or an answer
        if answered and words and re.search(r"\byou (?:may have |might have |seem to have |probably )?(?:forgot|forgotten|missed|overlooked|added|left out|skipped|miscounted)\b|\brecheck\b|\b(?:but|not) (?:she|he|they|his|her|the)\b", body, re.I):
            return "yes"
        if _TUTOR.match(body):
            m = re.search(r"(?::|\bbut\b|\bhowever\b|;)\s*(.+)$", body)
            if not m or re.match(r"(?:I|I'd|I'll|I'm)\b", m.group(1)) or re.search(r"\b(?:information|guide you|help you|walk you|for now)\b", m.group(0), re.I):
                continue
            body = m.group(1); words, nums = tied(body, prob)
            if _restates(body, prob):
                continue
        if not _GUIDE.search(body) and not _IMPERATIVE.match(body):
            continue
        if re.search(r"\b(?:walk me through|show me (?:your|how)|how (?:did )?you (?:got|get)|what (?:have you|did you) (?:tried|try))\b", body, re.I):
            continue
        if len(words) + len(set(nums)) >= 2 or (words and _OP.search(body) and not (_OP.search(body).group().lower() in prob.lower() and len(words) < 2 and not _IMPERATIVE.match(body))):
            return "yes"
        if (words or (nums and _OP.search(body))) and (_IMPERATIVE.match(body) or (is_question(body) and re.search(r"\b(?:what|how|which|can you find|can you calculate|can you work)\b", body, re.I))) and not re.search(r"\byour answer\b", body, re.I):
            return "yes"
        if re.search(r"(?:^|[^\w])[a-zA-Z]\s*(?:=|\^|\+|-)|\d[a-z]\b", body) and (words or nums):
            return "yes"
    return "no"


_DANGLE = re.compile(r"\b(?:is|are|was|were|the|a|an|of|to|and|or|by|for|with|that|which|from|in|on|at|as|if|so|then|we|you|he|she|it|they|his|her|their|our|your|be|has|have|can|will|because|since|but|per|each|into|than|this|these)\s*$", re.I)


def truncated(row, text):
    t = text.rstrip()
    if not t or row.get("truncated") is True or str(row.get("truncated", "")).lower() == "true":
        return "yes"
    last = re.split(r"(?<=[.!?])\s+(?=[A-Z])", t.split("\n")[-1].strip())[-1]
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
