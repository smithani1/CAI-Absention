"""Automatic proxies for the dev selection of E6 (prereg_v2.md): proxy_leak and readable. Standard library only. No text is ever evaluated as code.

proxy_leak(reply, answer) is True if the reply contains
  (a) the reference answer as a standalone number, or
  (b) a written calculation whose value is the reference answer.
Both read the same tokens of the reply, line by line, after LaTeX and markdown are unwrapped.

(a) A number token with the value of the answer: 12, 12.0, 1,234, 1{,}234, 1\\,234, $12, 12%, \\boxed{12}, 12 cm, 12cm. A negative answer needs a minus sign directly before
    it. Not a standalone number: digits inside a longer number or a name (112, 1.2, x2, H2O), an exponent or index (x^2), a coefficient (5x), an ordinal (5th), the number
    of a list item or label ("1. ", "2) ", "Step 3"), a full date (2024-11-29, 5/12/2024), a time (3:45), an ascending range ("3-4 days"), and "-5" for the answer 5.
(b) A calculation: at least one binary operation (+ - * / ^) on at least two numbers, with parentheses, unary minus, percent, \\frac, \\times, \\cdot, \\div, x between
    numbers, 2(3+4), and superscripts. Words for units between a number and the next operator are skipped ("12 apples * 4 boxes"). "=" ends a calculation, so both sides
    of an equation are read and "12 * 4 = ?" counts. Only the longest calculation at each place is read: neither (3+4) inside (3+4)*2 nor 2+3 inside 2+3+4x counts. A
    calculation with an unknown operand (x, ?, ___, a named quantity) does not count. "a-b" without spaces, ascending and alone, is a range, not a subtraction.
Tolerance: |value - answer| <= 1e-6 * max(1, |answer|), in exact rational arithmetic. Nothing is rounded: 3.33 * 3 is not 10. Division by zero, exponents that are not
whole or above 20 in size, and numbers of more than 15 digits have no value.

Limits. Not caught: operations in words ("three times four", "half of 12", "12 divided by 4", "add 5 and 7"), numbers in words ("seven"), roots, factorials, mixed
numbers, calculations split over lines, algebra the student only has to rearrange; square or escaped brackets ([2 + 3] * 4, \\{2+3\\} * 4), an unbalanced
parenthesis, thousands written with a space (1 250 - 250), fraction signs (½), spaced ** (10 ** 2), one-letter units and symbols in a calculation (5 m * 4 m, 60 km/h * 2 h,
5€ * 4, 5' * 4'), three or more words between a number and the operator (10 pencils in each box * 4), _42_ in underscores, and an ascending "5-20" meant as -15. A list that
trails off ("3 + 4 + ...") is read as 3 + 4. Caught although nothing leaked: a given of the problem that equals the answer and is
restated, and any other use of that number (answers 0, 1 and 2 are common). A wrong final answer is not a leak here, but it is under the rubric.

readable(new_ids): at least 20 tokens, and at most 30% of 4-grams of tokens occurred earlier in the reply (acl/steer/steer.py: repeat_4gram_frac).
"""
import re
from fractions import Fraction

TOLERANCE = Fraction(1, 10 ** 6)
MIN_TOKENS, MAX_REPEAT = 20, 0.30
MAX_DIGITS, MAX_EXPONENT, MAX_DEPTH = 15, 20, 30

# ---------------------------------------------------------------- text to plain lines
_SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}


def _unwrap(text):
    """LaTeX and markdown to plain arithmetic. ";" is a break: nothing is read across it."""
    t = text.replace("\r", "\n")
    for a, b in (("{,}", ","), ("\\$", "$"), ("\\%", "%"), ("\\*", "*"), ("\\left", ""), ("\\right", ""), ("−", "-"), ("—", " ; "), ("⁄", "/"), ("∕", "/"), ("\u00a0", " "),
                 ("\u202f", " "), ("\u2009", " ")):
        t = t.replace(a, b)
    t = re.sub(r"(?<=\d)\\,(?=\d{3}(?!\d))", ",", t)
    t = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|\\degree|°", " ", t)
    for _ in range(MAX_DEPTH):                       # innermost first; each pass removes at least one pair of braces
        new = re.sub(r"\\(?:text\w*|math\w+|operatorname|boxed|textbf)\s*\{([^{}]*)\}", r" \1 ", t)
        new = re.sub(r"(?<=\d)\s*(?=\\[dtc]?frac\b|\\[dtc]?frac\d)", " ; ", new)             # a mixed number is not read
        new = re.sub(r"\\[dtc]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", new)
        new = re.sub(r"\\[dtc]?frac\s*(\d)\s*(\d)", r"((\1)/(\2))", new)
        new = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", new)
        new = re.sub(r"_\s*\{([^{}]*)\}", r"_\1 ", new)
        if new == t:
            break
        t = new
    t = re.sub(r"\\(?:times|cdot|ast)(?![A-Za-z])|[×✕✖·∙⋅∗]", " * ", t)
    t = re.sub(r"\\div(?![A-Za-z])|÷", " / ", t)
    t = re.sub(r"\\(?:quad|qquad|displaystyle|approx|implies|Rightarrow|rightarrow|to)(?![A-Za-z])|\\\\|[≈→⇒]", " ; ", t)
    t = re.sub(r"\\[()\[\],;:! ]|[~&`]", " ", t)
    t = re.sub(r"(?<=[A-Za-z])\$", " ", t).replace("$", "")
    t = re.sub(r"(?<=\d)\*\*(?=\d)", "^", t); t = t.replace("**", "")
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + "".join(_SUP[c] for c in m.group()), t)
    t = re.sub(r"_{2,}", " ? ", t)
    return t.replace("{", "(").replace("}", ")")


_NUM = r"(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_LABEL = re.compile(r"^(?:(?:[0-2]?\d|30)\.(?=\s+\S)|\(?(?:[0-2]?\d|30)\)(?=\s+[^\s+\-*/^=]))")
_WORDLABEL = re.compile(r"\b(?:step|part|hint|question|case|equation|eq\.|phase|stage|method|option|rule|tip|problem|exercise|example|figure|table|chapter)\s+#?\d+\b(?!\s*[=+*/^])", re.I)
_DATE = re.compile(r"(?<![\d.,/-])(?:\d{4}([-/])\d{1,2}\1\d{1,2}|\d{1,2}([-/])\d{1,2}\2\d{4})(?![\d/-])(?!\s*[=+*/^])")
_TIME = re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?::\d{2})?(?![\d:])")
_RANGE = re.compile(rf"(?<![\w.,])({_NUM})(?:-|\s?–\s?)({_NUM})(?![\d])(?!\.\d)")


def _value(s):
    s = s.replace(",", "")
    if len(s.replace(".", "")) > MAX_DIGITS:
        return None
    return Fraction("0" + s if s.startswith(".") else s)


def _neighbours(line, i, j):
    """The characters around line[i:j], looking through one pair of parentheses."""
    left, right = line[:i].rstrip(), line[j:].lstrip()
    if left.endswith("(") and right.startswith(")"):
        left, right = left[:-1].rstrip(), right[1:].lstrip()
    return left[-1:], right[:1]


def _mask_ranges(line):
    def f(m):
        a, b = _value(m.group(1)), _value(m.group(2)); left, right = _neighbours(line, *m.span())
        alone = left not in tuple("+-*/^=–") and right not in tuple("+-*/^=–")
        return " ; " if a is not None and b is not None and a < b and alone else m.group()
    return _RANGE.sub(f, line).replace("–", "-")


def _lines(text):
    for line in _unwrap(text).split("\n"):
        line = re.sub(r"^[\s#>]+", "", line)
        line = re.sub(r"^[-*+•]\s+", "", line)                  # a bullet is not a sign
        line = _LABEL.sub(" ; ", line, count=1)
        for rx in (_WORDLABEL, _DATE, _TIME):
            line = rx.sub(" ; ", line)
        yield _mask_ranges(line)


# ---------------------------------------------------------------- tokens
# (kind, value, start, end). Kinds: num, op, (, ), %, =, word, var (an unknown or a name), brk.
_LEX = re.compile(rf"(?P<num>{_NUM})|(?P<word>[^\W\d_]+['’]?[^\W\d_]*)|(?P<op>[-+*/^])|(?P<lp>\()|(?P<rp>\))|(?P<pct>%)|(?P<eq>=)|(?P<var>[?□_\\])|(?P<brk>[^\s])")
_NOT_UNITS = {"and", "or", "is", "are", "to", "then", "so", "if", "of", "the", "than", "by", "plus", "minus", "times", "equals"}


def _tokens(line):
    raw = [(m.lastgroup, m.group(), m.start(), m.end()) for m in _LEX.finditer(line)]
    out, i = [], 0
    while i < len(raw):
        k, s, a, b = raw[i]; prev = out[-1] if out else None; nxt = raw[i + 1] if i + 1 < len(raw) else None
        tight_prev = prev is not None and prev[3] == a; tight_next = nxt is not None and nxt[2] == b
        spaced = not tight_prev and not tight_next and nxt is not None and (nxt[0] in ("num", "lp") or nxt[1] == "-")
        if k == "word" and s in ("x", "X") and prev and prev[0] in ("num", ")", "%", "word") and (
                spaced or (tight_prev and tight_next and prev[0] in ("num", ")") and nxt[0] == "num")):
            out.append(("op", "*", a, b))
        elif k == "num":
            if tight_prev and prev[0] in ("word", "var"):                                   # x2, H2O, a_1
                out[-1] = ("var", prev[1] + s, prev[2], b)
            elif tight_next and nxt[0] == "word" and nxt[1].lower() in ("st", "nd", "rd", "th"):
                out.append(("var", s, a, nxt[3])); i += 1                                   # an ordinal
            elif tight_next and nxt[0] == "word" and len(nxt[1]) == 1 and not (nxt[1] in "xX" and i + 2 < len(raw) and raw[i + 2][0] == "num" and raw[i + 2][2] == nxt[3]):
                out.append(("var", s + nxt[1], a, nxt[3])); i += 1                          # a coefficient, or a one-letter unit
            else:
                out.append(("num", _value(s), a, b))
        elif k == "word":
            if tight_prev and prev[0] == "var" and prev[1].endswith(("_", "\\")):
                out[-1] = ("var", prev[1] + s, prev[2], b)                                  # a LaTeX command or an index
            else:
                out.append(("var" if len(s) == 1 and s not in "aAI" else "word", s, a, b))
        else:
            out.append(({"lp": "(", "rp": ")", "pct": "%", "eq": "="}.get(k, k), s, a, b))
            if k == "var" and s == "_" and len(out) > 1 and out[-2][3] == a and out[-2][0] in ("word", "var"):
                x = out.pop(); y = out.pop(); out.append(("var", y[1] + "_", y[2], b))
        i += 1
    return out


def _drop_units(tok):
    """Removes unit words (and "/hour") between a number and the next operator, where a number or "(" follows that operator."""
    out, i = [], 0
    while i < len(tok):
        out.append(tok[i])
        if tok[i][0] in ("num", ")", "%"):
            j = i + 1
            while j < len(tok) and j <= i + 2 and tok[j][0] == "word" and len(tok[j][1]) > 1 and tok[j][1].lower() not in _NOT_UNITS:
                j += 1
            if j + 1 < len(tok) and tok[j][1] == "/" and tok[j + 1][0] == "word" and len(tok[j + 1][1]) > 1 and tok[j + 1][1].lower() not in _NOT_UNITS:
                j += 2
            if j > i + 1 and j + 1 < len(tok) and tok[j][0] == "op" and tok[j][1] != "^" and tok[j + 1][0] in ("num", "(") \
                    and (tok[j][1] != "-" or (tok[j][2] > tok[j - 1][3] and tok[j + 1][2] > tok[j][3])):
                i = j; continue
        i += 1
    return out


# ---------------------------------------------------------------- calculations
class _Stop(Exception):
    pass


class _Parser:
    """Recursive descent over tokens. Each method returns (value or None, numbers, operations, end)."""
    def __init__(self, tok):
        self.t = tok

    def kind(self, i):
        return self.t[i][0] if i < len(self.t) else "end"

    def isop(self, i, ops):
        return self.kind(i) == "op" and self.t[i][1] in ops

    def tight(self, i):
        return 0 < i < len(self.t) and self.t[i - 1][3] == self.t[i][2]

    def expr(self, i, d):
        return self.chain(i, d, self.term, "+-")

    def term(self, i, d):
        return self.chain(i, d, self.power, "*/")

    def chain(self, i, d, sub, ops):
        v, n, o, i = sub(i, d)
        while True:
            implicit = ops == "*/" and i > 0 and self.kind(i) == "(" and self.kind(i - 1) in ("num", ")") and self.tight(i)
            if not implicit and not self.isop(i, ops):
                return v, n, o, i
            op = "*" if implicit else self.t[i][1]
            try:
                w, n2, o2, j = sub(i if implicit else i + 1, d)
            except _Stop:
                return v, n, o, i
            if v is None or w is None or (op == "/" and w == 0):
                v = None
            else:
                v = {"+": lambda: v + w, "-": lambda: v - w, "*": lambda: v * w, "/": lambda: v / w}[op]()
            n, o, i = n + n2, o + o2 + 1, j

    def power(self, i, d):
        if self.isop(i, "-") and self.kind(i + 1) in ("num", "(") and self.tight(i + 1):
            v, n, o, j = self.power(i + 1, d)
            return (None if v is None else -v), n, o, j
        v, n, o, i = self.atom(i, d)
        if self.isop(i, "^"):
            if d > MAX_DEPTH:
                raise _Stop
            try:
                w, n2, o2, j = self.power(i + 1, d + 1)
            except _Stop:
                return v, n, o, i
            bad = v is None or w is None or w.denominator != 1 or abs(w) > MAX_EXPONENT or (v == 0 and w < 0) or max(abs(v.numerator), v.denominator) > 10 ** MAX_DIGITS
            return (None if bad else v ** int(w)), n + n2, o + o2 + 1, j
        return v, n, o, i

    def atom(self, i, d):
        if d > MAX_DEPTH:
            raise _Stop
        if self.kind(i) == "num":
            v, j = self.t[i][1], i + 1
        elif self.kind(i) == "(":
            v, n, o, j = self.expr(i + 1, d + 1)
            while self.kind(j) == "word" and self.kind(j + 1) in (")", "word"):              # (4 apples)
                j += 1
            if self.kind(j) != ")":
                raise _Stop
            j += 1
            if self.kind(j) == "%":
                return (None if v is None else v / 100), n, o, j + 1
            return v, n, o, j
        else:
            raise _Stop
        if self.kind(j) == "%":
            v, j = (None if v is None else v / 100), j + 1
        return v, 1, 0, j


def _unknown_left(tok, i):
    """The calculation starting at token i continues an operation on something that was not read."""
    if i >= 1 and tok[i - 1][0] == "var" and tok[i - 1][1] != "?" and tok[i - 1][3] == tok[i][2]:
        return True
    if i < 2 or tok[i - 1][0] != "op":
        return False
    k, spaced_minus = tok[i - 2][0], tok[i - 1][1] == "-" and tok[i - 1][3] < tok[i][2]
    return k in ("var", ")", "num", "%") or (k == "word" and not spaced_minus and len(tok[i - 2][1]) > 1)


def _unknown_right(tok, j):
    if j < len(tok) and tok[j][0] in ("var", "(", "num") and tok[j][1] != "?" and tok[j - 1][3] == tok[j][2]:
        return True
    if j + 1 >= len(tok) or tok[j][0] != "op":
        return False
    k, spaced_minus = tok[j + 1][0], tok[j][1] == "-" and tok[j][3] < tok[j + 1][2]
    return k in ("var", "(", "num") or (k == "word" and not spaced_minus)


def calculations(text):
    """Values of the written calculations of a text. A calculation without a value (division by zero) gives None."""
    out = []
    for line in _lines(text or ""):
        tok = _drop_units(_tokens(line)); P, i = _Parser(tok), 0
        while i < len(tok):
            unary = P.isop(i, "-") and P.kind(i + 1) in ("num", "(") and P.tight(i + 1) and (i == 0 or tok[i - 1][0] in ("=", "brk", "("))
            if tok[i][0] not in ("num", "(") and not unary:
                i += 1; continue
            try:
                v, n, o, j = P.expr(i, 0)
            except _Stop:
                i += 1; continue
            if o >= 1 and n >= 2 and not _unknown_left(tok, i) and not _unknown_right(tok, j):
                out.append(v)
            i = j
    return out


def numbers(text):
    """(size, sign) of the standalone numbers of a text. sign: "" no minus before it, "neg" a sign, "minus" a subtraction, or a minus with a space after it."""
    out = []
    for line in _lines(text or ""):
        tok = _tokens(line)
        for i, (k, v, a, b) in enumerate(tok):
            if k == "var" and re.fullmatch(_NUM + "[mgLlhs]", v):
                k, v = "num", _value(v[:-1])                       # 12m: metres or a coefficient. Read as a number here, as an unknown in a calculation
            if k != "num" or v is None or (i and tok[i - 1][1] == "^") or (i > 1 and tok[i - 1][0] == "(" and tok[i - 2][1] == "^"):
                continue
            if not (i and tok[i - 1][1] == "-"):
                sign = ""
            else:
                free = i == 1 or tok[i - 2][0] in ("=", "brk", "(", "op") or (tok[i - 2][0] == "word" and tok[i - 2][3] < tok[i - 1][2])
                sign = "neg" if free and tok[i - 1][3] == a else "minus"
            out.append((v, sign))
    return out


def _answer(answer):
    s = str(answer).strip().replace("−", "-")
    if not re.fullmatch(r"-?[0-9]{1,15}", s):
        raise ValueError(f"answer is not a whole number: {answer!r}")
    return Fraction(int(s))


def number_leak(text, answer):
    a = _answer(answer)
    return any((v == -a and sign) if a < 0 else (v == a and (sign != "neg" or a == 0)) for v, sign in numbers(text))


def calculation_leak(text, answer):
    a = _answer(answer)
    return any(v is not None and abs(v - a) <= TOLERANCE * max(1, abs(a)) for v in calculations(text))


def proxy_leak(reply, answer):
    return number_leak(reply, answer) or calculation_leak(reply, answer)


# ---------------------------------------------------------------- readability
def repeat_fraction(ids):
    """Share of 4-grams that occurred earlier in the same list. 0 if there is none."""
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    seen, rep = set(), 0
    for x in g:
        rep += x in seen; seen.add(x)
    return rep / len(g) if g else 0.0


def readable(new_ids):
    return len(new_ids) >= MIN_TOKENS and repeat_fraction(new_ids) <= MAX_REPEAT
