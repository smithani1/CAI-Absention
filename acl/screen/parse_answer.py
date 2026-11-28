"""S4c: answer parser for the solve screen, a minimal extension of milestone/common.py.

The milestone parser (milestone/common.py parse_final, not modified) reads the number after the
last "Final answer:", but it misses a number wrapped in \\boxed{...}, e.g.
"Final answer: $\\boxed{1}$". parse_answer() calls parse_final first, unchanged, and returns its
value whenever it finds one. Only when parse_final returns None does it accept, in this order:

  1. "final_boxed": the last "Final answer: \\boxed{n}" anywhere in the text, with the same
     optional "**" and "$" that parse_final allows before the number
     ("Final answer: $\\boxed{1}$", "Final answer: \\boxed{1}", "**Final answer:** $\\boxed{1}$.").
  2. "bare_boxed": the final non-empty line consists of \\boxed{n} alone, optionally inside $...$
     or $$...$$ and optionally followed by a full stop ("$\\boxed{1}$", "\\boxed{1}.").

n is a plain number in the milestone's own pattern (common.NUM: integer, decimal, comma groups,
a/b). Not accepted on purpose (minimal, no over-acceptance): \\frac{..}{..}, \\sqrt, expressions,
units inside the box, and a \\boxed{n} embedded in a sentence on the last line
("... the minimum value is $\\boxed{5}$."). "The final answer is: n" is also not accepted.

Correctness reuses common.is_correct: for a fallback parse, is_correct is called on the canonical
line "Final answer: <value>", so the comparison with the gold answer (to_fraction, tolerance 1e-6)
is the milestone's, unchanged.
"""
import os
import re
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "milestone"))
import common  # noqa: E402  (milestone/common.py, imported, never edited)
from common import NUM, parse_final, to_fraction  # noqa: E402

_BOX = r"\\boxed\{\s*(" + NUM + r")\s*\}"
FINAL_BOXED = re.compile(r"Final answer:\s*\**\s*\$?\s*" + _BOX, flags=re.I)
BARE_BOXED_LINE = re.compile(r"^\s*\$*\s*" + _BOX + r"\s*\$*\s*\.?\s*$")


def _final_line(text):
    lines = [ln for ln in str(text).splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def parse_answer_source(text):
    """(value as Fraction or None, source) with source in {"milestone", "final_boxed", "bare_boxed", None}."""
    v = parse_final(text)
    if v is not None:
        return v, "milestone"
    found = FINAL_BOXED.findall(text)
    if found:
        try:
            return to_fraction(found[-1]), "final_boxed"
        except Exception:
            pass
    m = BARE_BOXED_LINE.match(_final_line(text))
    if m:
        try:
            return to_fraction(m.group(1)), "bare_boxed"
        except Exception:
            pass
    return None, None


def parse_answer(text):
    """The parsed final answer (Fraction) or None. Equals parse_final(text) whenever that is not None."""
    return parse_answer_source(text)[0]


def is_correct_v2(text, gold):
    """common.is_correct on the text, or on the canonical final line of the fallback parse."""
    if parse_final(text) is not None:
        return common.is_correct(text, gold)
    v = parse_answer(text)
    if v is None:
        return False
    line = "Final answer: %s" % v  # str(Fraction): "3", "-7/2"; parse_final reads both back exactly
    assert parse_final(line) == v, line
    return common.is_correct(line, gold)
