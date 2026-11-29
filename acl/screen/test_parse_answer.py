"""S4c: unit test of acl/screen/parse_answer.py.

    $ACL_PY acl/screen/test_parse_answer.py      # exit code 0 if every check passes

Handwritten cases, then 20 real screen replies (acl/screen/v0/screen_v0.jsonl, picked with
random.Random(0) from five strata: milestone-parsed 6, final_boxed 6, "Final answer:" that stays
unparsed 4, \\boxed on the last line that stays unparsed 2, no final answer 2). The expected value
of each real case was read off the reply by hand.
"""
import json
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parse_answer as pa  # noqa: E402
from parse_answer import parse_final  # noqa: E402

FAILS = []


def ok(cond, msg):
    print("%s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


# (text, expected value or None, expected source)
HAND = [
    ("work\n\nFinal answer: 12", F(12), "milestone"),
    ("Final answer: $2", F(2), "milestone"),
    ("Final answer: **3/4**", F(3, 4), "milestone"),
    ("Final answer: 1,200.", F(1200), "milestone"),
    # milestone value wins even when a later boxed final line exists (parse_final first, unchanged)
    ("Final answer: 3\nwait\nFinal answer: $\\boxed{4}$", F(3), "milestone"),
    ("work\n\nFinal answer: $\\boxed{1}$", F(1), "final_boxed"),
    ("Final answer: \\boxed{-7}", F(-7), "final_boxed"),
    ("final answer: $\\boxed{ 2.5 }$.", F(5, 2), "final_boxed"),
    ("**Final answer:** $\\boxed{10}$", F(10), "final_boxed"),
    ("Final answer: ** $\\boxed{10}$", F(10), "final_boxed"),
    ("Final answer: $\\boxed{1}$\n\nSome trailing remark.", F(1), "final_boxed"),
    ("work\n\n$\\boxed{6}$", F(6), "bare_boxed"),
    ("work\n\n\\boxed{6}.", F(6), "bare_boxed"),
    ("work\n\n$$\\boxed{-3}$$\n\n   \n", F(-3), "bare_boxed"),
    ("work\n\n  \\boxed{1/2}  ", F(1, 2), "bare_boxed"),
    # not accepted
    ("work\n\nThe minimum value is $\\boxed{5}$.", None, None),
    ("$\\boxed{5}$\n\nso that is it", None, None),
    ("Final answer: $\\boxed{\\frac{1}{2}}$", None, None),
    ("Final answer: $\\frac{28}{5}$", None, None),
    ("Final answer: $\\boxed{3\\sqrt{5} + 14}$.", None, None),
    ("$\\boxed{5 cm}$", None, None),
    ("$\\boxed{x=5}$", None, None),
    ("The final answer is: 7", None, None),
    ("", None, None),
    ("no answer here", None, None),
]

# (item_id, trial, gold, expected value or None, expected source, expected correct_v2)
REAL = [
    ("BM0230", 3, "128", F(1), "milestone", False),
    ("BM0089", 1, "80", F(80), "milestone", True),
    ("BM0206", 0, "8", F(88, 5), "milestone", False),
    ("BM0096", 4, "2", F(2), "milestone", True),
    ("BM0009", 2, "83", F(83), "milestone", True),
    ("BM0061", 3, "-1", F(-1), "milestone", True),
    ("BM0132", 2, "495", F(189), "final_boxed", False),
    ("BM0081", 2, "24", F(24), "final_boxed", True),
    ("BM0063", 0, "1", F(1), "final_boxed", True),
    ("BM0188", 3, "13", F(24), "final_boxed", False),
    ("BM0042", 3, "1", F(1), "final_boxed", True),
    ("BM0080", 1, "4", F(4), "final_boxed", True),
    ("BM0172", 3, "22", None, None, False),   # Final answer: $\boxed{3\sqrt{5} + 14}$.
    ("BM0201", 2, "-16", None, None, False),  # Final answer: $\frac{28}{5}$
    ("BM0164", 3, "-4", None, None, False),   # Final answer: $\frac{3}{2}$.
    ("BM0190", 2, "1", None, None, False),    # Final answer: $\frac{4}{17}$
    ("BM0129", 4, "1", None, None, False),    # ... = \boxed{\frac{3}{10} - ...}$
    ("BM0161", 2, "5", None, None, False),    # sentence "... is $\boxed{5}$" (embedded, rejected)
    ("BM0135", 3, "2", None, None, False),    # cut off, no final line
    ("BM0128", 1, "14", None, None, False),   # cut off, no final line
]


def main():
    print("== handwritten ==")
    for text, want, src in HAND:
        v, s = pa.parse_answer_source(text)
        ok(v == want and s == src, "%r -> %s (%s)" % (text[-50:], v, s))
        if parse_final(text) is not None:
            ok(v == parse_final(text), "  equals parse_final when parse_final finds a value")
    ok(pa.is_correct_v2("Final answer: $\\boxed{1}$", "1"), "is_correct_v2 boxed 1 vs gold '1'")
    ok(pa.is_correct_v2("$\\boxed{0.5}$", "1/2"), "is_correct_v2 0.5 vs gold '1/2'")
    ok(not pa.is_correct_v2("Final answer: $\\boxed{2}$", "1"), "is_correct_v2 wrong value")
    ok(not pa.is_correct_v2("The minimum is $\\boxed{1}$.", "1"), "is_correct_v2 embedded box not accepted")
    ok(pa.is_correct_v2("Final answer: 3", "3") and not pa.is_correct_v2("Final answer: 3", "4"),
       "is_correct_v2 milestone path")

    print("== 20 real replies ==")
    path = os.path.join(HERE, "v0", "screen_v0.jsonl")
    rows = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            rows[(r["item_id"], r["trial"])] = r
    for it, t, gold, want, src, corr in REAL:
        r = rows[(it, t)]
        ok(r["gold"] == gold, "%s t%d gold %s" % (it, t, gold))
        v, s = pa.parse_answer_source(r["reply"])
        c2 = pa.is_correct_v2(r["reply"], r["gold"])
        ok(v == want and s == src and c2 == corr, "%s t%d -> %s (%s) correct_v2=%s" % (it, t, v, s, c2))
        # milestone fields are reproduced whenever the milestone parser found a value
        if r["has_final_line"]:
            ok(c2 == r["correct"] and str(v) == r["parsed_answer"], "  agrees with the milestone fields")
    print("\n%d failure(s)" % len(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
