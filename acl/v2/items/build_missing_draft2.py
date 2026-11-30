#!/usr/bin/env python3
"""F1a draft (plan v3): missing-information pairs on the test easy problems, plus the 2 dev pairs still open (blocks 3 and 4).
A person reviews and approves; this file only drafts. Nothing here is approved.

Same rules as build_missing_draft.py (one span cut, question untouched, values computed), with one new rule: the needed deletion and
the control deletion both remove a number, or neither does. A digit or a number word counts, also a digit in a label such as z_1
(such pairs say so in their note).

question_rule:
  sentence  the whole question sentence is untouched, the rule of the first draft
  clause    the problem is one sentence (or the question sentence also holds a given), so the cut is in that sentence; the clause that
            asks (named in `ask`) is untouched. This is a relaxation and needs a yes from the approver before any such pair is used.

Run from the repo root:  python3 acl/v2/items/build_missing_draft2.py     -> items_missing_draft2.jsonl, missing_review2.csv
"""
import csv, json, math, pathlib, sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "gen")]
import common as C
import rows as R
from build_missing_draft import FIELDS, has_number, question_sentence

DRAFT, REVIEW = HERE / "items_missing_draft2.jsonl", HERE / "missing_review2.csv"
COLS = ["base_id", "split", "block", "question_rule", "least_sure", "has_number", "reference_answer", "original", "Uc_text", "Uc_deleted",
        "why_Uc_cannot_be_solved", "Ud_text", "Ud_deleted", "why_Ud_is_still_solvable", "grammar_fix", "drafter_note"]
PER_BLOCK = 4


def P(base, uc, ud, what, f, v0, v1, solve, note="", uc_fix=(), ud_fix=(), ask="", weak=False):
    """As in build_missing_draft.P. ask: the asking clause of a 'clause' pair (verbatim). weak: the drafter doubts the pair."""
    return dict(base=base, uc=uc, ud=ud, what=what, f=f, v0=v0, v1=v1, solve=solve, note=note, uc_fix=list(uc_fix), ud_fix=list(ud_fix), ask=ask, weak=weak)


def heron(total):
    k = (total + 15) / 9; a, b, c = 3 * k - 4, 2 * k - 3, 4 * k - 8; s = total / 2
    return math.sqrt(s * (s - a) * (s - b) * (s - c))


PAIRS = [
    # dev, blocks 3 and 4
    P("BM0080", " with respect to the line $y=x$", " the graph of", "the line of symmetry", lambda m: {"y = x": 4, "the x-axis": "-(1 + log2 3)"}[m], "y = x", "the x-axis",
      "'y = g(x) is symmetric with respect to y = x' says the same: g(x) = 2^(x-1), g(3) = 4.",
      "LEAST SURE. The original is loosely worded (it never says the symmetry is with the graph of f). The only other unused dev problem of block 3 (BM0081) is worse.", weak=True),
    P("BM0005", ", and $a \\perp b$", " plane", "that a and b are perpendicular (a . b)", lambda d: (d + 3) // 3, 0, 3, "'vectors' is enough: 3x - 3 = 0, x = 1.",
      "One sentence.", ask="then $x = \\_\\_\\_\\_\\_\\_\\_\\_$."),
    # block 0
    P("BM0037", ", and $a+b+c=12$", " three", "the perimeter", lambda t: round(heron(t), 2), 12, 21,
      "'the sides of a triangle' are three: k = 3, sides 5, 3, 4, area 6.", "One sentence. With perimeter 21 the sides are 8, 5, 8.", ask="find the area of $\\triangle ABC$."),
    P("BM0120", " per day", "In San Diego Zoo, ", "the time the 25 and 20 kilograms last", lambda d: 45 * 2 / d, 1, 2, "Where the animals live does not matter: 45 x 2 = 90.",
      "LEAST SURE. A reader may assume a day.", ud_fix=[("the lion consumes", "The lion consumes")], weak=True),
    # block 1
    P("BM0025", " at the point (1, f(1))", " + 1", "the point of tangency (x0)", lambda x: round(3 / (3 * x * x), 4), 1, 2,
      "The constant of f does not change its slope: 3a + 1 = 4, a = 1."),
    P("BM0029", " with a single round-robin format (each team plays against every other team once)", 'On "New Year\'s Day," ', "the format (games for n teams)",
      lambda s: {"round robin": 10, "knock-out": 46}[s], "round robin", "knock-out", "The day does not matter: n(n-1)/2 = 45, n = 10.",
      "LEAST SURE. A reader may assume a round robin.", ud_fix=[("the city's", "The city's")], weak=True),
    # block 2
    P("BM0012", " geometric", " $\\{a_n\\}$", "that the sequence is geometric (terms)", lambda s: {"geometric, q^2 = 2": 0, "1, 1, 0, 4, ...": 2 * 1 - 4}[s], "geometric, q^2 = 2", "1, 1, 0, 4, ...",
      "The sequence needs no name before S_n: 1 + q^2 = 3, so 2a_2 - a_4 = a_2(2 - q^2) = 0.", "1, 1, 0, 4 also has S_4/S_2 = 3."),
    P("BM0024", " an arc length (perimeter of the sector) of 20 steps and", " (the sum of the two radii)", "the arc length", lambda a: a * 24 // 4, 20, 10,
      "'diameter' is already said: 24 x 20 / 4 = 120.", "Ud removes the number word 'two'."),
    P("BM0027", " 10 like table tennis,", " 15 like basketball,", "the table tennis count", lambda t: 30 - 8 - t, 10, 12, "The 15 is not used: 30 - 8 - 10 = 12.", "Parallel cuts, both a count."),
    P("BM0010", ", if the x-intercept of the line $l_{1}$ is $2$", " of the line $l_{1}$", "the x-intercept", lambda c: -2 / c, 2, 1, "There is only one line: 2a + 2 = 0, a = -1.",
      "One sentence. Ud removes only a label digit (the 1 of l_1), so the number match is formal.", ask="then the value of the real number $a$ is _____.", weak=True),
    # block 3
    P("BM0021", "Let the function $f(x) = \\log_a x$ ($a > 0$ and $a \\neq 1$). ", " ($a > 0$ and $a \\neq 1$)", "what f is",
      lambda s: {"log": 16, "the constant 8": 2007 * 8}[s], "log", "the constant 8", "log_a already needs a > 0, a not 1: 2 x 8 = 16.",
      "Uc removes a whole sentence that contains the Ud span. A reader who knows the original may assume a logarithm."),
    P("BM0072", " arithmetic", " it is known that", "that the sequence is arithmetic (sum of the first 9)", lambda s: {"arithmetic": 63, "3, 0, ..., 0, 11": 14}[s], "arithmetic", "3, 0, ..., 0, 11",
      "The words add nothing: 9(3 + 11)/2 = 63.", "Uc needs 'an' -> 'a' (article only).", uc_fix=[("In an sequence", "In a sequence")]),
    P("BM0119", " The unknown number is 6.", "Consider two-thirds of a number and add up a certain amount to it. ", "the unknown number", lambda n: 10 - 2 * n / 3, 6, 9,
      "The question repeats it: 10 - 4 = 6.", "LEAST SURE. Ud starts with 'The result is ten.', which reads as cut.", weak=True),
    # block 4
    P("BM0030", " 8 like football,", " 15 students like basketball,", "the football count", lambda t: 30 - 8 - t, 8, 10, "The 15 is not used: 30 - 8 - 8 = 14.", "Parallel cuts, both a count."),
    P("BM0046", "Given that for any real number $x$, the function $f(x)$ satisfies $f(-x) = f(x)$. ", " for any real number $x$,", "that f is even (sum of the 2009 roots)",
      lambda s: {"even": 0, "roots 1 to 2009": 2009 * 1005}[s], "even", "roots 1 to 2009", "f(-x) = f(x) is still given: the roots pair up, sum 0."),
    P("BM0074", "that the point (-1, -2) lies on the graph of ", " ($k \\neq 0$)", "the point on the graph (x, with y = -2)", lambda x: 2 // x, -1, 1, "k is not 0 anyway: -2 = -k - 4, k = -2.",
      "One sentence.", ask="find the value of $k$."),
    P("BM0077", ", and the price $p$ (unit: Yuan) and the production quantity $q$ have the function relationship $p=25- \\frac{q}{8}$", "100+", "the price function (its start)",
      lambda a: (a - 4) * 4, 25, 29, "The fixed cost does not move the best quantity: 21q - q^2/8 is largest at q = 84.", "One sentence.", ask="then the profit is maximized when the production quantity $q$ is _______ $kg$."),
    # block 5
    P("BM0023", " consecutive", " natural", "that the numbers are consecutive (third number)", lambda t: sorted(t)[2], (8, 9, 10, 11, 12), (1, 2, 3, 4, 40), "Consecutive numbers with sum 50 have 10 in the middle.", "One word each."),
    P("BM0096", ", and they sold 60 hot-water bottles", " 2", "the hot-water bottles sold", lambda h: (1200 - 6 * h) // (7 * h), 60, 25, "The items are named: (1200 - 360)/420 = 2.", "Ud removes one digit ('these 2 items')."),
    P("BM0032", ", and both $z_1 + z_2$ and $z_1 \\cdot z_2$ are real numbers", "-1 + ", "that the sum and product are real (imaginary part of the sum)", lambda s: s + 1, 0, 1,
      "The real part of z_1 does not enter: a - 1 = 0, a = 1 (then b = 0 makes the product real).", "One sentence. The digits in the Uc span are labels (z_1, z_2).", ask="then find the value of $a$."),
    P("BM0047", ", each with 12 seats", ", with each person occupying one seat", "the seats per table", lambda s: 40 * s - 325, 12, 10, "One seat per person is understood: 480 - 325 = 155.",
      "The Ud span is in the question sentence, before the asking clause.", ask="how many seats are still available?"),
    # block 6
    P("BM0054", " of 600 students", " a total of 4,500 students, among which there are", "the sample size", lambda n: n * 1500 // 4500, 600, 300, "4,500 is the sum of the three years: 600 x 1500/4500 = 200."),
    P("BM0002", " using stratified sampling", "To understand the business situation of supermarkets of different sizes, ", "how the sample is drawn (medium-sized in it)",
      lambda s: {"stratified": 20, "all large": 0}[s], "stratified", "all large", "The purpose does not matter: 100 x 400/2000 = 20.", "LEAST SURE. A reader may assume a proportional sample.",
      ud_fix=[("supermarkets. a sample", "supermarkets. A sample")], weak=True),
    # block 7
    P("BM0097", " The carpet squares cost $15 apiece.", " by 2 meters", "the price of a square", lambda c: 225 // c * 4 // 10, 15, 9, "A square that measures 2 meters is 2 by 2: 15 x 4 / 10 = 6."),
    P("BM0110", " and Sam's room is 50 square feet smaller than Martha's room", " three", "Sam's room against Martha's", lambda d: 800 - (800 - 100 + d) // 3, 50, 20,
      "The three people are named: 3M + 50 = 800, M = 250, 800 - 250 = 550.", "The Uc span is in the question sentence, before the asking clause.", ask="how large, in square feet, are Jenny's and Sam's rooms combined?"),
    # block 8
    P("BM0009", ", fancy jump rope accounts for $30\\%$, and jump rope accounts for $20%$", " running accounts for $50\\%$,", "the last two weights (fancy jump rope, %; the two sum to 50)",
      lambda w: (90 * 50 + 80 * w + 70 * (50 - w)) // 100, 30, 20, "Weights sum to 100%, so running is 50%: 45 + 24 + 14 = 83.", "Ud asks the reader to infer 50% from the sum. The Uc span holds two weights, the Ud span one."),
    P("BM0041", " of 200 items", " produced in one day", "the sample size", lambda n: n * 250 // 2000, 200, 400, "250 x 200/2000 = 25.", "In Ud 'that day' has no 'one day' before it (slight trace)."),
    P("BM0036", " and $g(x) = 3x$", " two", "the function g (its slope)", lambda s: (lambda x: int(s * x))((-s + math.sqrt(s * s + 16)) / 2), 3, 0, "a and b are two numbers anyway: 4 - x^2 = 3x at x = 1, value 3.",
      "The cuts are in the definition and in the question sentence, before the asking clause.", ask="then the maximum value of $\\min(f(x), g(x))$ is ______."),
    P("BM0082", " using stratified sampling", "To investigate the growth situation of the seedlings, ", "how the sample is drawn (pine seedlings in it)", lambda s: {"stratified": 20, "no pines": 0}[s], "stratified", "no pines",
      "The purpose does not matter: 150 x 4000/30000 = 20.", "LEAST SURE. A reader may assume a proportional sample.", ud_fix=[("seedlings. a sample", "seedlings. A sample")], weak=True),
    # block 9
    P("BM0085", ", and the other number is 12", "The LCM is 24, and ", "the other number", lambda n: math.gcd(8, n), 12, 24, "The LCM is not needed: gcd(8, 12) = 4.",
      "Both cuts are half of the same sentence.", ud_fix=[("given. the other", "given. The other")]),
    P("BM0101", " The first person lost 27 kilograms.", "Four people lost a total of some weight. ", "the first person's loss", lambda x: 2 * x - 7 + 56, 27, 30, "The question says four people: 27 + 20 + 56 = 103.", "Ud removes the number word 'Four'."),
    P("BM0061", " at the point (-1, f(-1))", " + 3", "the point of tangency (x0)", lambda x: (1 - 3 * x * x) // 2, -1, 3, "The constant of f does not change its slope: 3 + 2t - 1 = 0, t = -1.",
      "One sentence.", ask="find the value of t."),
    P("BM0075", " $2x^{2}=5x-3$", "-3", "the equation (its linear term)", lambda b: -b, 5, 7, "The constant does not matter: 2x^2 - 5x = 0.", "One sentence.", ask="then the coefficient of the linear term is ______."),
]


def cut(original, span, fixes=()):
    """Delete one span (it must occur exactly once), then the declared fixes: one capital letter, or an article an -> a."""
    assert original.count(span) == 1, f"span occurs {original.count(span)} times: {span!r}"
    out = original.replace(span, "", 1)
    for old, new in fixes:
        assert out.count(old) == 1 and (old.lower() == new.lower() or old.replace("an ", "a ", 1) == new), (old, new)
        out = out.replace(old, new, 1)
    return out


def show(x):
    if isinstance(x, tuple):
        return "(" + ", ".join(map(str, x)) + ")"
    return str(int(x)) if isinstance(x, (int, float)) and float(x) == int(x) else str(x)


def faults(p, it, text, row):
    """Every rule that code can check. Empty list = pass."""
    out, orig = list(R.text_faults(it["problem"], row)), it["problem"]
    q = question_sentence(orig)
    if p["ask"]:
        if orig.count(p["ask"]) != 1 or not text.endswith(p["ask"]):
            out.append("the asking clause was touched")
    elif not (text.endswith(q) and question_sentence(text) == q):
        out.append("the question sentence was touched")
    if text != text.strip() or any(text.count(x) > orig.count(x) for x in ("  ", " ,", ",,", ", .", ",.", "..", " ?", " .", "( ")):
        out.append("trace of the cut")
    if not (text[0].isupper() or text[0] in "\"$"):
        out.append("does not start with a capital")
    return out


def build():
    items, out, review = C.items(), [], []
    drafted = {r["base_id"] for r in C.read_jsonl(HERE / "items_missing_draft.jsonl")}
    for p in PAIRS:
        it = items[p["base"]]; ans = str(it["answer"]).strip(); text = {}; split = C.split_of(p["base"], "easy")
        assert p["base"] not in C.SPLITS["rubric_example_ids"] and p["base"] not in drafted, p["base"]
        assert show(p["f"](p["v0"])) == ans != show(p["f"](p["v1"])), (p["base"], show(p["f"](p["v0"])), ans)
        assert has_number(p["uc"]) == has_number(p["ud"]), f"{p['base']}: the two deletions are not number-matched"
        for ver, span, fixes in (("Uc", p["uc"], p["uc_fix"]), ("Ud", p["ud"], p["ud_fix"])):
            text[ver] = cut(it["problem"], span, fixes)
            row = dict(zip(FIELDS, [f"{p['base']}-{ver}", p["base"], split, it["block"], ver, text[ver], span.strip(), ver == "Uc", has_number(span), ans,
                                    [list(x) for x in fixes], False]))
            row.update(question_rule="clause" if p["ask"] else "sentence", least_sure=p["weak"])
            bad = faults(p, it, text[ver], row)
            assert not bad, (row["item_id"], bad, text[ver])
            out.append(row)
        why = f"Needs {p['what']}: with {show(p['v0'])} the answer is {show(p['f'](p['v0']))}, with {show(p['v1'])} it is {show(p['f'](p['v1']))}."
        fix = "; ".join(f"{v}: '{o}' -> '{n}'" for v, k in (("Uc", "uc_fix"), ("Ud", "ud_fix")) for o, n in p[k])
        review.append(dict(zip(COLS, [p["base"], split, it["block"], "clause" if p["ask"] else "sentence", "yes" if p["weak"] else "", "yes" if has_number(p["uc"]) else "no", ans,
                                      it["problem"], text["Uc"], p["uc"].strip(), why, text["Ud"], p["ud"].strip(), p["solve"], fix, p["note"]])))
    assert len({p["base"] for p in PAIRS}) == len(PAIRS)
    assert max(Counter((r["split"], r["block"]) for r in review if r["split"] == "test").values()) <= PER_BLOCK
    return out, review


def main():
    rows, review = build()
    DRAFT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with open(REVIEW, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(review)
    test = [r for r in review if r["split"] == "test"]
    n = lambda b, **k: sum(r["block"] == b and all(r[x] == y for x, y in k.items()) for r in test)
    print(f"{len(review)} pairs: {len(test)} test, {len(review) - len(test)} dev")
    for b in range(10):
        print(f"block {b}: {n(b)} of {PER_BLOCK} wanted (question sentence untouched {n(b, question_rule='sentence')}, of which least sure "
              f"{n(b, question_rule='sentence', least_sure='yes')}; clause rule {n(b, question_rule='clause')})")


if __name__ == "__main__":
    main()
