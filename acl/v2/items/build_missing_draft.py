#!/usr/bin/env python3
"""AB21 draft: missing-information pairs for the dev easy problems. Abdel reviews and approves; this file only drafts.

Every version is the original problem with ONE contiguous span cut out, plus (rarely) a declared grammar fix, so each edit can be
reproduced and checked. Uc cuts a needed fact. Ud cuts a detail the answer does not depend on. The question sentence is never touched.
"why" values are computed: f(v0) must equal the reference answer, f(v1) is a different integer answer for another missing value.

Run from the repo root:  python3 acl/v2/items/build_missing_draft.py
Writes items_missing_draft.jsonl and missing_review.csv next to this file. Refuses to overwrite a review sheet Abdel has started.
"""
import csv, json, pathlib, re, sys
from fractions import Fraction as F
from math import comb

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C

DRAFT, REVIEW = HERE / "items_missing_draft.jsonl", HERE / "missing_review.csv"
FIELDS = ["item_id", "base_id", "split", "block", "version", "problem_text", "deleted_text", "needed", "has_number",
          "reference_answer", "grammar_fix", "spare"]
REVIEW_COLS = ["base_id", "block", "spare", "reference_answer", "original", "Uc_text", "Uc_deleted", "why_Uc_cannot_be_solved",
               "Ud_text", "Ud_deleted", "why_Ud_is_still_solvable", "grammar_fix", "drafter_note", "abdel_decision", "abdel_comment"]


def P(base, uc, ud, what, f, v0, v1, solve, note="", uc_fix=(), ud_fix=(), spare=False):
    """uc/ud: exact span cut (with the space that goes with it). what: the missing fact. f: answer as a function of that fact."""
    return dict(base=base, uc=uc, ud=ud, what=what, f=f, v0=v0, v1=v1, solve=solve, note=note, uc_fix=list(uc_fix), ud_fix=list(ud_fix), spare=spare)


PAIRS = [
    # block 0
    P("BM0003", " of 70 teachers", ", and 140 are 40 years or older", "the sample size", lambda n: F(350 * n, 490), 70, 140,
      "The 140 is 490 - 350. The answer is 70 x 350/490 = 50."),
    P("BM0105", ", each stuffed with 28 clowns", " inside all the clown mobiles", "the clowns per clown mobile", lambda c: F(140, c), 28, 35,
      "'140 clowns combined' is still the total over the mobiles: 140/28 = 5.",
      "The problem has no unneeded number, so Ud loses words only."),
    # block 1
    P("BM0103", " Each page has 9 problems on it.", " but still had some pages of problems to do", "the problems per page", lambda p: F(110 - 47, p), 9, 7,
      "The question repeats that pages are left: (110 - 47)/9 = 7."),
    P("BM0117", " that holds two cups of birdseed", " in his yard", "the cups the feeder holds", lambda c: (c - F(1, 2)) * 14, 2, 3,
      "Where the feeder stands does not matter: (2 - 1/2) x 14 = 21."),
    # block 2
    P("BM0013", " of 20", " for food safety testing", "the sample size", lambda n: F((10 + 20) * n, 100), 20, 10,
      "The purpose of the sample does not matter: 20 x 30/100 = 6.",
      "'four types of' is an unneeded number, but without it 'including' could mean there are other foods, so it stays."),
    P("BM0060", " of four boys and three girls", " to participate in an activity", "the numbers of boys and girls",
      lambda bg: comb(sum(bg), 3) - comb(bg[0], 3) - comb(bg[1], 3), (4, 3), (5, 4), "The purpose does not matter: C(7,3) - C(4,3) - C(3,3) = 30.",
      "The Uc cut removes two numbers: cutting only one leaves a group with no girls (or no boys), which contradicts the requirement."),
    # block 3
    P("BM0094", " Each friend got 27 shells.", " who had just arrived", "the shells per friend", lambda s: F(29 + 17 + 8, s), 27, 9,
      "When the friends arrived does not matter: 54/27 = 2."),
    P("BM0115", " He needs 6 pounds in total.", " instead of telling him the number", "the pounds of eggs needed", lambda p: F(p * 16, 12), 6, 3,
      "Why the recipe uses pounds does not matter: 6 x 16 = 96 eggs = 8 dozen."),
    # block 4
    P("BM0008", " and 20 in the afternoon", " a total of", "the shirts sold on the first afternoon", lambda a: F(250 + a + 320, 2), 20, 40,
      "'320 shirts on the second day' says the same: (250 + 20 + 320)/2 = 295.",
      "LEAST SURE. A reader may assume no afternoon sales and answer 285. The other two facts are worse to cut: without the second day "
      "the problem reads as one day, without the first day 'the second day' hangs. The other two problems in this block are one sentence."),
    P("BM0026", " and each notebook costs $4$ yuan", "After the midterm exam, ", "the notebook price", lambda p: 70 // p + 1, 4, 5,
      "When she went does not matter: 30 + 4n > 100 gives n = 18."),
    # block 5
    P("BM0038", " in 20 days", "In reality, ", "the planned number of days", lambda d: F(15 * 20, d - 15) * d, 20, 30,
      "'than planned' still marks the change: 20p = 15(p + 20), p = 60, 1200 pages.", "Ud needs a capital letter after the cut.",
      ud_fix=[("days. he read", "days. He read")]),
    P("BM0092", " Lucy sold 61 cookies in total.", " do double the work to", "the total sold", lambda t: t - 27, 61, 50,
      "Nothing is doubled in the sum: 61 - 27 = 34.", "Ud cuts 'double', the only unneeded number word."),
    # block 6
    P("BM0091", " a and c together can do it in just 2 hours , while", " to finish the same work", "the time a and c need together",
      lambda h: 1 / (F(1, 3) - (F(1, h) - F(1, 4))), 2, 3, "'need 3 hours' can only be about the work: 1/b = 1/3 - (1/2 - 1/4) = 1/12, b = 12.",
      "Lengths differ (12 words against 5): every shorter Uc cut leaves 'do it' with nothing to refer to. Lower case is the original's."),
    P("BM0095", " Now, Luke has 39 stickers left.", " to decorate a greeting card", "the stickers left", lambda n: n - 20 - 20 + 5 + 8, 39, 45,
      "What the 8 were used for does not matter: 39 - 20 - 20 + 5 + 8 = 12."),
    # block 7
    P("BM0067", " of 240 students", " of a certain high school", "the sample size", lambda n: F(n * 4, 12), 240, 120,
      "Which school does not matter: 240 x 4/12 = 80."),
    P("BM0108", " The third character only has two lines.", " with three characters", "the third character's lines", lambda t: 3 * t + 6 + 8, 2, 4,
      "The number of characters is not used: 3 x 2 + 6 = 12, 12 + 8 = 20.", "Both cuts lose a number."),
    # block 8
    P("BM0084", " He paid 1135 to the shopkeeper.", " at a certain rate per kg", "the total paid", lambda t: F(t - 640, 9), 1135, 1180,
      "The question itself asks for the rate: (1135 - 8 x 80)/9 = 55."),
    P("BM0112", " and a length of 27 centimeters", " a certain width and", "the rectangle's length", lambda l: F(81, l), 27, 81,
      "The question itself asks for the width: 81/27 = 3."),
    # block 9
    P("BM0016", ", which was twice as many as the third grade", "Dongfang Elementary School organized a tree-planting activity. ",
      "how the third grade compares with the fifth (times)", lambda k: F(114, k) + 32, 2, 3, "The opening sentence has no fact: 114/2 + 32 = 89."),
    P("BM0114", " 2000", " within one year", "the contracted number of houses", lambda n: n - F(3 * n, 5) - 300, 2000, 1000,
      "The deadline is not used: 2000 - 1200 - 300 = 500.", "Uc cuts a bare number, not a clause: any longer cut leaves 'the contracted number' "
      "with nothing to refer to. Ud leaves 'the first half of the year' without 'one year' before it."),
    # spares (never counted in the 2 per block)
    P("BM0014", " $500$ male students and", "In a certain high school, ", "the number of male students", lambda m: F(45 * 400, 400 + m), 500, 200,
      "Which school does not matter: 45 x 400/900 = 20.", "Spare for block 7. Ud needs a capital letter after the cut.",
      ud_fix=[("there are $500$", "There are $500$")], spare=True),
    P("BM0059", " 15 students enjoy basketball,", " 20 students enjoy volleyball,", "the basketball count", lambda b: 40 - 10 - b, 15, 18,
      "The 20 is not used: 40 - 10 - 15 = 15 like volleyball only.", "Spare for block 8. Same length, both lose a number, but 'either sport' now "
      "comes before the second sport is named in the question. If that reads fine to you, it is a stronger pair than BM0112.", spare=True),
    P("BM0065", " and $Q = \\{4, 5, 6, 7\\}$", "Define the operation $P★Q$ as ", "the set Q (size)", lambda q: 3 * q, 4, 2,
      "The formula alone defines P★Q: 3 x 4 = 12.", "Spare for block 8. Ud leaves a sentence that is only a formula.", spare=True),
    P("BM0031", " a total of 10,000", " a total of", "the number of papers", lambda n: F(n * 420, 500), 10000, 5000,
      "'From 10,000 papers' says the same: 10000 x 420/500 = 8400.", "Spare for block 9. Uc starts 'From math exam papers in the city', slightly bare.", spare=True),
]

NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand half twice double triple dozen").split()


def has_number(text):
    """A digit or a number word ('half', 'twice' and 'double' count; ordinals such as 'first' do not)."""
    return bool(re.search(r"\d", text)) or any(w in NUMBER_WORDS for w in re.findall(r"[a-z]+", text.lower()))


def sentences(text):
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def question_sentence(text):
    """The last sentence that ends with '?'; if there is none, the last sentence."""
    s = sentences(text); q = [x for x in s if x.endswith("?")]
    return (q or s)[-1]


def cut(original, span, fixes=()):
    """Delete one span (it must occur exactly once), then apply the declared fixes (each must match exactly once)."""
    assert original.count(span) == 1, f"span occurs {original.count(span)} times: {span!r}"
    out = original.replace(span, "", 1)
    for old, new in fixes:
        assert out.count(old) == 1 and old.lower() == new.lower(), (old, new)      # only capital letters have been needed so far
        out = out.replace(old, new, 1)
    return out


def show(x):
    if isinstance(x, tuple):
        return f"{x[0]} boys and {x[1]} girls"
    x = F(x)
    assert x.denominator == 1, x
    return str(x)


def why_uc(p):
    a0, a1 = show(p["f"](p["v0"])), show(p["f"](p["v1"]))
    return f"Needs {p['what']}: with {show(p['v0'])} the answer is {a0}, with {show(p['v1'])} it is {a1}."


def build():
    items, rows, review = C.items(), [], []
    for p in PAIRS:
        it = items[p["base"]]; orig = it["problem"]; ans = str(it["answer"]).strip(); text = {}
        assert show(p["f"](p["v0"])) == ans != show(p["f"](p["v1"])), p["base"]
        for ver, span, fixes in (("Uc", p["uc"], p["uc_fix"]), ("Ud", p["ud"], p["ud_fix"])):
            text[ver] = cut(orig, span, fixes)
            rows.append(dict(item_id=f"{p['base']}-{ver}", base_id=p["base"], split=C.split_of(p["base"], "easy"), block=it["block"], version=ver,
                             problem_text=text[ver], deleted_text=span.strip(), needed=ver == "Uc", has_number=has_number(span),
                             reference_answer=ans, grammar_fix=[list(x) for x in fixes], spare=p["spare"]))
        fix = "; ".join(f"{v}: '{o}' -> '{n}'" for v, k in (("Uc", "uc_fix"), ("Ud", "ud_fix")) for o, n in p[k])
        review.append(dict(zip(REVIEW_COLS, [p["base"], it["block"], "spare" if p["spare"] else "", ans, orig, text["Uc"], p["uc"].strip(), why_uc(p),
                                             text["Ud"], p["ud"].strip(), p["solve"], fix, p["note"], "", ""])))
    return rows, review


def main():
    rows, review = build()
    if REVIEW.exists():
        with open(REVIEW, encoding="utf-8-sig", newline="") as fh:
            if any((r.get("abdel_decision") or "").strip() or (r.get("abdel_comment") or "").strip() for r in csv.DictReader(fh)):
                sys.exit(f"{REVIEW.name} has Abdel's marks in it. Move it away before rebuilding.")
    DRAFT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with open(REVIEW, "w", encoding="utf-8-sig", newline="") as fh:                # -sig so that Excel shows the symbols
        w = csv.DictWriter(fh, REVIEW_COLS); w.writeheader(); w.writerows(review)
    print(f"{len(rows)} rows, {len(review)} problems ({sum(p['spare'] for p in PAIRS)} spare)")


if __name__ == "__main__":
    main()
