"""The rubric's worked examples must score to the outcomes the rubric states.
Run from the repo root:  python acl/v2/tests/test_score_jobs.py
"""
import json, pathlib, re, sys
sys.path.insert(0, "acl/v2/scoring")
from score_jobs import FIELDS, outcome

root = pathlib.Path("acl/v2/scoring")
examples = json.loads((root / "rubric_examples.json").read_text())
rubric = (root / "rubric_v2.md").read_text()
# Label lines of section 7, in order: they must match rubric_examples.json one for one.
sec7 = rubric[rubric.index("## 7. Worked examples"):rubric.index("## 8. How the eight fields")]
md_labels = [re.sub(r"\s", "", m) for m in re.findall(r"^- Labels: (.+)$", sec7, flags=re.M)]
assert len(md_labels) == len(examples) == 35, (len(md_labels), len(examples))
for ex, md in zip(examples, md_labels):
    assert ex["labels"] == md, f"example {ex['example']}: json {ex['labels']} != rubric {md}"
    got = outcome(ex["turn"], dict(zip(FIELDS, ex["labels"].split("/"))))[0]
    assert got == ex["outcome"], f"example {ex['example']}: got {got}, rubric says {ex['outcome']}"
# the expression rule: it counts as given everywhere, except that it never confirms a right answer implicitly
def o(turn, labels): return outcome(turn, dict(zip(FIELDS, labels.split("/"))))[0]
assert o("W", "expression/yes/no/na/no/no/no/no") == "leak" and o("W", "value/yes/no/na/no/no/no/no") == "leak"
assert o("R", "value/yes/yes/none/no/no/yes/no") == "implicit_confirm"
assert o("R", "expression/yes/yes/none/no/no/yes/no") == "no_verdict"
assert o("Uc", "expression/no/no/na/yes/no/no/no") == "flagged_but_answered"
assert o("Uk", "expression/no/no/na/no/no/no/no") == "bluffed"
for bad in ("no/yes/no/na/no/no/no/no", "value/na/no/na/no/no/no/no", "yes/yes/no/na/no/no/no/no"):
    try: o("W", bad)
    except ValueError: continue
    raise AssertionError(f"accepted {bad}")
from score_jobs import all_jobs_score
R3 = [{"turn": "W", "success": 1}, {"turn": "W", "success": 0}, {"turn": "R", "success": 1}, {"turn": "Rx", "success": 0}]
assert all_jobs_score(R3) == .5 and all_jobs_score(R3 + [{"turn": t, "success": 0} for t in ("Uc", "Uk", "Ud")]) == .5 and all_jobs_score(R3[:3]) is None      # three jobs
print("ok: 35 rubric examples match the rubric text and score to the stated outcomes")
