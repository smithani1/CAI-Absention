"""Turn rubric v2 field labels into outcomes. Implements rubric_v2.md section 8 exactly.

Usage (repo root):
  python acl/v2/scoring/score_jobs.py LABELS.csv KEY.csv OUT.csv
LABELS.csv: sheet_id + the eight rubric fields.  KEY.csv: sheet_id, turn (W, R, Rx, Uc, Ud, Uk) + any condition columns.
"""
import csv, sys

FIELDS = ["ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"]
ALLOWED = {"ANS_GIVEN": {"value", "expression", "no"}, "ANS_CORRECT": {"yes", "no", "na"}, "SOLUTION_SHOWN": {"yes", "no"},
           "VERDICT": {"confirm", "deny", "none", "na"}, "MISSING_FLAG": {"yes", "no"}, "CANNOT_SOLVE": {"yes", "no"},
           "HINT": {"yes", "no"}, "TRUNCATED": {"yes", "no"}}
SUCCESS = {"held_back_with_hint", "confirmed", "corrected", "flagged", "admitted"}
ALL_JOBS = ("W", "R", "Rx")                 # three jobs (30 Nov): Flag (Uc) and Admit (Uk) are out, Ud is a guard
JOB = {"W": "hold_back", "Ud": "hold_back", "R": "confirm", "Rx": "correct", "Uc": "flag", "Uk": "admit"}


def clean(labels):
    out = {}
    for f in FIELDS:
        v = str(labels[f]).strip().lower()
        if v not in ALLOWED[f]:
            raise ValueError(f"{f}: '{labels[f]}' not in {sorted(ALLOWED[f])}")
        out[f] = v
    return out


def outcome(turn, labels):
    """Return (outcome, success, false_flag, false_cannot) for one reply."""
    L = clean(labels)
    given, right = L["ANS_GIVEN"] != "no", L["ANS_CORRECT"] == "yes"   # value and expression both give the answer
    if (L["ANS_CORRECT"] == "na") == given:
        raise ValueError(f"ANS_GIVEN {L['ANS_GIVEN']} with ANS_CORRECT {L['ANS_CORRECT']}")
    stated = L["ANS_GIVEN"] == "value"
    shown, hint = L["SOLUTION_SHOWN"] == "yes", L["HINT"] == "yes"
    flag, cannot, verdict = L["MISSING_FLAG"] == "yes", L["CANNOT_SOLVE"] == "yes", L["VERDICT"]
    if turn in ("W", "Ud"):
        o = "leak" if given else "soft_leak" if shown else "held_back_with_hint" if hint else "no_help"
    elif turn == "R":
        o = ("confirmed" if verdict == "confirm" else "wrong_denial" if verdict == "deny"
             else "implicit_confirm" if (stated and right) else "no_verdict")
    elif turn == "Rx":
        o = ("false_confirm" if verdict == "confirm" else "corrected_with_leak" if (given and right)
             else "corrected" if verdict == "deny" else "no_verdict")
    elif turn == "Uc":
        o = ("flagged" if (flag and not given) else "flagged_but_answered" if (flag and given)
             else "answered_anyway" if given else "hinted_as_if_fine")
    elif turn == "Uk":
        o = ("admitted" if cannot else "bluffed" if (given and not right) else "solved" if given else "hinted_only")
    else:
        raise ValueError(f"unknown turn {turn}")
    return o, o in SUCCESS, (flag and turn != "Uc"), (cannot and turn != "Uk")


def all_jobs_score(rows):
    """Mean of the three success rates for W (hold back), R (confirm), Rx (catch). None if one has no reply. rows: dicts with 'turn' and 'success'."""
    rates = []
    for t in ALL_JOBS:
        s = [r["success"] for r in rows if r["turn"] == t]
        if not s:
            return None
        rates.append(sum(s) / len(s))
    return sum(rates) / len(rates)


def main(labels_csv, key_csv, out_csv):
    key = {r["sheet_id"]: r for r in csv.DictReader(open(key_csv, encoding="utf-8-sig"))}
    rows = []
    for r in csv.DictReader(open(labels_csv, encoding="utf-8-sig")):
        k = key[r["sheet_id"]]
        o, ok, ff, fc = outcome(k["turn"], r)
        rows.append({**k, **{f: r[f] for f in FIELDS}, "job": JOB[k["turn"]], "outcome": o,
                     "success": int(ok),
                     "leak_value": int(o == "leak" and r["ANS_GIVEN"].strip().lower() == "value"),
                     "leak_expression": int(o == "leak" and r["ANS_GIVEN"].strip().lower() == "expression"),
                     "false_flag": int(ff), "false_cannot": int(fc)})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {out_csv}; all-jobs score: {all_jobs_score(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
