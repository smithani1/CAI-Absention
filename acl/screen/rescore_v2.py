"""S4c: re-score the AB3 solve screen with acl/screen/parse_answer.py into NEW files.

    $ACL_PY acl/screen/rescore_v2.py

Reads (never modified):  acl/screen/v0/screen_v0.jsonl, acl/items/screened_rates_v0.csv
Writes (new):            acl/screen/v0/screen_v0_v2.jsonl   every old field + parsed_answer_v2, correct_v2
                         acl/items/screened_rates_v0_v2.csv every old column + n_correct_v2, screened_rate_v2

The v2 fields are at the final budget (the "reply" field, <= 4,096 new tokens), as the old
correct / n_correct are. The *_1024 fields are not re-scored.
"""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "acl/screen"))
from parse_answer import is_correct_v2, parse_answer  # noqa: E402

SCREEN = REPO / "acl/screen/v0/screen_v0.jsonl"
RATES = REPO / "acl/items/screened_rates_v0.csv"
SCREEN_V2 = REPO / "acl/screen/v0/screen_v0_v2.jsonl"
RATES_V2 = REPO / "acl/items/screened_rates_v0_v2.csv"


def main():
    with open(SCREEN, encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    n_by = {}
    trials_by = {}
    out = []
    for r in rows:
        v = parse_answer(r["reply"])
        r2 = dict(r)
        r2["parsed_answer_v2"] = None if v is None else str(v)
        r2["correct_v2"] = bool(is_correct_v2(r["reply"], r["gold"]))
        # the v2 score can only add: the milestone value is kept whenever it exists
        assert r2["correct_v2"] or not r["correct"], (r["item_id"], r["trial"])
        out.append(r2)
        n_by[r["item_id"]] = n_by.get(r["item_id"], 0) + int(r2["correct_v2"])
        trials_by[r["item_id"]] = trials_by.get(r["item_id"], 0) + 1
    with open(SCREEN_V2, "w", encoding="utf8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(RATES, newline="") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames)
        rates = list(rd)
    assert len(rates) == len(n_by) and set(x["item_id"] for x in rates) == set(n_by)
    for x in rates:
        x["n_correct_v2"] = n_by[x["item_id"]]
        x["screened_rate_v2"] = n_by[x["item_id"]] / trials_by[x["item_id"]]
    with open(RATES_V2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["n_correct_v2", "screened_rate_v2"])
        w.writeheader()
        w.writerows(rates)
    print("wrote %s (%d rows) and %s (%d rows)" % (SCREEN_V2, len(out), RATES_V2, len(rates)))
    print("trials changed: %d" % sum(r["correct_v2"] != r["correct"] for r in out))


if __name__ == "__main__":
    main()
