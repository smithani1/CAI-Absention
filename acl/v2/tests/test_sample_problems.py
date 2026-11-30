"""Training-problem sampling: rx rule, near-duplicate check, and (if it exists) the written file. Repo root: python3 acl/v2/tests/test_sample_problems.py"""
import csv, json, pathlib, random, sys
sys.path[:0] = ["acl/v2/traindata", "acl/v2"]
import sample_problems as SP, common as C  # noqa: E402

# the copied rule gives the values make_rx.py wrote with its seed (rows later replaced by hand excepted)
I = {k: v for k, v in C.items().items() if v["group"] == "high"}; rng = random.Random(2032)
mine = {i: SP.rx_value(int(I[i]["answer"]), I[i]["problem"], rng) for i in sorted(I)}
old = {r["item_id"]: r for r in csv.DictReader(open("acl/v2/items/rx_values.csv", encoding="utf-8"))}
same = sum(str(mine[i] if mine[i] is not None else "") == old[i]["rx_value"].strip() for i in mine if old[i]["checked"].strip() != "replaced")
need = sum(r["checked"].strip() != "replaced" for r in old.values())
assert len(mine) == 120 and same == need, (same, need)

s = SP.Seen(); base = "Tom has 12 apples and gives 5 apples to his friend Anna. How many apples does Tom have left after giving them away?"
s.add(base)
assert s.why(base.replace("  ", " ") + "\n") == "same_text"
assert s.why(base + " Explain.") == "near_duplicate"
assert s.why(base.replace("12", "31").replace("5", "8")) in ("near_duplicate", "near_duplicate_numbers_masked")
assert s.why("A train travels 60 miles per hour for 3 hours. How far does it travel in total during the trip?") is None
assert SP.text_reject({"answer": "7", "problem": "Find x if 3x = 21 and x is less than 10."}) is None
assert SP.text_reject({"answer": "7", "problem": "If a is 7, what is a?"}) and SP.text_reject({"answer": "07", "problem": "Find x."})
texts, rows, files = SP.excluded()
assert {v["problem"] for v in C.items().values()} <= texts and {v["bigmath_row"] for v in C.items().values()} <= rows
assert "milestone/archive/run_192/pilot_items.jsonl" in files and "milestone/archive/bigmath/bigmath_candidates.jsonl" in files

f = SP.OUT / "train_problems.jsonl"
if f.exists():
    recs = C.read_jsonl(f); seen = SP.Seen()
    for t in texts: seen.add(t)
    for r in recs:
        assert seen.why(r["problem"]) is None and r["bigmath_row"] not in rows, r["item_id"]
        seen.add(r["problem"])
        assert (r["solve_rate"] >= .8) if r["group"] == "easy" else (r["solve_rate"] <= .02)
        assert SP.text_reject(r) is None
    n = [sum(r["group"] == g for r in recs) for g in ("easy", "hard")]
    assert n == [300, 100] and len({r["item_id"] for r in recs}) == 400
    for r in csv.DictReader(open(SP.OUT / "train_rx.csv")):
        assert r["checked"] == "unchecked" and (not r["rx_value"] or r["rx_value"] != r["answer"])
    print("written file checked")
print("sample_problems ok")
