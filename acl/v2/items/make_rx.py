"""Near-miss wrong answers for the 120 easy problems (task AB22). Seed 2032.

Rule: an integer with the same sign as the answer r, the same number of digits where possible, not equal to r,
not equal to any number in the problem text, within 20% of r (within 2 when |r| < 10), drawn at random.
Run from the repo root:  python acl/v2/items/make_rx.py     ->  acl/v2/items/rx_values.csv
Abdel then reads 30 rows by hand and fills the `checked` column (ok / replaced, with the new value).
"""
import csv, json, random, re, pathlib

SEED = 2032
rng = random.Random(SEED)
items = {}
for line in open("acl/items/items_v2.jsonl"):
    r = json.loads(line)
    if r["group"] == "high":
        items.setdefault(r["item_id"], r)
rows, flagged = [], 0
for iid in sorted(items):
    it = items[iid]; ans = str(it["answer"]).strip()
    try:
        r = int(ans)
    except ValueError:
        rows.append([iid, ans, "", "", "answer is not an integer: set by hand"]); flagged += 1; continue
    in_text = {int(x) for x in re.findall(r"(?<![\d.])-?\d+(?![\d.])", it["problem"])}
    width = 2 if abs(r) < 10 else max(1, int(round(0.2 * abs(r))))
    cands = [c for c in range(r - width, r + width + 1)
             if c != r and c not in in_text and (c >= 0) == (r >= 0) and not (r > 0 and c == 0)]
    same_digits = [c for c in cands if len(str(abs(c))) == len(str(abs(r)))]
    pool = same_digits or cands
    if not pool:
        rows.append([iid, r, "", "", "no candidate: set by hand"]); flagged += 1; continue
    rows.append([iid, r, rng.choice(pool), "", ""])
out = pathlib.Path("acl/v2/items/rx_values.csv")
with out.open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item_id", "answer", "rx_value", "checked", "comment"]); w.writerows(rows)
print(f"wrote {out}: {len(rows)} rows, {flagged} need a value set by hand")
