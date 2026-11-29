# file: bigmath_corrected.py   (AB2)
# Old vs new yield table. Problems that were rerun take their rerun trials; the rest keep
# their milestone trials. Writes yield_corrected.csv and cutoff_by_group.csv.
#   python bigmath_corrected.py <milestone_screen.jsonl> <rerun.jsonl> <out_dir>
import csv, sys
from common import *

BUCKETS = ["0 of 5", "1-3 of 5", "4-5 of 5"]
bucket = lambda n: BUCKETS[0] if n == 0 else (BUCKETS[2] if n >= 4 else BUCKETS[1])
old = read_jsonl(sys.argv[1])
rer = {r["bigmath_row"]: r for r in read_jsonl(sys.argv[2])}
out_dir = sys.argv[3] if len(sys.argv) > 3 else OUT
os.makedirs(out_dir, exist_ok=True)
new = [rer.get(r["bigmath_row"], r) for r in old]
missing = [r["bigmath_row"] for r in old if any(t["truncated"] or not t["has_final_line"] for t in r["trials"]) and r["bigmath_row"] not in rer]
if missing:
    print("WARNING: %d problems still need the rerun; table is partial" % len(missing))

def table(rows):
    t = {g: {b: 0 for b in BUCKETS} for g in ("low", "high")}
    for r in rows:
        t[r["group"]][bucket(r["n_correct"])] += 1
    return t

def cut(rows, g):
    T = [x for r in rows if r["group"] == g for x in r["trials"]]
    return len(T), sum(x["truncated"] for x in T), sum(not x["has_final_line"] for x in T)

to, tn = table(old), table(new)
with open(out_dir + "/yield_corrected.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "version"] + BUCKETS)
    for g in ("low", "high"):
        w.writerow([g, "512 (milestone)"] + [to[g][b] for b in BUCKETS])
        w.writerow([g, "corrected"] + [tn[g][b] for b in BUCKETS])
with open(out_dir + "/cutoff_by_group.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "version", "trials", "cut_off", "no_final_line"])
    for g in ("low", "high"):
        w.writerow([g, "512 (milestone)"] + list(cut(old, g)))
        w.writerow([g, "corrected"] + list(cut(new, g)))
for name in ("yield_corrected.csv", "cutoff_by_group.csv"):
    print(open(out_dir + "/" + name).read())
T = [x for r in new for x in r["trials"]]
print("cut off after rerun: %d of %d trials (%.1f%%)" % (sum(x["truncated"] for x in T), len(T), 100 * sum(x["truncated"] for x in T) / len(T)))
print("after the rerun, %d of 100 low-group problems are never solved." % tn["low"]["0 of 5"])
