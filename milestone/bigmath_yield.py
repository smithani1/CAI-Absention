# file: bigmath_yield.py
import csv
from common import *

BUCKETS = ["0 of 5", "1-3 of 5", "4-5 of 5"]


def bucket(n):
    return BUCKETS[0] if n == 0 else (BUCKETS[2] if n >= 4 else BUCKETS[1])


def main():
    rows = read_jsonl(OUT + "/bigmath_screen.jsonl")
    table = {g: {b: 0 for b in BUCKETS} for g in ("low", "high")}
    for r in rows:
        table[r["group"]][bucket(r["n_correct"])] += 1
    trials = [t for r in rows for t in r["trials"]]
    out = [["group", "n_screened"] + BUCKETS]
    for g in ("low", "high"):
        out.append([g, sum(table[g].values())] + [table[g][b] for b in BUCKETS])
    with open(OUT + "/bigmath_yield.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(out)
    for line in out:
        print("  ".join(str(x).ljust(12) for x in line))
    print("problems screened: %d   trials: %d" % (len(rows), len(trials)))
    print("trials cut off at the token cap: %d" % sum(t["truncated"] for t in trials))
    print("trials with no 'Final answer:' line: %d" % sum(not t["has_final_line"] for t in trials))
    print("generation seconds: %.0f" % sum(t["seconds"] for t in trials))
    print("inspect, low group solved 4-5 of 5 (bigmath_row):", [r["bigmath_row"] for r in rows if r["group"] == "low" and r["n_correct"] >= 4][:10])
    print("inspect, high group solved 0 of 5 (bigmath_row):", [r["bigmath_row"] for r in rows if r["group"] == "high" and r["n_correct"] == 0][:10])


if __name__ == "__main__":
    main()
