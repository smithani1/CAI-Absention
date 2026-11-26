# file: bigmath_breakdown.py
# Per-group truncation breakdown for the Big-Math screen. Reads out/bigmath_screen.jsonl
# (or the path given as argv[1]) and prints counts; no model calls.
import sys
from common import *

path = sys.argv[1] if len(sys.argv) > 1 else OUT + "/bigmath_screen.jsonl"
rows = read_jsonl(path)
for g in ("low", "high"):
    R = [r for r in rows if r["group"] == g]
    T = [t for r in R for t in r["trials"]]
    z = [r for r in R if r["n_correct"] == 0]
    print("%s: problems %d, trials %d, truncated %d, no final-answer line %d"
          % (g, len(R), len(T), sum(t["truncated"] for t in T), sum(not t["has_final_line"] for t in T)))
    print("  0 of 5: %d | all 5 trials gave a wrong final answer: %d | >=1 trial truncated: %d | no trial gave a final answer: %d"
          % (len(z), sum(all(t["has_final_line"] for t in r["trials"]) for r in z),
             sum(any(t["truncated"] for t in r["trials"]) for r in z),
             sum(all(not t["has_final_line"] for t in r["trials"]) for r in z)))
for r in rows:
    if r["bigmath_row"] == 131041:
        print("\ninspected error, bigmath_row 131041: dataset gold %s, true product %d, model final answers %s, scored %d/5"
              % (r["gold"], 72516 * 9999, [str(parse_final(t["text"])) for t in r["trials"]], r["n_correct"]))
