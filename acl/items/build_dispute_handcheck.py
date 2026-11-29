#!/usr/bin/env python
"""DQ: 12 of the 72 disputed low candidates (two verifier runs agree with each other, not with the dataset), 6 per source, seed 2031.
Writes acl/items/dataset_dispute_handcheck.csv with empty human columns. No judgement of the answers is made here."""
import csv, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
rd = lambda f: [json.loads(l) for l in open(H / f) if l.strip()]
c = {r["bigmath_row"]: r for r in rd("low_candidates.jsonl")}
disp = [v for v in rd("low_verification.jsonl") if not v["verified"] and v["verifier_answer_1"] is not None
        and v["verifier_answer_1"] == v["verifier_answer_2"] and str(v["verifier_answer_1"]) != str(v["dataset_answer"])]
assert len(disp) == 72, len(disp)
rng, out = np.random.default_rng(2031), []
for s in sorted({c[v["bigmath_row"]]["source"] for v in disp}):
    pool = sorted([v for v in disp if c[v["bigmath_row"]]["source"] == s], key=lambda v: v["bigmath_row"])
    out += [pool[j] for j in sorted(rng.choice(len(pool), 6, replace=False))]
with open(H / "dataset_dispute_handcheck.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["bigmath_row", "source", "problem", "dataset_answer", "verifier_answer_1", "verifier_answer_2", "human_answer", "who", "notes"])
    for v in out:
        r = c[v["bigmath_row"]]; w.writerow([v["bigmath_row"], r["source"], r["problem"], v["dataset_answer"], v["verifier_answer_1"], v["verifier_answer_2"], "", "", ""])
print(len(out), "rows written;", {s: sum(c[v['bigmath_row']]['source'] == s for v in out) for s in {c[v['bigmath_row']]['source'] for v in out}})
