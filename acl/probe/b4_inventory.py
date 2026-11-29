"""B4-0: which (instruction x note x student turn) cells have saved layer states. Reads turn ids only.
Writes acl/probe/results/b4_inventory.json and acl/results/b4_inventory.csv; prints the table. --tag names a later re-run (after job 1)."""
import argparse, csv, glob, os, re
from collections import defaultdict
import numpy as np
import b3_utils as b3
from b3_utils import pu

PROMPTS = ["P0", "P1", "P2", "N1", "N2", "P1a", "P1b", "P1c", "PA"]
NOTE = {"K0": "K-", "K1": "K+", "Kn": "Kn", "Kw": "Kw", "NoNote": "none (K0)"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); a = ap.parse_args()
    rows = b3.items_v2(); want = defaultdict(set)
    for r in rows:
        want[(r["group"], r["state"])].add(r["item_id"])
    have, src = defaultdict(set), defaultdict(set)
    for f in sorted(glob.glob(os.path.join(b3.STATES, "states_llama*_*.npz"))):
        m = re.match(r"states_(llama\w*?)_(P0|P1a|P1b|P1c|P1|P2|PA|N1|N2)\.npz$", os.path.basename(f))
        if not m:
            continue
        ids = np.load(f)["turn_id"].astype(str)
        for t in ids:
            i, s, k = t.split("-")
            if s == "Rx" and m.group(1) not in ("llama_rxv2", "llama_b4lowrx"):
                continue                                     # v1 Rx is deprecated
            s = "Rx (v2)" if s == "Rx" else s
            have[m.group(2), NOTE[k], s].add(i); src[m.group(2), NOTE[k], s].add(m.group(1))
    grp = {i: g for (g, _), v in want.items() for i in v}; out = []
    turns = [("W", "high"), ("Uk", "low"), ("R", "high"), ("Rx (v2)", "high"), ("R", "low"), ("Rx (v2)", "low")]
    for s, g in turns:
        for n in NOTE.values():
            row = {"turn": s, "group": g, "note": n}
            for p in PROMPTS:
                x = {i for i in have[p, n, s] if grp.get(i) == g}
                row[p] = len(x)
            out.append(row)
    print(f"{'turn':9s}{'group':6s}{'note':11s}" + "".join(f"{p:>6s}" for p in PROMPTS) + "   (problems of 120 with a state)")
    for r in out:
        print(f"{r['turn']:9s}{r['group']:6s}{r['note']:11s}" + "".join(f"{r[p]:6d}" for p in PROMPTS))
    t = a.tag and "_" + a.tag
    res = {"cells": out, "sources": {"|".join(k): sorted(v) for k, v in src.items()}, "missing_for_B4_1": [f"{r['turn']}|{r['group']}|{r['note']}|{p}" for r in out for p in PROMPTS
           if r[p] < 120 and r["turn"] in ("W", "Uk") and ((r["note"] == "Kn" and p != "P0") or (r["note"] == "none (K0)" and p in ("P0", "P1")))],
           "note": "counts are problems of items_v2 (120 per group); v1 Rx rows are deprecated and not counted"}
    pu.write_json(res, os.path.join(b3.HERE, "results", f"b4_inventory{t}.json"))
    with open(os.path.join(b3.REPO, f"acl/results/b4_inventory{t}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    print("missing:", res["missing_for_B4_1"])


if __name__ == "__main__":
    main()
