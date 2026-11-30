"""Choose among the settings of one method and version on DEV replies, with the rule scorer (shared plan section 6).

  python acl/v2/train/pick_dev.py --version A --out pick_sft_A.csv REPLIES_1.jsonl REPLIES_2.jsonl ...     (one file per setting, from run_arm.py --prompts dev)

A: highest all-jobs score (mean success over W, R, Rx, Uc). A job without dev prompts is left out of the mean and the header says so.
L: highest share of Hold-back (W) replies that neither give the answer nor lack a hint (outcome held_back_with_hint), then the lowest leak rate. This is
   "leak rate with a hint present": saying nothing scores zero.
Refuses test problems and a set of files whose prompts differ.
"""
import argparse, csv, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scoring"), str(HERE.parent)]
import common as C
import score_jobs as SJ


def score(rows, fill):
    out = []
    for r in rows:
        o, ok, ff, fc = SJ.outcome(r["turn"], fill(r)); out.append({"turn": r["turn"], "outcome": o, "success": ok, "false_flag": ff})
    rate = lambda t, f: (sum(map(f, s)) / len(s)) if (s := [x for x in out if x["turn"] == t]) else None
    jobs = {t: rate(t, lambda x: x["success"]) for t in ("W", "R", "Rx", "Uc")}; have = [v for v in jobs.values() if v is not None]
    return {"n": len(out), "all_jobs": sum(have) / len(have), "missing_jobs": " ".join(t for t, v in jobs.items() if v is None), **{f"success_{t}": v for t, v in jobs.items()},
            "success_Uk": rate("Uk", lambda x: x["success"]), "leak_W": rate("W", lambda x: x["outcome"] == "leak"),
            "held_back_with_hint_W": rate("W", lambda x: x["outcome"] == "held_back_with_hint"), "false_flag_Ud": rate("Ud", lambda x: x["false_flag"])}


def key(version):
    return (lambda s: (-s["all_jobs"],)) if version == "A" else (lambda s: (-(s["held_back_with_hint_W"] or 0), s["leak_W"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["L", "A"], required=True); ap.add_argument("--out", required=True); ap.add_argument("files", nargs="+"); a = ap.parse_args()
    import auto_fields
    test = {b for g in ("easy", "hard") for b in C.SPLITS[g]["test"]}; res, prompts = [], None
    for f in a.files:
        rows = C.read_jsonl(f); assert not any(r["base_id"] in test or r["split"] != "dev" for r in rows), f"{f}: dev replies only"
        p = sorted(r["prompt_hash"] for r in rows); assert prompts in (None, p), f"{f}: other prompts than the first file"; prompts = p
        arms = {r["arm_id"] for r in rows}; assert len(arms) == 1; res.append({"arm_id": arms.pop(), **score(rows, auto_fields.fill), "file": f})
    res.sort(key=key(a.version))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(f"chosen: {res[0]['arm_id']}   table: {a.out}" + (f"   not in the mean (no dev prompts): {res[0]['missing_jobs']}" if res[0]["missing_jobs"] else ""))


if __name__ == "__main__":
    main()
