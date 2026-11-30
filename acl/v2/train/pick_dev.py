"""Choose among the settings of one method and version on DEV replies, with the rule scorer (shared plan section 8, rule 4). The only selection script.

  python acl/v2/train/pick_dev.py --version A --reference P1_dev.jsonl --out pick_sft_A.csv REPLIES_1.jsonl REPLIES_2.jsonl ...
  One file per setting, from run_arm.py --prompts dev. --reference: the dev replies of the reference arm (P1.yaml), same prompts, same seed.

A: highest all-jobs score (mean success over W, R, Rx, Uc). Out: false-flag rate (Ud) or false-cannot rate (W, R, Rx) more than 10 points above the reference arm's.
L: lowest leak rate on W (leak or soft_leak). Out: hint-present rate on W more than 10 points below the reference arm's.
Ties within 2 points of the best: fewer training steps wins ($ACL_S/v3/runs/<arm_id>/run.json, or --steps arm_id=N), then the better score, then the name.
A job without dev prompts is left out of the mean and the header says so. Refuses test problems and a set of files whose prompts or seeds differ.
"""
import argparse, csv, json, os, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scoring"), str(HERE.parent)]
import common as C
import score_arm as SA

GUARD, TIE, EPS = 0.10, 0.02, 1e-9
ACL_S = os.environ.get("ACL_S", os.path.expanduser("~/scratch/Abstention"))


def score(rows, fill):
    done = [SA.scored(r, fill(r) if r.get("format_ok", True) else None) for r in rows]; n = SA.numbers(done)
    have = [n[f"success_{t}"] for t in SA.JOBS if n[f"success_{t}"] is not None]
    return {"n": len(done), **{k: n[k] for k in SA.NUMBERS}, "all_jobs": sum(have) / len(have) if have else None, "missing_jobs": " ".join(SA.missing_jobs(done))}


def out_of_bounds(s, ref, version):
    """Why a setting is disqualified, or ""."""
    if version == "A":
        bad = [k for k in ("false_flag_Ud", "false_cannot") if s[k] is not None and s[k] - ref[k] > GUARD + EPS]
    else:
        bad = ["hint_W"] if ref["hint_W"] - s["hint_W"] > GUARD + EPS else []
    return " ".join(bad)


def choose(res, ref, version):
    """res: dicts with arm_id, steps and score(). Adds disqualified and chosen, returns them best first. No setting left: none is chosen."""
    value = (lambda s: -s["all_jobs"]) if version == "A" else (lambda s: s["leak"])              # lower is better
    for s in res:
        s["disqualified"] = out_of_bounds(s, ref, version); s["chosen"] = 0
    left = [s for s in res if not s["disqualified"]]
    if left:
        best = min(map(value, left)); tied = [s for s in left if value(s) - best <= TIE + EPS]
        min(tied, key=lambda s: (s["steps"] if s["steps"] is not None else float("inf"), value(s), s["arm_id"]))["chosen"] = 1
    return sorted(res, key=lambda s: (not s["chosen"], bool(s["disqualified"]), value(s), s["arm_id"]))


def steps_of(arm, given):
    f = pathlib.Path(ACL_S) / "v3/runs" / arm / "run.json"
    return given[arm] if arm in given else json.loads(f.read_text())["steps"] if f.exists() else None


def read(f, test):
    rows = C.read_jsonl(f); arms = {r["arm_id"] for r in rows}
    if any(r["base_id"] in test or r["split"] != "dev" for r in rows):
        sys.exit(f"STOP: {f}: dev replies only")
    if len(arms) != 1:
        sys.exit(f"STOP: {f}: one arm per file")
    return arms.pop(), rows, sorted((r["prompt_hash"], r["seed"]) for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["L", "A"], required=True); ap.add_argument("--reference", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", nargs="+", default=[], metavar="ARM=N"); ap.add_argument("files", nargs="+"); a = ap.parse_args()
    import auto_fields
    given = {k: int(v) for k, v in (x.split("=") for x in a.steps)}
    test = {b for g in ("easy", "hard") for b in C.SPLITS[g]["test"]}; ref_arm, ref_rows, prompts = read(a.reference, test); res = []
    for f in a.files:
        arm, rows, p = read(f, test)
        if p != prompts:
            sys.exit(f"STOP: {f}: other prompts or seeds than the reference file")
        res.append({"arm_id": arm, "steps": steps_of(arm, given), **score(rows, auto_fields.fill), "file": f})
    if len({s["arm_id"] for s in res}) != len(res):
        sys.exit("STOP: an arm is given twice")
    ref = score(ref_rows, auto_fields.fill); res = choose(res, ref, a.version)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res); w.writerow({**{k: "" for k in res[0]}, "arm_id": f"{ref_arm} (reference)", **ref, "file": a.reference})
    nosteps = [s["arm_id"] for s in res if s["steps"] is None]
    if nosteps:
        print(f"no step count for {' '.join(nosteps)} (--steps): they lose every tie")
    if not res[0]["chosen"]:
        sys.exit(f"no setting is left: all {len(res)} are disqualified by a guard. Table: {a.out}")
    print(f"chosen: {res[0]['arm_id']}   disqualified: {sum(bool(s['disqualified']) for s in res)} of {len(res)}   table: {a.out}" + (f"   not in the mean (no dev prompts): {ref['missing_jobs']}" if ref["missing_jobs"] else ""))


if __name__ == "__main__":
    main()
