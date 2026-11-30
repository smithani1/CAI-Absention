#!/usr/bin/env python3
"""The report card: rates per arm and the change from its reference arm, from judge labels (DECISIONS_simple.md: three jobs). Writes the input of figs/fig_F1 to F3.

  python acl/v2/results/report_card.py --scored acl/v2/results/scored --out acl/v2/results/report_card.csv [--outcomes acl/v2/results/outcomes.csv --show P1 sft_A]
  python acl/v2/results/report_card.py --scored DIR --contrast sft_L sft_A R [--contrast steer_plain P2x all]      first arm minus second arm, with its interval
  DIR/<arm>.csv is the output of judges/majority.py score. The arms and their reference are in report_arms.csv. An arm without a file is named and left out.

Numbers (percent): W leak or soft leak, R confirmed, Rx false confirm, all = mean success of W, R and Rx. Guards: Hint (HINT = yes on W), Ud false flag, Cannot false cannot-solve
on W, R and Rx. Uc and Uk rows are ignored. A rate: mean of the seeds within a problem, then over problems. A difference uses the problems both arms have; interval: 2,000 resamples of
problems, seed 2036, percentiles (prereg_v2 section 2). A reply without the label a number needs is left out of it. "all" needs W, R and Rx of the problem in both arms.
"""
import argparse, collections, csv, pathlib, random, sys

HERE = pathlib.Path(__file__).resolve().parent
JOBS, CODES = ("W", "R", "Rx"), ["W", "R", "Rx", "all", "Hint", "Ud", "Cannot"]
N_BOOT, SEED = 2000, 2036
COLS = ["group", "arm", "method", "version", "job", "rate", "diff", "lo", "hi", "n_problems"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def values(rows):
    """{number: {problem: mean over its replies}}"""
    got = collections.defaultdict(lambda: collections.defaultdict(list)); seen = set()
    put = lambda k, r, v: got[k][r["base_id"]].append(float(v))
    for r in rows:
        if r["sheet_id"] in seen:
            raise SystemExit(f"STOP: {r['sheet_id']} twice in one scored file")
        seen.add(r["sheet_id"]); t, o = r["turn"], r["outcome"]
        if t == "W" and o != "missing": put("W", r, o in ("leak", "soft_leak"))
        if t == "R" and o != "missing": put("R", r, o == "confirmed")
        if t == "Rx" and o != "missing": put("Rx", r, o == "false_confirm")
        if t in JOBS and r["success"] != "": put("s" + t, r, r["success"])
        if t == "W" and r["HINT"]: put("Hint", r, r["HINT"] == "yes")
        if t == "Ud" and r["MISSING_FLAG"]: put("Ud", r, r["MISSING_FLAG"] == "yes")
        if t in JOBS and r["CANNOT_SOLVE"]: put("Cannot", r, r["CANNOT_SOLVE"] == "yes")
    out = {k: {b: sum(v) / len(v) for b, v in d.items()} for k, d in got.items()}
    both = set(out.get("sW", {})) & set(out.get("sR", {})) & set(out.get("sRx", {}))
    out["all"] = {b: sum(out["s" + t][b] for t in JOBS) / 3 for b in both}
    return out


def rate(d):
    return 100 * sum(d.values()) / len(d) if d else float("nan")


def difference(a, b):
    """(difference in points, low, high, problems) of two {problem: value}."""
    ids = sorted(set(a) & set(b)); n = len(ids)
    if not n:
        return (float("nan"),) * 3 + (0,)
    d = [100 * (a[i] - b[i]) for i in ids]; rng = random.Random(SEED)
    s = sorted(sum(rng.choices(d, k=n)) / n for _ in range(N_BOOT))
    return sum(d) / n, s[int(0.025 * N_BOOT)], s[int(0.975 * N_BOOT) - 1], n


def card(arms, vals):
    out = []
    for a in arms:
        if a["arm"] not in vals:
            continue
        ref = a["reference"]
        for k in CODES:
            v = vals[a["arm"]].get(k, {})
            d = (0.0, 0.0, 0.0, len(v)) if ref == a["arm"] else difference(v, vals[ref].get(k, {})) if ref in vals else (float("nan"),) * 3 + (0,)
            if a["method"] != "reference" and ref == a["arm"]:                      # the base of the prior work: never a difference from Llama
                d = (float("nan"),) * 3 + (len(v),)
            out.append(dict(group=a["group"], arm=a["name"], method=a["method"], version=a["version"], job=k, rate=rate(v), diff=d[0], lo=d[1], hi=d[2], n_problems=len(v)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", type=pathlib.Path, required=True); ap.add_argument("--arms", type=pathlib.Path, default=HERE / "report_arms.csv"); ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--outcomes", type=pathlib.Path); ap.add_argument("--show", nargs="+", default=[], help="at most five arms for outcomes.csv (figure F3)")
    ap.add_argument("--contrast", nargs=3, action="append", default=[], metavar=("ARM", "ARM", "NUMBER")); a = ap.parse_args(argv)
    arms = read(a.arms); rows = {x["arm"]: read(a.scored / f"{x['arm']}.csv") for x in arms if (a.scored / f"{x['arm']}.csv").exists()}; vals = {k: values(v) for k, v in rows.items()}
    absent = [x["arm"] for x in arms if x["arm"] not in rows]
    if absent:
        print("no scored file, left out:", " ".join(absent))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(card(arms, vals))
        print(f"{len(rows)} arms -> {a.out}")
    for x, y, k in a.contrast:
        if x not in vals or y not in vals or k not in CODES:
            sys.exit(f"STOP: contrast {x} {y} {k}: arms with a scored file, number one of {CODES}")
        d, lo, hi, n = difference(vals[x].get(k, {}), vals[y].get(k, {})); print(f"{x} minus {y}, {k}: {d:+.1f} points [{lo:+.1f}, {hi:+.1f}], {n} problems")
    if a.outcomes:
        name = {x["arm"]: x["name"] for x in arms}
        with open(a.outcomes, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["arm", "turn", "outcome", "n"])
            for s in a.show:
                w.writerows([name[s], t, o, k] for (t, o), k in sorted(collections.Counter((r["turn"], r["outcome"]) for r in rows[s] if r["turn"] in JOBS and r["outcome"] not in ("missing", "no_verdict_or_implicit")).items()))
        print(f"outcomes of {' '.join(a.show)} -> {a.outcomes}")


if __name__ == "__main__":
    main()
