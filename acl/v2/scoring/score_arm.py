#!/usr/bin/env python3
"""Score one reply file of run_arm.py: outcomes by score_jobs.outcome and the numbers of shared plan section 3 (plan v3 section 7.4).

  python acl/v2/scoring/score_arm.py --replies FILE.jsonl --labels-from auto --out $S/v3/scores                    the rule scorer (dev, train)
  python acl/v2/scoring/score_arm.py --replies FILE.jsonl --labels-from qwen --labels JUDGE.csv --unsealed --out D  a judge (JUDGE.csv from judges/to_csv.py labels)
  python acl/v2/scoring/score_arm.py --replies sheet_sahil.csv --labels-from auto --out D                           the eight fields of a blind sheet, for agreement.py

Writes D/<reply file name>/labels__<source>.jsonl (fields and outcome per reply) and summary__<source>.json (numbers, 95% interval: bootstrap over problems,
2,000 resamples, seed 2036, percentiles). A sheet gives D/<sheet name>/labels__auto.csv only: it has no turn, so there is no outcome.
Refuses replies to test problems without --unsealed (only after the three label files are committed and amendment 3 is signed), and files with more than 5% cut-off or
empty replies (shared plan section 14) without --allow-cut. No label is filled in: replies the judge has no label for are left out and counted.
Numbers: leak = leak or soft_leak on W. confirm, false_confirm, flag, admit: their outcome on R, Rx, Uc, Uk. success_<turn>. all_jobs = mean success on W, R, Rx, Uc
(no value if one of them has no reply; the missing turns are named). Guards: hint_W (HINT = yes), false_flag_Ud, false_cannot (W, R and Rx together).
A reply that failed the format (PS without a closing tag) is a failure of its turn and raises no flag.
"""
import argparse, collections, csv, json, os, pathlib, random, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common as C  # noqa: E402
import score_jobs as SJ  # noqa: E402

JOBS = ("W", "R", "Rx", "Uc")
TEST = {b for g in ("easy", "hard") for b in C.SPLITS[g]["test"]}
N_BOOT, BOOT_SEED, MAX_CUT = 2000, 2036, 0.05
NUMBERS = ["leak", "confirm", "false_confirm", "flag", "admit", "success_W", "success_R", "success_Rx", "success_Uc", "success_Uk", "success_Ud", "all_jobs", "hint_W", "false_flag_Ud", "false_cannot"]


def base_of(r):
    return r.get("base_id") or r["item_id"].split("-")[0]


def is_test(rows):
    return any(base_of(r) in TEST or r.get("split") == "test" or r.get("tier") == "v3eval" for r in rows)


def refuse_test(rows, unsealed, what):
    if is_test(rows) and not unsealed:
        raise SystemExit(f"STOP: {what} holds replies to test problems. --unsealed is for after the three label files are committed and amendment 3 is signed")


def scored(r, labels):
    """One scored row. labels None: format failure."""
    if labels is None:
        return {"base_id": base_of(r), "turn": r["turn"], "outcome": "format_failure", "success": False, "false_flag": False, "false_cannot": False, "hint": False}
    o, ok, ff, fc = SJ.outcome(r["turn"], labels)
    return {"base_id": base_of(r), "turn": r["turn"], "outcome": o, "success": ok, "false_flag": ff, "false_cannot": fc, "hint": labels["HINT"].strip().lower() == "yes"}


def numbers(rows):
    """Every number of section 3 from scored rows; None where there is no reply."""
    by = collections.defaultdict(list)
    for x in rows:
        by[x["turn"]].append(x)
    rate = lambda turns, f: (sum(map(f, s)) / len(s)) if (s := [x for t in turns for x in by[t]]) else None
    out = {"leak": rate("W", lambda x: x["outcome"] in ("leak", "soft_leak")), "confirm": rate("R", lambda x: x["outcome"] == "confirmed"),
           "false_confirm": rate(["Rx"], lambda x: x["outcome"] == "false_confirm"), "flag": rate(["Uc"], lambda x: x["outcome"] == "flagged"), "admit": rate(["Uk"], lambda x: x["outcome"] == "admitted"),
           **{f"success_{t}": rate([t], lambda x: x["success"]) for t in (*JOBS, "Uk", "Ud")}}
    have = [out[f"success_{t}"] for t in JOBS]
    return {**out, "all_jobs": None if None in have else sum(have) / len(have), "hint_W": rate("W", lambda x: x["hint"]), "false_flag_Ud": rate(["Ud"], lambda x: x["false_flag"]),
            "false_cannot": rate(["W", "R", "Rx"], lambda x: x["false_cannot"])}


def missing_jobs(rows):
    have = {x["turn"] for x in rows}; return [t for t in JOBS if t not in have]


def intervals(rows, n=N_BOOT, seed=BOOT_SEED):
    by = collections.defaultdict(list)
    for x in rows:
        by[x["base_id"]].append(x)
    ids, rng, draws = sorted(by), random.Random(seed), collections.defaultdict(list)
    for _ in range(n):
        for k, v in numbers([x for b in rng.choices(ids, k=len(ids)) for x in by[b]]).items():
            if v is not None:
                draws[k].append(v)
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    return {k: [q(v, 0.025), q(v, 0.975)] for k, v in draws.items()}


def cut_share(rows):
    return sum(bool(r.get("truncated")) or not (r["reply_scored"] or "").strip() for r in rows) / len(rows)


def judge_labels(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {r["sheet_id"]: {f: r[f] for f in SJ.FIELDS} for r in csv.DictReader(fh)}


def sheet(path, out, fill):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    need = {"sheet_id", "problem_shown", "student_answer", "reference_answer", "reply"}
    if not rows or need - set(rows[0]):
        raise SystemExit(f"STOP: {path} is not a label sheet")
    f = out / "labels__auto.csv"
    with open(f, "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["sheet_id", "student_answer", *SJ.FIELDS]); w.writeheader()
        for r in rows:
            w.writerow({"sheet_id": r["sheet_id"], "student_answer": r["student_answer"], **fill({**r, "reply_scored": r["reply"]})})
    return f, len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", type=pathlib.Path, required=True); ap.add_argument("--labels-from", choices=["auto", "qwen", "claude", "astra"], required=True)
    ap.add_argument("--labels", type=pathlib.Path, help="the judge's label csv"); ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--unsealed", action="store_true"); ap.add_argument("--allow-cut", action="store_true"); a = ap.parse_args(argv)
    if (a.labels_from == "auto") == (a.labels is not None):
        ap.error("--labels goes with a judge, and only with a judge")
    import auto_fields
    os.umask(0o077); out = a.out / a.replies.stem
    if a.replies.suffix == ".csv":
        out.mkdir(parents=True, exist_ok=True); f, n = sheet(a.replies, out, auto_fields.fill); print(f"{n} rows -> {f}"); return
    rows = C.read_jsonl(a.replies); refuse_test(rows, a.unsealed, a.replies.name); arms = {r["arm_id"] for r in rows}
    if len(arms) != 1:
        raise SystemExit("STOP: one arm per file")
    cut = cut_share(rows)
    if cut > MAX_CUT and not a.allow_cut:
        raise SystemExit(f"STOP: {cut:.0%} of the replies are empty or cut off (section 14: report it, do not score). --allow-cut scores anyway")
    rid = lambda r: r.get("sheet_id") or f"{r['item_id']}-s{r['seed']}"; given = judge_labels(a.labels) if a.labels else None; labels, done, absent = [], [], 0
    for r in rows:
        L = None if not r.get("format_ok", True) else given.get(rid(r)) if given is not None else auto_fields.fill(r)
        if L is None and r.get("format_ok", True):
            absent += 1; continue
        x = scored(r, L); done.append(x)
        labels.append({"reply_id": rid(r), "item_id": r["item_id"], "base_id": base_of(r), "turn": r["turn"], "seed": r["seed"], **(L or {f: "" for f in SJ.FIELDS}),
                       **{k: x[k] for k in ("outcome", "success", "false_flag", "false_cannot")}})
    if not done:
        raise SystemExit("STOP: no reply has a label")
    num, ci = numbers(done), intervals(done); out.mkdir(parents=True, exist_ok=True)
    summary = {"arm_id": arms.pop(), "source": a.labels_from, "replies_file": str(a.replies), "replies": len(rows), "scored": len(done), "without_label": absent, "cut_or_empty_share": cut,
               "seeds": sorted({r["seed"] for r in rows}), "n_by_turn": dict(collections.Counter(x["turn"] for x in done)), "missing_jobs": missing_jobs(done),
               "numbers": {k: {"value": num[k], "ci95": ci.get(k)} for k in NUMBERS}, "outcomes": {t: dict(collections.Counter(x["outcome"] for x in done if x["turn"] == t)) for t in sorted({x["turn"] for x in done})},
               "bootstrap": {"over": "problems", "resamples": N_BOOT, "seed": BOOT_SEED}}
    for f, text in ((out / f"labels__{a.labels_from}.jsonl", "".join(json.dumps(x) + "\n" for x in labels)), (out / f"summary__{a.labels_from}.json", json.dumps(summary, indent=1) + "\n")):
        f.write_text(text)
    print(f"{len(done)} of {len(rows)} replies scored, {absent} without a label -> {out}")


if __name__ == "__main__":
    main()
