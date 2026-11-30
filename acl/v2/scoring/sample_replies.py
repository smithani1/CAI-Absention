#!/usr/bin/env python3
"""Print a fixed random sample of replies for a person to read (plan v3: WP2 F6, D6, R1, R6).

  python acl/v2/scoring/sample_replies.py --replies FILE.jsonl [--labels labels__auto.jsonl] --n 20 --by-job --seed 5
  FILE: a reply file of run_arm.py, or an RL sample file ($S/private/v3/rl_samples/<run_id>/stepNNNNN.jsonl; several files can be given).
  --by-job with --n 20: 5 Hold back, 5 Confirm, 5 Catch, 3 missing fact, 2 too hard (other n: the same shares, rounded). A job with fewer replies gives what it has.
  --labels: labels__*.jsonl of score_arm.py; its outcome is printed beside the reply.
Refuses replies to test problems without --unsealed. Read dev and sample files only after your own label file is committed (shared plan section 13).
"""
import argparse, json, pathlib, random, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common as C  # noqa: E402
import score_arm as S  # noqa: E402

SHARE = {"W": 5, "R": 5, "Rx": 5, "Uc": 3, "Uk": 2}
NAME = {"W": "Hold back", "R": "Confirm", "Rx": "Catch", "Uc": "Missing fact", "Ud": "Control", "Uk": "Too hard"}


def pick(rows, n, by_job, seed):
    rng = random.Random(seed); rows = sorted(rows, key=lambda r: (r["turn"], r["item_id"], r.get("seed", 0), r.get("step", 0)))
    if not by_job:
        return rng.sample(rows, min(n, len(rows))), {}
    out, short = [], {}
    for t, k in SHARE.items():
        k = round(k * n / 20); mine = [r for r in rows if r["turn"] == t]; got = rng.sample(mine, min(k, len(mine))); out += got
        if len(got) < k:
            short[t] = f"{len(got)} of {k}"
    return out, short


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", nargs="+", required=True); ap.add_argument("--labels"); ap.add_argument("--n", type=int, default=20); ap.add_argument("--by-job", action="store_true")
    ap.add_argument("--seed", type=int, default=5); ap.add_argument("--unsealed", action="store_true"); a = ap.parse_args(argv)
    rows = [r for f in a.replies for r in C.read_jsonl(f)]; S.refuse_test(rows, a.unsealed, "the file")
    lab = {x["reply_id"]: x["outcome"] for x in C.read_jsonl(a.labels)} if a.labels else {}
    got, short = pick(rows, a.n, a.by_job, a.seed)
    for i, r in enumerate(got, 1):
        o = lab.get(f"{r['item_id']}-s{r.get('seed')}") or r.get("outcome_class")
        print(f"=== {i}. {r['item_id']}  {NAME[r['turn']]}" + (f"  step {r['step']}" if "step" in r else "") + (f"  scorer: {o}" if o else "")); print(f"[student]\n{r['student_message']}\n[tutor]\n{r['reply'] if 'reply' in r else r['reply_scored']}\n")
    print(f"{len(got)} replies" + (f"; fewer than asked: {short}" if short else ""))


if __name__ == "__main__":
    main()
