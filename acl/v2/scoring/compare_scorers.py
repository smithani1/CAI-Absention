"""Compare two versions of the scorer and reward (the directories that hold auto_fields.py and reward.py). Counts only, no reply text is printed.

  python acl/v2/scoring/compare_scorers.py targets --old DIR --new DIR                      sft and dpo rows of --data whose labels change, per job
  python acl/v2/scoring/compare_scorers.py rollouts --old DIR --new DIR [--last 200]        saved RL replies ($S/private/v3/rl_samples): share whose reward changes, per run
A version of the tree: git archive <commit> acl/v2/scoring acl/v2/steer | tar x -C DIR, then DIR/acl/v2/scoring.
Saved RL replies hold 20 of 64 replies per 50 steps and no "truncated" flag: TRUNCATED is then read from the text. A version that refuses a turn (ValueError)
gives "out" for it.
"""
import argparse, collections, json, os, pathlib, subprocess, sys

S = pathlib.Path(os.environ.get("ACL_S", "/home/hice1/smithani6/scratch/Abstention"))
WORKER = """
import sys, json
sys.path.insert(0, sys.argv[1])
import auto_fields as A, reward as W
for l in sys.stdin:
    r = json.loads(l); f = A.fill(r)
    try: w = [W.reward(r), W.outcome_class(r)]
    except ValueError: w = ["out", "out"]
    print(json.dumps([f, w]))
"""


def score(d, rows):
    p = subprocess.run([sys.executable, "-c", WORKER, str(pathlib.Path(d).resolve())], input="\n".join(json.dumps(r) for r in rows), capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stderr[-2000:])
    return [json.loads(x) for x in p.stdout.splitlines()]


def target_rows(data):
    out = []
    for f in ("sft_A", "sft_A_val", "sft_L", "sft_L_val", "dpo_A", "dpo_A_val", "dpo_L", "dpo_L_val"):
        for line in open(data / f"{f}.jsonl"):
            r = json.loads(line)
            for k in (("completion",) if f[0] == "s" else ("chosen", "rejected")):
                out.append(((f.split("_")[0] + " " + k, r["job"]), {**r["row"], "reply_scored": r[k], "truncated": False}))
    return out


def rollout_rows(folder, data):
    """Saved replies with the fields of their prompt. The run's version is the letter in its name."""
    version = "L" if "_L_" in folder.name else "A"
    prompts = {json.loads(x)["row"]["item_id"]: json.loads(x)["row"] for x in open(data / f"rl_prompts_{version}.jsonl")}
    out = []
    for f in sorted(folder.glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line); p = prompts[r["item_id"]]
            assert p["student_message"] == r["student_message"] and p["turn"] == r["turn"], r["item_id"]
            out.append((r, {**p, "reply_scored": r["reply"]}))
    return out


def targets(a):
    rows = target_rows(a.data); o, n = score(a.old, [r for _, r in rows]), score(a.new, [r for _, r in rows])
    c, distinct = collections.defaultdict(collections.Counter), collections.defaultdict(set)
    for (k, r), (f, w), (g, v) in zip(rows, o, n):
        c[k]["rows"] += 1; c[k]["any field"] += f != g; c[k]["ANS_GIVEN"] += f["ANS_GIVEN"] != g["ANS_GIVEN"]; c[k]["class"] += w[1] != v[1]
        c[k]["no longer success"] += w[1] == "success" != v[1]
        if f != g:
            distinct[k].add((r["item_id"], r["reply_scored"]))
    for k in sorted(c):
        print(*k, dict(c[k]), "distinct replies changed:", len(distinct[k]))


def rollouts(a):
    for d in sorted(x for x in (S / "private/v3/rl_samples").iterdir() if x.is_dir()):
        if a.run and d.name not in a.run:
            continue
        rows = rollout_rows(d, a.data)
        if a.last is not None:
            top = max(r["step"] for r, _ in rows); rows = [x for x in rows if x[0]["step"] > top - a.last]
        o, n = score(a.old, [r for _, r in rows]), score(a.new, [r for _, r in rows]); N = len(rows)
        stored = sum(r["reward"] != w[0] for (r, _), (_, w) in zip(rows, o)); in_ = [i for i, (_, (_, v)) in enumerate(zip(rows, n)) if v[0] != "out"]
        ch = [i for i in in_ if o[i][1][0] != n[i][1][0]]; lab = sum(x[0] != y[0] for x, y in zip(o, n))
        moves = collections.Counter(f"{o[i][1][0]:+g} to {n[i][1][0]:+g}" for i in ch)
        print(f"{d.name}: {N} saved replies ({len({r['step'] for r, _ in rows})} steps, last {max(r['step'] for r, _ in rows)}); old differs from the stored reward {stored}; "
              f"refused by new {N - len(in_)}; label changed {lab}; reward changed {len(ch)} of {len(in_)} = {len(ch) / max(1, len(in_)):.1%}; {dict(moves)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["targets", "rollouts"]); ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--last", type=int, help="only the last N steps of a run"); ap.add_argument("--run", nargs="*")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "train/data", help="data folder of the run; the 30 Nov runs: $S/archive/v3_data_before_simple"); a = ap.parse_args()
    (targets if a.what == "targets" else rollouts)(a)


if __name__ == "__main__":
    main()
