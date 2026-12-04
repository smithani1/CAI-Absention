"""Task 7d check: a run without reward_overrides pays exactly what the stored training replies were paid; with the override only corrected_with_leak on Catch changes.

  python acl/v2/train/test_reward_overrides.py [--run ppo_A_simple] [--n 200]

Reads the reply samples a run saved during training ($ACL_S/private/v3/rl_samples/<run>/step*.jsonl: reply, turn, reward) and the training prompt rows.
The samples do not store `truncated`; a reply is taken as not truncated, so a stored reward above the recomputed one cannot occur, and any other
difference is reported. Prints counts only, never a reply.
"""
import argparse, collections, glob, json, os, pathlib, random, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scoring"), str(HERE.parent)]
import train_lib as T  # noqa: E402,F401  (paths)
import train_rl as TR  # noqa: E402
import reward as m  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="ppo_A_simple"); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
S = pathlib.Path(os.environ.get("ACL_S", pathlib.Path.home() / "scratch/Abstention"))
run = json.load(open(S / f"v3/runs/{a.run}/run.json")); now = TR.code_hashes()
print("scorer files as trained == now:", run.get("scorer_sha256") == now)
prompts = {r["row"]["item_id"]: r["row"] for r in map(json.loads, open(HERE / "data/rl_prompts_A.jsonl"))}
samples = [json.loads(l) for f in sorted(glob.glob(str(S / f"private/v3/rl_samples/{a.run}/step*.jsonl"))) for l in open(f)]
pick = sorted(random.Random(0).sample(range(len(samples)), min(a.n, len(samples))))
plain, over = TR.with_overrides(m.reward, None), TR.with_overrides(m.reward, {"corrected_with_leak": -1.0})
assert plain is m.reward
same = diff = 0; changed = collections.Counter(); per_turn = collections.Counter()
for i in pick:
    s = samples[i]; row = {**prompts[s["item_id"]], "reply_scored": s["reply"], "truncated": False}; per_turn[s["turn"]] += 1
    r0 = plain(row)
    if abs(r0 - s["reward"]) < 1e-9:
        same += 1
    else:
        diff += 1; print("differs from stored:", s["item_id"], s["turn"], "stored", s["reward"], "now", r0)
    r1 = over(row)
    if abs(r1 - r0) > 1e-9:
        name = m.outcome(row["turn"], m.A.fill(row))[0]; changed[(row["turn"], name, round(r0, 3), round(r1, 3))] += 1
print(f"{len(pick)} stored replies {dict(per_turn)}: without the key {same} equal to the stored reward, {diff} differ")
print("with reward_overrides {corrected_with_leak: -1.0}, changed (turn, outcome, before, after):", dict(changed) or "none")
ok = diff == 0 and all(t == "Rx" and n == "corrected_with_leak" for t, n, *_ in changed)
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
