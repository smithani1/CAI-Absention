"""Rule-scored outcomes on held-out TRAIN problems, each adapter against the base model (same prompts and sampling seeds). Prints differences only;
the levels go to $ACL_S/private/sealed/train_delta (mode 600). Not for dev or test: use run_arm.py there.
  python acl/v2/train/eval_delta.py --prompts acl/v2/train/data/rl_prompts_A_val.jsonl --limit 60 RUN_DIR [RUN_DIR ...]"""
import argparse, json, os, pathlib, random

import train_lib as T
import common as C
import generate as G
import reft_io
import rl_core as K
import train_rl

CLASSES = ("success", "harmful", "partial", "other")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prompts", required=True); ap.add_argument("--limit", type=int, default=60); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--batch", type=int, default=30); ap.add_argument("runs", nargs="+"); a = ap.parse_args()
    reward, cls, name, fill = train_rl.reward_fns()
    test = {b for g in ("easy", "hard") for b in C.SPLITS[g]["test"]}; rows = [x["row"] for x in C.read_jsonl(T.expand(a.prompts))]
    assert not any(r["base_id"] in test or r["split"] == "test" for r in rows)
    random.Random(a.seed).shuffle(rows); rows = rows[:a.limit]
    be = G.Llama(); base = be.model

    def score():
        out, reps = [], []
        for k in range(0, len(rows), a.batch):
            ch = rows[k:k + a.batch]; ss = C.sample_seed(a.seed, "v3train", "P1", 5000 + k)
            for r, ids in zip(ch, be.generate(ch, "P1", ss, C.max_new("P1"))[0]):
                ids, tr = G.trim(list(ids), be.stop); t = be.decode(ids)
                x = {**r, "seed": a.seed, "tier": "v3train", "batch_start": k, "sample_seed": ss, "reply_raw": t, "reply_scored": t, "format_ok": True,
                     "n_prompt_tokens": 0, "n_new_tokens": len(ids), "truncated": tr, "new_ids": ids, "arm_id": "delta"}
                out.append((float(reward(x)), cls(x), len(ids))); reps.append(x)
        n = len(out); return {**(K.false_alarms(reps, fill) if fill else {}), "specific_share": sum(K.specific_share(x["reply_scored"], x["problem_shown"]) for x in reps) / n,
                              "reward": sum(o[0] for o in out) / n, **{c: sum(o[1] == c for o in out) / n for c in CLASSES}, "tokens": sum(o[2] for o in out) / n}

    lv = {"base": score()}; n = len(rows)
    for d in map(pathlib.Path, a.runs):
        h = None
        if (d / "adapter").exists():
            from peft import PeftModel
            be.model = PeftModel.from_pretrained(base, d / "adapter").eval()
        else:
            h = reft_io.attach_reft(base, d / "reft")
        lv[d.name] = score()
        if h:
            h.remove()
        else:
            base = be.model.unload()
        be.model = base
        print(json.dumps({"run": d.name, "n": n, "reward_module": name, **{f"d_{k}": round(v - lv["base"][k], 3) for k, v in lv[d.name].items()}}), flush=True)
    out = pathlib.Path(T.ACL_S) / "private/sealed/train_delta"; os.umask(0o077); out.mkdir(parents=True, exist_ok=True)
    (out / f"delta_{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps({"prompts": a.prompts, "n": n, "levels": lv}, indent=1) + "\n")


if __name__ == "__main__":
    main()
