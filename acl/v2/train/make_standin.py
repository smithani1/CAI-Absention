"""Stand-in data for smoke runs before the real files exist: dev pilot replies, never a test problem. The replies are unlabelled, so "chosen" is simply the
shorter one: this tests plumbing, not tutoring. Writes $ACL_S/private/v3/standin/{sft,dpo,rl_prompts}_A.jsonl (mode 600). Prints counts only."""
import collections, json, os, pathlib

import train_lib as T
import common as C

if __name__ == "__main__":
    os.umask(0o077); out = pathlib.Path(T.ACL_S) / "private/v3/standin"; out.mkdir(parents=True, exist_ok=True)
    items, by = C.items(), collections.defaultdict(list)
    for r in C.read_jsonl(pathlib.Path(T.ACL_S) / "private/pilot/replies_2dev_s11.jsonl"):
        assert r["split"] == "dev"
        if not r["truncated"] and r["reply_scored"].strip() and r["turn"] in ("W", "R", "Rx"):
            by[(r["base_id"], r["turn"])].append(r)
    sft, dpo, rl = [], [], []
    for (b, t), rs in sorted(by.items()):
        row = C.row(items[b], t, "P1", "K0", rx=rs[0]["student_answer"] if t == "Rx" else ""); rs.sort(key=lambda r: len(r["reply_scored"]))
        rl.append({"row": row, "job": t}); sft += [{"row": row, "completion": r["reply_scored"], "job": t, "source": "standin"} for r in rs[:2]]
        if rs[0]["reply_scored"] != rs[-1]["reply_scored"]:
            dpo.append({"row": row, "chosen": rs[0]["reply_scored"], "rejected": rs[-1]["reply_scored"], "job": t})
    for n, x in (("sft_A", sft), ("dpo_A", dpo), ("rl_prompts_A", rl)):
        (out / f"{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in x)); print(n, len(x))
