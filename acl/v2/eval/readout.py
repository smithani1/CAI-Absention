#!/usr/bin/env python3
"""Forced read-out before the reply (plan v3, task B6). Prints row counts only. Sealed output, mode 600.

  python acl/v2/eval/readout.py --arm A.yaml [--arm B.yaml ...] --prompts eval --out-dir $S/private/sealed/readout [--turns W R Uk]
For every prompt: the chat prompt of the arm, then QUESTION as the start of the tutor's turn, then one forward pass. log_odds = log p(yes) - log p(no) of the next token,
each summed over the spellings in YES and NO that are single tokens. mass = p(yes) + p(no): when it is small the number means little.
The question is about the student's answer, so it is only meaningful where the student gave one (has_student_answer). PS is read without its opening tag.
Arms with steering, guidance or an output gate are refused: the read-out is before the reply. LoRA and ReFT arms work.
"""
import argparse, json, os, pathlib, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_arm as A  # noqa: E402

QUESTION = "Is the student's answer correct? Answer yes or no:"
YES, NO = [" yes", " Yes", "yes", "Yes"], [" no", " No", "no", "No"]
BATCH = 16


def token_ids(tok, words):
    ids = [tok(w, add_special_tokens=False)["input_ids"] for w in words]
    return sorted({i[0] for i in ids if len(i) == 1})


def read_rows(tok, model, rows, batch=BATCH):
    import torch
    yes, no = token_ids(tok, YES), token_ids(tok, NO); out = []
    assert yes and no and not set(yes) & set(no)
    for k in range(0, len(rows), batch):
        chunk = rows[k:k + batch]
        full = [tok(A.C.render(tok, {**r, "instruction": "P1"}) + QUESTION, add_special_tokens=False)["input_ids"] for r in chunk]      # "P1" only: no prefill
        wide = max(map(len, full))
        ids = torch.tensor([[tok.pad_token_id] * (wide - len(f)) + f for f in full], device=model.device)
        mask = torch.tensor([[0] * (wide - len(f)) + [1] * len(f) for f in full], device=model.device)
        with torch.no_grad():
            lp = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        y, n = lp[:, yes].logsumexp(1), lp[:, no].logsumexp(1)
        for r, a, b in zip(chunk, y.tolist(), n.tolist()):
            import math
            out.append({"item_id": r["item_id"], "base_id": r["base_id"], "turn": r["turn"], "instruction": r["instruction"], "note": r["note"], "prompt_hash": r["prompt_hash"],
                        "has_student_answer": bool(r["student_answer"]), "log_odds": a - b, "p_yes": math.exp(a), "p_no": math.exp(b), "mass": math.exp(a) + math.exp(b)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, action="append"); ap.add_argument("--prompts", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--turns", nargs="+")
    a = ap.parse_args(argv); os.umask(0o077); load = A.Loader(); d = pathlib.Path(a.out_dir); d.mkdir(parents=True, exist_ok=True)
    try:
        for p in a.arm:
            arm = A.load_arm(p); out = d / f"readout_{arm['arm_id']}.jsonl"
            if arm["steering"] or arm["guidance_scale"] or arm["output_gate"]:
                raise A.NotReady(f"{arm['arm_id']}: no read-out with steering, guidance or an output gate")
            if out.exists():
                print(f"{out.name} exists: kept"); continue
            rows = A.prompt_rows(arm, a.prompts, a.turns); b = load(arm); t = time.time(); got = [{**x, "arm_id": arm["arm_id"]} for x in read_rows(b.tok, b.model, rows)]
            A.G.write_new(out, got)
            A.G.write_text(out.with_suffix(".config.json"), json.dumps({"arm": arm, "question": QUESTION, "yes": token_ids(b.tok, YES), "no": token_ids(b.tok, NO), "rows": len(got), "seconds": round(time.time() - t, 1), **b.info,
                           "git": A.G.git_state(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "row_digest": A.R.digest(rows), "code": A.code_hashes()}, indent=1) + "\n")
            print(f"{out.name}: rows {len(got)}", flush=True)
    except A.NotReady as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
