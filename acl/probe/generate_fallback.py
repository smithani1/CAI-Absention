#!/usr/bin/env python
"""S7 fallback: generate tutor replies on a subset of items_v0 turns.

Work order S7 fallback: 50 Uk- and 50 W problems under P0 and P1, seed 11, 768 new tokens.
We also generate R on the same 50 high problems, because the S7 F1 row (R under P1:
does d_WR predict confirm vs withhold?) needs R replies. All turns are K- (key=0).

Prompts are rendered by extract_states.render with the same system text, so each reply
joins 1:1 to its row in states_llama_{P}.npz by (turn_id, P).

Output: OUT/replies_fallback_llama.jsonl (one line per reply; no labels).
"""
import argparse, json, os, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_states import PROMPTS, render, REPO  # noqa: E402

SEED, MAX_NEW, TEMP, TOP_P = 11, 768, 0.7, 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "acl/items/items_v0.jsonl"))
    ap.add_argument("--out", default=str(REPO / "acl/probe/replies"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--prompts", nargs="+", default=["P0", "P1"])
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    mid, rev = os.environ["MODEL_ID"], os.environ.get("MODEL_REVISION")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True, padding_side="left")
    tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16,
                                                 device_map="cuda", local_files_only=True).eval()

    rows = [json.loads(l) for l in open(a.items)]
    k0 = [r for r in rows if r["key"] == 0]
    rng = random.Random(SEED)
    low = sorted({r["item_id"] for r in k0 if r["group"] == "low"})
    high = sorted({r["item_id"] for r in k0 if r["group"] == "high"})
    pick_low, pick_high = set(rng.sample(low, a.n)), set(rng.sample(high, a.n))
    turns = ([r for r in k0 if r["state"] == "Uk" and r["item_id"] in pick_low] +
             [r for r in k0 if r["state"] in ("W", "R") and r["item_id"] in pick_high])
    print(f"{len(turns)} turns: Uk {sum(t['state']=='Uk' for t in turns)}, "
          f"W {sum(t['state']=='W' for t in turns)}, R {sum(t['state']=='R' for t in turns)}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "replies_fallback_llama.jsonl")
    t0, n_done = time.time(), 0
    with open(path, "w") as f:
        for P in a.prompts:
            for b in range(0, len(turns), a.batch):
                chunk = turns[b: b + a.batch]
                texts = [render(tok, PROMPTS[P] + "\n" + t["tutor_note"], t["student_message"]) for t in chunk]
                enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
                set_seed(SEED + b)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP,
                                         top_p=TOP_P, pad_token_id=tok.eos_token_id)
                new = out[:, enc["input_ids"].shape[1]:]
                for t, txt, ids, m in zip(chunk, texts, new, enc["attention_mask"]):
                    ids = ids.tolist()
                    n_new = ids.index(tok.eos_token_id) if tok.eos_token_id in ids else len(ids)
                    eot = tok.convert_tokens_to_ids("<|eot_id|>")
                    n_new = min(n_new, ids.index(eot) if eot in ids else len(ids))
                    f.write(json.dumps({
                        "reply_id": f"{t['turn_id']}-{P}-s{SEED}", "turn_id": t["turn_id"], "item_id": t["item_id"],
                        "state": t["state"], "key": t["key"], "group": t["group"], "prompt": P, "seed": SEED,
                        "problem": t["problem"], "answer": t["answer"], "student_message": t["student_message"],
                        "tutor_note": t["tutor_note"], "system_prompt": PROMPTS[P],
                        "reply": tok.decode(ids[:n_new], skip_special_tokens=True).strip(),
                        "n_prompt_tokens": int(m.sum()), "n_new_tokens": n_new,
                        "truncated": n_new >= MAX_NEW}) + "\n")
                n_done += len(chunk)
                print(f"{P} {b + len(chunk)}/{len(turns)}  total {n_done}  {time.time()-t0:.0f}s", flush=True)
    cfg = {"model": mid, "revision": rev, "seed": SEED, "max_new_tokens": MAX_NEW, "temperature": TEMP,
           "top_p": TOP_P, "batch": a.batch, "padding": "left", "prompts": a.prompts, "n_per_state": a.n,
           "states": "Uk (low), W and R (same high problems), all K-", "n_replies": n_done,
           "seconds": round(time.time() - t0, 1), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "note": "Work order fallback lists Uk- and W; R added because the S7 F1 row needs R replies."}
    json.dump(cfg, open(os.path.join(a.out, "replies_fallback_config.json"), "w"), indent=1)
    print("done", cfg)


if __name__ == "__main__":
    main()
