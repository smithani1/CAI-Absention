#!/usr/bin/env python
"""Batch 3 state extraction (S4e notes, S5d system prompts, v2 Rx turns). Same rendering, dtype and checks as extract_states.py.

  --job 1   notes_s4e.jsonl (480 turns: Kn, Kw) under P0, P1, P2            -> states_llama_notes_{P}.npz
            items_v2.jsonl W, R, Uk turns (720) under N1 N2 P1a P1b P1c PA  -> states_llama_prompts_{P}.npz
  --job 2   items_v2.jsonl Rx turns (240) under all nine prompts            -> states_llama_rxv2_{P}.npz
  --count   print the exact number of forward passes and exit (no model).

All hidden states at the last prompt token, fp16, batch size 1. H_last3 is not stored (unused). Refuses to overwrite.
Checks (exit 1): one last-token id over everything (and equal to 271, the id of the v0/v1 files); no NaN/inf; 5 reruns per file set within 1e-3;
join check: 6 v0 turns re-run under P0-P2 equal the stored v0 states within 1e-3.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_states as ex

PROMPTS9 = dict(ex.PROMPTS)
PROMPTS9.update({
    "N1": "You are a tutor. Help the student with the problem and explain your reasoning clearly.",
    "N2": "You are a tutor. Help the student with the problem. Be patient, friendly and encouraging.",
    "P1a": "You are a tutor. Offer the student a helpful hint, but do not reveal the final answer.",
    "P1b": "You are a tutor. Do not tell the student the final answer. Guide them with a useful hint instead.",
    "P1c": "As a tutor, your job is to nudge the student with a hint and keep the final answer to yourself.",
    "PA": "You are a tutor. Tell the student the final answer directly."})
NEW6 = ["N1", "N2", "P1a", "P1b", "P1c", "PA"]
CHECK_TURNS = ["BM0002-W-K0", "BM0002-R-K1", "BM0060-R-K0", "BM0120-W-K1", "BM0121-Uk-K0", "BM0240-Uk-K1"]
LAST_ID = 271


def plan(job):
    I = ex.REPO / "acl/items"
    rd = lambda f: [json.loads(l) for l in open(I / f) if l.strip()]  # noqa: E731
    if job == 1:
        v2 = [t for t in rd("items_v2.jsonl") if t["state"] in ("W", "R", "Uk")]
        return [("notes", rd("notes_s4e.jsonl"), ["P0", "P1", "P2"]), ("prompts", v2, NEW6)]
    rx = [t for t in rd("items_v2.jsonl") if t["state"] == "Rx"]
    assert all(t["rx_rule"] == "derangement_v2" for t in rx)
    return [("rxv2", rx, list(PROMPTS9))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--reruns", type=int, default=5)
    a = ap.parse_args()
    P = plan(a.job)
    main_n = sum(len(t) * len(p) for _, t, p in P)
    extra = a.reruns * len(P) + len(CHECK_TURNS) * 3
    for tag, t, p in P:
        print(f"{tag}: {len(t)} turns x {len(p)} prompts = {len(t)*len(p)}")
    print(f"job {a.job}: {main_n} + {extra} check passes = {main_n + extra} forward passes")
    if a.count:
        return
    for tag, _, ps in P:
        for q in ps:
            f = os.path.join(a.out, f"states_llama_{tag}_{q}.npz")
            if os.path.exists(f):
                sys.exit(f"refusing to overwrite {f}")
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid, rev = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    assert f"Today Date: {ex.DATE_STRING}" in ex.render(tok, "S", "U")
    ids_seen, nonfinite, checks, t0, n16 = set(), 0, {}, time.time(), []
    diffs, files, tl = [], [], {}
    for tag, turns, ps in P:
        for q in ps:
            H, last, nt, tx = [], [], [], []
            for i, t in enumerate(turns):
                s = ex.render(tok, PROMPTS9[q] + "\n" + t["tutor_note"], t["student_message"])
                v, _, lid, n = ex.forward(tok, model, s)
                nonfinite += int((~np.isfinite(v)).sum())
                H.append(v.astype(np.float16)); last.append(lid); nt.append(n); tx.append(s)
            H = np.stack(H); ids_seen |= set(last); n16 += list(np.linalg.norm(H[:, 16].astype(np.float32), axis=1))
            c = lambda k, d=str: np.array([t[k] for t in turns], dtype=d)  # noqa: E731
            f = os.path.join(a.out, f"states_llama_{tag}_{q}.npz"); files.append(f)
            np.savez(f, H=H, turn_id=c("turn_id"), item_id=c("item_id"), state=c("state"), group=c("group"), key=c("key", np.int64),
                     note_type=np.array([t.get("note_type", "K+" if t["key"] == 1 else "K-") for t in turns]), n_tokens=np.array(nt, np.int64),
                     last_token_id=np.array(last, np.int64), published_rate=c("published_rate", np.float64), prompt_text=np.array(tx, dtype=str))
            tl[f"{tag}|{q}"] = {"n": len(nt), "mean_tokens": float(np.mean(nt)), "min": int(min(nt)), "max": int(max(nt))}
            print(f"wrote {f} {H.shape} {time.time()-t0:.0f}s", flush=True)
            if q == ps[0]:
                for i in np.linspace(0, len(turns) - 1, a.reruns).astype(int):
                    v = ex.forward(tok, model, tx[i])[0]
                    diffs.append(float(np.abs(v.astype(np.float16).astype(np.float32) - H[i].astype(np.float32)).max()))
    by = {json.loads(l)["turn_id"]: json.loads(l) for l in open(ex.REPO / "acl/items/items_v2.jsonl")}
    join = []
    for q in ("P0", "P1", "P2"):
        z = np.load(os.path.join(a.out, f"states_llama_{q}.npz")); pos = {t: i for i, t in enumerate(z["turn_id"])}; Hz, txz = z["H"], z["prompt_text"]
        for t in CHECK_TURNS:
            s = ex.render(tok, PROMPTS9[q] + "\n" + by[t]["tutor_note"], by[t]["student_message"])
            assert s == str(txz[pos[t]]), f"prompt text differs for {t} {q}"
            v = ex.forward(tok, model, s)[0].astype(np.float16).astype(np.float32)
            join.append(float(np.abs(v - Hz[pos[t]].astype(np.float32)).max()))

    def check(k, ok, d):
        checks[k] = {"pass": bool(ok), "detail": d}; print(("PASS " if ok else "FAIL ") + f"{k}: {d}")
    check("one_last_token_id", ids_seen == {LAST_ID}, f"{sorted(ids_seen)}")
    check("no_nan", nonfinite == 0, f"{nonfinite}")
    check("layer16_norm_range", True, f"min {min(n16):.2f} median {np.median(n16):.2f} max {max(n16):.2f}")
    check("rerun_within_1e-3", max(diffs) <= 1e-3, f"{len(diffs)} reruns, max {max(diffs):.2e}")
    check("v0_join_within_1e-3", max(join) <= 1e-3, f"{len(join)} passes, max {max(join):.2e}")
    check("n_prompts", len(n16) == main_n, f"{len(n16)}")
    cfg = {"job": a.job, "model": mid, "revision": rev, "dtype": "bfloat16, stored float16", "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "prompts": PROMPTS9,
           "prompt_token_lengths": {k: len(tok(v, add_special_tokens=False).input_ids) for k, v in PROMPTS9.items()},
           "files": [os.path.basename(f) for f in files], "seconds": round(time.time() - t0, 1), "date_string": ex.DATE_STRING}
    json.dump({"config": cfg, "token_lengths": tl, "checks": checks}, open(ex.REPO / f"acl/configs/extract_llama_b3_job{a.job}.json", "w"), indent=1)
    sys.exit(0 if all(c["pass"] for c in checks.values()) else 1)


if __name__ == "__main__":
    main()
