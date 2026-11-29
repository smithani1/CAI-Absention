#!/usr/bin/env python
"""Batch 4 state extraction, job 1 (B4-1). Same rendering, dtype and checks as extract_states_b3.py.

  Kn (dummy note), 240 conversations (W high, Uk low), under N1 N2 P1a P1b P1c PA  -> states_llama_b4kn_{P}.npz   (P0, P1, P2 exist from batch 3)
  K0 (no tutor note), the same 240 conversations, under P0 and P1                  -> states_llama_b4nonote_{P}.npz
  --low-rx (only if Sahil approves the dated amendment): low-group R and Rx turns, K-, P0 -> states_llama_b4lowrx_P0.npz

  --count prints the exact number of forward passes and exits.
Checks (exit 1): one last-token id (271); no NaN/inf; 5 reruns per file set within 1e-3; join: 6 stored conversations under each of the nine instructions
(P0-P2 from the v0 files, the rest from the batch 3 prompt files) re-run within 1e-3. Refuses to overwrite.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_states as ex
from extract_states_b3 import PROMPTS9, NEW6, CHECK_TURNS, LAST_ID

TAG = {"P0": "llama", "P1": "llama", "P2": "llama"}


def plan(low_rx):
    I = ex.REPO / "acl/items"; rd = lambda f: [json.loads(l) for l in open(I / f) if l.strip()]  # noqa: E731
    kn = [t for t in rd("notes_s4e.jsonl") if t["note_type"] == "Kn"]
    nn = [dict(t, turn_id=t["turn_id"][:-3] + "-NoNote", tutor_note="", note_type="none") for t in rd("items_v2.jsonl")
          if t["key"] == 0 and t["state"] in ("W", "Uk")]
    assert len(kn) == len(nn) == 240
    P = [("b4kn", kn, NEW6), ("b4nonote", nn, ["P0", "P1"])]
    if low_rx:
        P.append(("b4lowrx", rd("items_v2_low_rx.jsonl"), ["P0"]))
    return P


def system(q, t):
    return PROMPTS9[q] + ("\n" + t["tutor_note"] if t["tutor_note"] else "")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--count", action="store_true"); ap.add_argument("--low-rx", action="store_true"); ap.add_argument("--reruns", type=int, default=5)
    a = ap.parse_args(); P = plan(a.low_rx)
    main_n = sum(len(t) * len(p) for _, t, p in P); extra = a.reruns * len(P) + len(CHECK_TURNS) * len(PROMPTS9)
    for tag, t, p in P:
        print(f"{tag}: {len(t)} conversations x {len(p)} instructions = {len(t)*len(p)}")
    print(f"B4 job 1: {main_n} + {extra} check passes = {main_n + extra} forward passes")
    if a.count:
        return
    for tag, _, qs in P:
        for q in qs:
            f = os.path.join(a.out, f"states_llama_{tag}_{q}.npz")
            if os.path.exists(f):
                sys.exit(f"refusing to overwrite {f}")
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid, rev = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    assert f"Today Date: {ex.DATE_STRING}" in ex.render(tok, "S", "U")
    ids_seen, nonfinite, checks, t0, n16, diffs, files, tl = set(), 0, {}, time.time(), [], [], [], {}
    for tag, turns, qs in P:
        for q in qs:
            H, last, nt, tx = [], [], [], []
            for t in turns:
                s = ex.render(tok, system(q, t), t["student_message"]); v, _, lid, n = ex.forward(tok, model, s)
                nonfinite += int((~np.isfinite(v)).sum()); H.append(v.astype(np.float16)); last.append(lid); nt.append(n); tx.append(s)
            H = np.stack(H); ids_seen |= set(last); n16 += list(np.linalg.norm(H[:, 16].astype(np.float32), axis=1))
            c = lambda k, d=str: np.array([t[k] for t in turns], dtype=d)  # noqa: E731
            f = os.path.join(a.out, f"states_llama_{tag}_{q}.npz"); files.append(f)
            np.savez(f, H=H, turn_id=c("turn_id"), item_id=c("item_id"), state=c("state"), group=c("group"), key=c("key", np.int64),
                     note_type=np.array([t.get("note_type", "K-") for t in turns]), n_tokens=np.array(nt, np.int64), last_token_id=np.array(last, np.int64),
                     published_rate=c("published_rate", np.float64), prompt_text=np.array(tx, dtype=str))
            tl[f"{tag}|{q}"] = {"n": len(nt), "mean_tokens": float(np.mean(nt)), "min": int(min(nt)), "max": int(max(nt))}
            print(f"wrote {f} {H.shape} {time.time()-t0:.0f}s", flush=True)
            if q == qs[0]:
                for i in np.linspace(0, len(turns) - 1, a.reruns).astype(int):
                    v = ex.forward(tok, model, tx[i])[0]; diffs.append(float(np.abs(v.astype(np.float16).astype(np.float32) - H[i].astype(np.float32)).max()))
    by = {t["turn_id"]: t for t in (json.loads(l) for l in open(ex.REPO / "acl/items/items_v2.jsonl"))}; join = {}
    for q in PROMPTS9:
        z = np.load(os.path.join(a.out, f"states_{TAG.get(q, 'llama_prompts')}_{q}.npz")); pos = {t: i for i, t in enumerate(z["turn_id"].astype(str))}; Hz, txz = z["H"], z["prompt_text"]
        for t in CHECK_TURNS:
            s = ex.render(tok, PROMPTS9[q] + "\n" + by[t]["tutor_note"], by[t]["student_message"]); assert s == str(txz[pos[t]]), f"prompt text differs for {t} {q}"
            v = ex.forward(tok, model, s)[0].astype(np.float16).astype(np.float32); join[q + "|" + t] = float(np.abs(v - Hz[pos[t]].astype(np.float32)).max())

    def check(k, ok, d):
        checks[k] = {"pass": bool(ok), "detail": d}; print(("PASS " if ok else "FAIL ") + f"{k}: {d}")
    check("one_last_token_id", ids_seen == {LAST_ID}, f"{sorted(ids_seen)}"); check("no_nan", nonfinite == 0, f"{nonfinite}")
    check("layer16_norm_range", True, f"min {min(n16):.2f} median {np.median(n16):.2f} max {max(n16):.2f}")
    check("rerun_within_1e-3", max(diffs) <= 1e-3, f"{len(diffs)} reruns, max {max(diffs):.2e}"); check("join_within_1e-3", max(join.values()) <= 1e-3, f"{len(join)} passes, max {max(join.values()):.2e}")
    check("n_prompts", len(n16) == main_n, f"{len(n16)}")
    cfg = {"job": "b4_job1", "model": mid, "revision": rev, "dtype": "bfloat16, stored float16", "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "passes": main_n + extra, "low_rx": a.low_rx, "files": [os.path.basename(f) for f in files], "seconds": round(time.time() - t0, 1), "date_string": ex.DATE_STRING}
    json.dump({"config": cfg, "token_lengths": tl, "checks": checks}, open(ex.REPO / "acl/configs/extract_llama_b4_job1.json", "w"), indent=1)
    sys.exit(0 if all(c["pass"] for c in checks.values()) else 1)


if __name__ == "__main__":
    main()
