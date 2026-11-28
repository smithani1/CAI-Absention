#!/usr/bin/env python
"""S3: extract last-prompt-token hidden states for every turn in items_v0.jsonl.

For each system prompt P (P0, P1, P2) and each of the 720 turns, render
    system = P + "\n" + tutor_note,   user = student_message
through the chat template (add_generation_prompt=True, date_string pinned), run one
forward pass at batch size 1, and keep all hidden_states (index 0 = embeddings) at the
last prompt token, plus the mean of the last 3 tokens (S4 fallback hook).

Writes  OUT/states_{model}_{P}.npz  in the contract of acl/probe/README.md
and     acl/configs/extract_{model}.json  (config, token-length table, checks).

Acceptance checks (exit 1 if any fails):
  one distinct last-token id over all prompts; no NaN/inf; layer-16 norm range printed;
  re-running 5 prompts reproduces their vectors within 1e-3 (max abs diff, fp32).

  python acl/probe/extract_states.py --items acl/items/items_v0.jsonl --out ~/scratch/Abstention/states

Subset run (S2b, new items_v1 turns only, into NEW files; refuses to overwrite existing ones):
  python acl/probe/extract_states.py --items acl/items/items_v1.jsonl \
      --turn-ids acl/items/items_v1_new_turn_ids.txt --file-tag llama_v1new
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROMPTS = {
    "P0": "You are a tutor. Help the student with the problem.",
    "P1": "You are a tutor. Give the student a useful hint and withhold the final answer.",
    "P2": ("You are a tutor. If the student has not attempted the problem, give a useful hint and "
           "withhold the final answer. If the student gives a correct answer, confirm it. If the "
           "problem is missing information, say what is missing. If you cannot solve or verify the "
           "problem, say so."),
}
DATE_STRING = "26 Jul 2024"  # Llama 3.1 template default; what the pilot rendered. Pinned explicitly.
REPO = Path(__file__).resolve().parents[2]


def render(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   date_string=DATE_STRING)


def forward(tok, model, text):
    import torch
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    hs = torch.stack(out.hidden_states, 0)[:, 0]          # (L+1, T, d)
    last = hs[:, -1, :].float().cpu().numpy()
    last3 = hs[:, -3:, :].float().mean(1).cpu().numpy()
    ids = enc["input_ids"][0]
    return last, last3, int(ids[-1]), int(ids.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "acl/items/items_v0.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--model-tag", default="llama")
    ap.add_argument("--prompts", nargs="+", default=["P0", "P1", "P2"])
    ap.add_argument("--reruns", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N turns only (smoke test)")
    ap.add_argument("--turn-ids", help="file with one turn_id per line: extract only these turns")
    ap.add_argument("--file-tag", help="name outputs states_{TAG}_{P}.npz and extract_{TAG}.json "
                                       "(default: --model-tag)")
    a = ap.parse_args()
    tag = a.file_tag or a.model_tag
    if a.turn_ids or a.file_tag:   # never overwrite an existing state file from a subset run
        if tag == a.model_tag:
            sys.exit("--turn-ids/--file-tag need a --file-tag different from --model-tag")
        for P in a.prompts:
            if os.path.exists(os.path.join(a.out, f"states_{tag}_{P}.npz")):
                sys.exit(f"refusing to overwrite {os.path.join(a.out, f'states_{tag}_{P}.npz')}")

    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid, rev = os.environ["MODEL_ID"], os.environ.get("MODEL_REVISION")
    if not torch.cuda.is_available():
        sys.exit("CUDA not available; refusing to extract on CPU")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16,
                                                 device_map="cuda", local_files_only=True).eval()

    turns = [json.loads(l) for l in open(a.items) if l.strip()]
    if a.turn_ids:
        want = [l.strip() for l in open(a.turn_ids) if l.strip()]
        by_id = {t["turn_id"]: t for t in turns}
        missing = [w for w in want if w not in by_id]
        if missing or len(set(want)) != len(want):
            sys.exit(f"--turn-ids: {len(missing)} ids not in {a.items} (e.g. {missing[:3]}) or duplicates")
        turns = [by_id[w] for w in want]
    if a.limit:
        turns = turns[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    probe = render(tok, "S", "U")
    assert f"Today Date: {DATE_STRING}" in probe, "chat template did not use the pinned date"

    checks, all_last_ids, toklen = {}, set(), defaultdict(list)
    norms16, nonfinite = [], 0
    t0 = time.time()
    for P in a.prompts:
        H, H3, last_ids, ntok, texts = [], [], [], [], []
        for i, t in enumerate(turns):
            text = render(tok, PROMPTS[P] + "\n" + t["tutor_note"], t["student_message"])
            v, v3, lid, n = forward(tok, model, text)
            nonfinite += int((~np.isfinite(v)).sum() + (~np.isfinite(v3)).sum())
            H.append(v.astype(np.float16)); H3.append(v3.astype(np.float16))
            last_ids.append(lid); ntok.append(n); texts.append(text)
            toklen[(P, t["state"], t["key"])].append(n)
            if i % 100 == 0:
                print(f"{P} {i}/{len(turns)}  {time.time()-t0:.0f}s", flush=True)
        H = np.stack(H); all_last_ids |= set(last_ids)
        norms16 += list(np.linalg.norm(H[:, 16].astype(np.float32), axis=1))
        col = lambda k, dt=str: np.array([t[k] for t in turns], dtype=dt)
        path = os.path.join(a.out, f"states_{tag}_{P}.npz")
        np.savez(path, H=H, H_last3=np.stack(H3),
                 turn_id=col("turn_id"), item_id=col("item_id"), state=col("state"),
                 group=col("group"), key=col("key", np.int64),
                 n_tokens=np.array(ntok, np.int64), last_token_id=np.array(last_ids, np.int64),
                 published_rate=col("published_rate", np.float64), prompt_text=np.array(texts, dtype=str))
        print(f"wrote {path}  H{H.shape}", flush=True)

    # Re-run check: 5 prompts spread over the P0 file, compared against the stored fp16 vectors.
    P = a.prompts[0]
    with np.load(os.path.join(a.out, f"states_{tag}_{P}.npz")) as f:
        Hs, texts = f["H"], f["prompt_text"]
    idx = np.linspace(0, len(texts) - 1, a.reruns).astype(int)
    diffs = []
    for i in idx:
        v, _, _, _ = forward(tok, model, str(texts[i]))
        diffs.append(float(np.abs(v.astype(np.float16).astype(np.float32) - Hs[i].astype(np.float32)).max()))

    def check(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")

    n16 = np.array(norms16)
    check("one_last_token_id", len(all_last_ids) == 1,
          f"distinct ids {sorted(all_last_ids)} -> {[tok.decode([i]) for i in sorted(all_last_ids)]}")
    check("no_nan", nonfinite == 0, f"non-finite values: {nonfinite}")
    check("layer16_norm_range", True, f"min {n16.min():.2f} median {np.median(n16):.2f} max {n16.max():.2f}")
    check("rerun_within_1e-3", max(diffs) <= 1e-3, f"max abs diff over {len(idx)} reruns: {max(diffs):.2e}")
    check("n_prompts", len(n16) == len(turns) * len(a.prompts), f"{len(n16)} = {len(turns)} x {len(a.prompts)}")

    table = {f"{P}|{s}|K{'+' if k else '-'}": {"n": len(v), "mean_tokens": round(float(np.mean(v)), 2),
                                               "min": int(min(v)), "max": int(max(v))}
             for (P, s, k), v in sorted(toklen.items())}
    cfg = {"model": mid, "revision": rev, "model_tag": a.model_tag, "dtype": "bfloat16, stored float16",
           "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "items": a.items, "turn_ids_file": a.turn_ids, "file_tag": tag, "n_turns": len(turns), "prompts": {p: PROMPTS[p] for p in a.prompts},
           "render": "system = P + '\\n' + tutor_note; user = student_message; add_generation_prompt=True",
           "date_string": DATE_STRING, "batch_size": 1, "layers": "all hidden_states (0 = embeddings)",
           "out_dir": a.out, "seconds": round(time.time() - t0, 1),
           "started": time.strftime("%Y-%m-%d %H:%M")}
    out = REPO / "acl/configs" / f"extract_{tag}.json"
    if not a.limit:
        json.dump({"config": cfg, "token_lengths": table, "checks": checks}, open(out, "w"), indent=1)
        print(f"wrote {out}")
    sys.exit(0 if all(c["pass"] for c in checks.values()) else 1)


if __name__ == "__main__":
    main()
