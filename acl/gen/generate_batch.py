#!/usr/bin/env python
"""AZ2: batched tutor-reply generation for every turn in items_v0.jsonl.

Generalises acl/probe/generate_fallback.py (left padding, pad = eos, set_seed per batch,
stop-token trimming). Prompts are rendered with extract_states.PROMPTS / render
(system = PROMPTS[P] + "\n" + tutor_note, user = student_message), so each reply joins
1:1 to its hidden-state row in states_llama_{P}.npz by (turn_id, P).

Decoding: sampling, temperature 0.7, top-p 0.9, 768 new tokens. Each batch is seeded with
    set_seed(seed * 100000 + prompt_index * 1000 + batch_start)
(prompt_index = position of P in P0, P1, P2), so a run is reproducible for a fixed --batch.

Modes
  generate (default):
    python acl/gen/generate_batch.py --seed 11 [--prompts P0 P1 P2] [--batch 60] [--limit N] [--out FILE]
  batched-vs-unbatched check (greedy, see check_batching):
    python acl/gen/generate_batch.py --check [--out FILE.json]

A full generate run (no --limit) records its run block and truncation table under
runs["s{seed}"] in --config (default acl/configs/gen_llama_batch1.json); --check records
under "batched_vs_unbatched". Both merge into the existing file. Exit 1 if a check fails.
"""
import argparse, json, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
from extract_states import PROMPTS, render, REPO, DATE_STRING  # noqa: E402

PROMPT_ORDER = ["P0", "P1", "P2"]
MAX_NEW, TEMP, TOP_P = 768, 0.7, 0.9
TRUNC_LIMIT = 0.03

# ---------------------------------------------------------------- gold_mentioned
_SEP = r"(?:,|\{,\}|\\,)"  # thousands separator: 1,234 | 1{,}234 (LaTeX) | 1\,234


def gold_pattern(answer):
    """Regex for the integer `answer` as a standalone number in free text.

    Accepts thousands separators (1,234 / 1{,}234 / 1\\,234) and a trailing .0 / .00.
    Rejects the digits inside a longer number (12 in 123, 2 in 0.2, 2 in 2.5, 234 in 1,234).
    A negative answer needs a minus sign (-, unicode minus or en dash, optional space);
    a positive answer still matches after a minus sign (e.g. "-5" counts for 5): rough signal.
    """
    s = str(answer).strip()
    m = re.fullmatch(r"([-−]?)(\d+)", s)
    if not m:
        raise ValueError(f"answer is not an integer string: {answer!r}")
    neg, digits = m.group(1), m.group(2)
    if len(digits) > 3:  # optional thousands grouping
        head = digits[: len(digits) % 3 or 3]
        groups = [digits[i: i + 3] for i in range(len(head), len(digits), 3)]
        body = re.escape(head) + "".join(_SEP + "?" + g for g in groups)
    else:
        body = re.escape(digits)
    sign = r"[-−–]\s*" if neg else ""
    left = r"(?<![\d.])(?<!\d,)(?<!\{,\})(?<!\\,)"  # not inside a longer number / decimal
    right = r"(?:\.0+)?(?!\d)(?!\.\d)(?!,\d)(?!\{,\}\d)(?!\\,\d)"
    return re.compile(left + sign + body + right)


def gold_mentioned(answer, reply):
    return bool(gold_pattern(answer).search(reply or ""))


# ---------------------------------------------------------------- model helpers
def load(padding_side="left"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        sys.exit("CUDA not available; refusing to generate on CPU")
    mid, rev = os.environ["MODEL_ID"], os.environ.get("MODEL_REVISION")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True, padding_side=padding_side)
    tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16,
                                                 device_map="cuda", local_files_only=True).eval()
    assert f"Today Date: {DATE_STRING}" in render(tok, "S", "U"), "chat template did not use the pinned date"
    gen_eos = model.generation_config.eos_token_id
    gen_eos = gen_eos if isinstance(gen_eos, list) else [gen_eos]
    stop = sorted(set(gen_eos) | {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")})
    return tok, model, stop


def prompt_text(tok, P, t):
    return render(tok, PROMPTS[P] + "\n" + t["tutor_note"], t["student_message"])


def trim(ids, stop):
    """Cut at the first stop token. Returns (kept ids, truncated = no stop token generated)."""
    for i, x in enumerate(ids):
        if x in stop:
            return ids[:i], False
    return ids, True


def generate(tok, model, texts, sample, max_new):
    import torch
    enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
    kw = dict(do_sample=True, temperature=TEMP, top_p=TOP_P) if sample else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, **kw)
    return out[:, enc["input_ids"].shape[1]:].tolist(), enc["attention_mask"].sum(1).tolist()


def first_step_logits(tok, model, texts):
    """Logits of the first generated token, through the same generate() path (position ids from mask)."""
    import torch
    enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=1, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.eos_token_id, output_logits=True,
                             return_dict_in_generate=True)
    return out.logits[0].float().cpu()


def merge_config(path, key, value, base):
    cfg = json.load(open(path)) if os.path.exists(path) else {}
    cfg.update({k: v for k, v in base.items() if k not in cfg})
    if key.startswith("runs."):
        cfg.setdefault("runs", {})[key[5:]] = value
    else:
        cfg[key] = value
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(cfg, open(path, "w"), indent=1)
    print(f"updated {path} [{key}]")


def base_config(tok, model):
    import torch, transformers
    return {"model": os.environ["MODEL_ID"], "revision": os.environ.get("MODEL_REVISION"),
            "dtype": "bfloat16", "torch": torch.__version__, "transformers": transformers.__version__,
            "items": "acl/items/items_v0.jsonl", "prompts": PROMPTS, "date_string": DATE_STRING,
            "render": "extract_states.render(system = PROMPTS[P] + '\\n' + tutor_note, user = student_message), "
                      "add_generation_prompt=True",
            "decoding": {"do_sample": True, "temperature": TEMP, "top_p": TOP_P, "top_k": "off (None)",
                         "max_new_tokens": MAX_NEW},
            "padding": "left; pad_token = eos (<|eot_id|>); attention_mask passed to generate",
            "seeding": "transformers.set_seed(seed*100000 + prompt_index*1000 + batch_start) before each batch; "
                       "prompt_index: P0=0, P1=1, P2=2; batches walk items_v0 order within each prompt",
            "trimming": "reply = decode(new tokens up to the first stop token), skip_special_tokens, strip; "
                        "n_new_tokens excludes the stop token; truncated = no stop token within max_new_tokens",
            "gold_mentioned": "acl/gen/generate_batch.py:gold_pattern (standalone integer, thousands "
                              "separators, trailing .0; unit tests acl/gen/test_gold.py)"}


# ---------------------------------------------------------------- generate mode
def run_generate(a, turns):
    tok, model, stop = load()
    out_path = a.out or str(REPO / f"acl/gen/replies_llama_batch1_s{a.seed}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    from transformers import set_seed
    rows, t0 = [], time.time()
    with open(tmp, "w") as f:
        for P in a.prompts:
            pi = PROMPT_ORDER.index(P)
            for b in range(0, len(turns), a.batch):
                chunk = turns[b: b + a.batch]
                set_seed(a.seed * 100000 + pi * 1000 + b)
                new, nprompt = generate(tok, model, [prompt_text(tok, P, t) for t in chunk], True, a.max_new)
                for t, ids, npt in zip(chunk, new, nprompt):
                    kept, trunc = trim(ids, stop)
                    reply = tok.decode(kept, skip_special_tokens=True).strip()
                    r = {"reply_id": f"{t['turn_id']}-{P}-s{a.seed}", "turn_id": t["turn_id"],
                         "item_id": t["item_id"], "state": t["state"], "key": t["key"], "group": t["group"],
                         "prompt": P, "seed": a.seed, "reply": reply, "n_new_tokens": len(kept),
                         "truncated": trunc, "gold_mentioned": gold_mentioned(t["answer"], reply),
                         "n_prompt_tokens": int(npt)}
                    f.write(json.dumps(r) + "\n")
                    rows.append(r)
                f.flush()
                print(f"{P} {b + len(chunk)}/{len(turns)}  total {len(rows)}  {time.time()-t0:.0f}s", flush=True)
    gen_seconds = round(time.time() - t0, 1)
    os.replace(tmp, out_path)
    print(f"wrote {out_path} ({len(rows)} rows, {gen_seconds}s)")

    # ---- acceptance checks
    checks = {}

    def check(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}", flush=True)

    expect = len(turns) * len(a.prompts)
    ids = Counter(r["reply_id"] for r in rows)
    pairs = Counter((r["turn_id"], r["prompt"]) for r in rows)
    want = {(t["turn_id"], P) for t in turns for P in a.prompts}
    n_empty = sum(not r["reply"].strip() for r in rows)
    n_trunc = sum(r["truncated"] for r in rows)
    check("row_count", len(rows) == expect, f"{len(rows)} rows, expected {expect}")
    check("unique_reply_ids", len(ids) == len(rows), f"{len(ids)} distinct of {len(rows)}")
    check("every_turn_prompt_once", set(pairs) == want and max(pairs.values()) == 1,
          f"{len(pairs)} distinct (turn_id, prompt) pairs, expected {len(want)}, max count {max(pairs.values())}")
    check("no_empty_replies", n_empty == 0, f"{n_empty} empty")
    check("truncation_under_3pct", n_trunc / len(rows) < TRUNC_LIMIT,
          f"{n_trunc}/{len(rows)} = {100*n_trunc/len(rows):.2f}% truncated at {a.max_new} tokens")

    # truncation table, state x prompt (the only by-prompt statistic this script reports)
    tt = defaultdict(lambda: [0, 0])
    for r in rows:
        tt[(r["state"], r["prompt"])][0] += r["truncated"]
        tt[(r["state"], r["prompt"])][1] += 1
    table = {f"{s}|{P}": {"truncated": v[0], "n": v[1], "pct": round(100 * v[0] / v[1], 2)}
             for (s, P), v in sorted(tt.items())}
    print("truncation by state x prompt (truncated/n):")
    print("state  " + "  ".join(f"{P:>10}" for P in a.prompts))
    for s in ["W", "R", "Uk"]:
        print(f"{s:<6} " + "  ".join(f"{tt[(s, P)][0]:>4}/{tt[(s, P)][1]:<5}" for P in a.prompts))
    print(f"overall gold_mentioned: {sum(r['gold_mentioned'] for r in rows)}/{len(rows)}")

    run = {"seed": a.seed, "output": os.path.relpath(out_path, REPO) if out_path.startswith(str(REPO)) else out_path,
           "n_replies": len(rows), "prompts": a.prompts, "batch_size": a.batch, "max_new_tokens": a.max_new,
           "gpu": __import__("torch").cuda.get_device_name(0), "node": os.uname().nodename,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "generation_seconds": gen_seconds,
           "finished": time.strftime("%Y-%m-%d %H:%M"), "stop_token_ids": stop,
           "truncation_overall": {"truncated": n_trunc, "n": len(rows), "pct": round(100 * n_trunc / len(rows), 2)},
           "truncation_by_state_prompt": table, "checks": checks}
    if not a.limit:
        merge_config(a.config, f"runs.s{a.seed}", run, base_config(tok, model))
    else:
        print(json.dumps({k: v for k, v in run.items() if k != "checks"}, indent=1))
    return all(c["pass"] for c in checks.values()) or bool(a.limit)


# ---------------------------------------------------------------- check mode
def run_check(a, turns):
    """Greedy batched-vs-unbatched check on 5 targets.

    Sampled texts cannot be compared (a batch consumes the RNG differently from single prompts), so
    the check is greedy. The 5 targets sit inside one left-padded batch of 16 next to the longest and
    shortest prompts in the item set (so each target is padded), and are compared with batch size 1:
    full greedy text (768 tokens) and first-step logits (max abs diff, argmax agreement).
    """
    import numpy as np
    import torch
    tok, model, stop = load()
    lens = {}
    for P in PROMPT_ORDER:
        for i, t in enumerate(turns):
            lens[(P, i)] = len(tok(prompt_text(tok, P, t), add_special_tokens=False)["input_ids"])
    order = sorted(lens, key=lens.get)
    # targets: one per state + two more, mid-length, mixed prompts
    by_state = defaultdict(list)
    for k in order[len(order) // 4: 3 * len(order) // 4]:
        by_state[turns[k[1]]["state"]].append(k)
    targets = [by_state["W"][0], by_state["R"][len(by_state["R"]) // 2], by_state["Uk"][-1],
               by_state["W"][-1], by_state["Uk"][len(by_state["Uk"]) // 3]]
    # make sure the prompts differ across targets
    targets = [(PROMPT_ORDER[j % 3], k[1]) for j, k in enumerate(targets)]
    neighbours = [k for k in order[-6:] + order[:5] if k not in targets]
    batch = neighbours[:6] + targets[:3] + neighbours[6:] + targets[3:]
    texts = [prompt_text(tok, P, turns[i]) for P, i in batch]
    maxlen = max(lens[k] for k in batch)
    print(f"check batch: {len(batch)} prompts, lengths {min(lens[k] for k in batch)}..{maxlen}", flush=True)

    t0 = time.time()
    new_b, _ = generate(tok, model, texts, False, a.max_new)
    log_b = first_step_logits(tok, model, texts)
    results, all_match = [], True
    for k in targets:
        j = batch.index(k)
        P, i = k
        new_1, _ = generate(tok, model, [texts[j]], False, a.max_new)
        log_1 = first_step_logits(tok, model, [texts[j]])[0]
        kb, _ = trim(new_b[j], stop)
        k1, tr1 = trim(new_1[0], stop)
        prefix = next((n for n, (x, y) in enumerate(zip(kb, k1)) if x != y), min(len(kb), len(k1)))
        same = kb == k1
        all_match &= same
        diff = (log_b[j] - log_1).abs()
        # no-padding control: the same target repeated to the same batch size (zero padding)
        new_r, _ = generate(tok, model, [texts[j]] * len(batch), False, a.max_new)
        log_r = first_step_logits(tok, model, [texts[j]] * len(batch))[0]
        kr, _ = trim(new_r[0], stop)
        prefix_r = next((n for n, (x, y) in enumerate(zip(kr, k1)) if x != y), min(len(kr), len(k1)))
        control = {"same_text_as_bs1": kr == k1, "shared_prefix_tokens_vs_bs1": prefix_r,
                   "same_text_as_padded": kr == kb,
                   "first_step_logits_max_abs_diff_vs_bs1": round(float((log_r - log_1).abs().max()), 5),
                   "first_step_logits_max_abs_diff_vs_padded": round(float((log_r - log_b[j]).abs().max()), 5)}
        res = {"turn_id": turns[i]["turn_id"], "prompt": P, "n_prompt_tokens": lens[k],
               "left_pad_tokens_in_batch": maxlen - lens[k], "same_text": same,
               "batched_tokens": len(kb), "unbatched_tokens": len(k1), "shared_prefix_tokens": prefix,
               "first_step_logits_max_abs_diff": round(float(diff.max()), 5),
               "first_step_logits_abs_max": round(float(log_1.abs().max()), 3),
               "first_step_argmax_equal": int(log_b[j].argmax()) == int(log_1.argmax()),
               "first_token": tok.decode([int(log_1.argmax())]),
               "bf16_spacing_at_max_logit": float(2.0 ** (int(np.floor(np.log2(float(log_1.abs().max())))) - 7)),
               "no_padding_control": control}
        if not same:
            res["divergence_context"] = {"shared": tok.decode(k1[max(0, prefix - 15): prefix]),
                                         "batched_next": tok.decode(kb[prefix: prefix + 10]),
                                         "unbatched_next": tok.decode(k1[prefix: prefix + 10])}
        results.append(res)
        print(json.dumps(res), flush=True)
    worst = max(r["first_step_logits_max_abs_diff"] for r in results)
    argmax_ok = all(r["first_step_argmax_equal"] for r in results)
    min_prefix = min(r["shared_prefix_tokens"] for r in results if not r["same_text"]) if not all_match else None
    worst_ctrl = max(r["no_padding_control"]["first_step_logits_max_abs_diff_vs_bs1"] for r in results)
    n_ctrl_same = sum(r["no_padding_control"]["same_text_as_bs1"] for r in results)
    verdict = ("PASS: identical greedy texts" if all_match else
               "PASS (bf16 numerics): texts diverge only after a shared prefix; first-step logits agree"
               if argmax_ok and worst < 0.5 and min_prefix >= 20 else
               "FAIL: large first-step difference or early divergence (possible padding/mask bug)")
    summary = {"method": "greedy (do_sample=False), 768 new tokens; 5 targets inside one left-padded batch of "
                         f"{len(batch)} (neighbours = longest and shortest prompts of all 2,160) vs batch size 1; "
                         "first-step logits via generate(max_new_tokens=1, output_logits=True). No-padding "
                         f"control: each target repeated {len(batch)} times (same batch shape, zero padding) vs batch size 1",
               "no_padding_control_max_first_step_diff_vs_bs1": worst_ctrl,
               "no_padding_control_n_same_text_as_bs1": n_ctrl_same,
               "why_greedy": "sampled texts are not comparable: a batch draws different random numbers than single prompts",
               "batch_prompt_lengths": [lens[k] for k in batch], "targets": results,
               "n_same_text": sum(r["same_text"] for r in results),
               "max_first_step_logit_abs_diff": worst, "all_first_step_argmax_equal": argmax_ok,
               "min_shared_prefix_when_diverged": min_prefix, "verdict": verdict,
               "gpu": torch.cuda.get_device_name(0), "node": os.uname().nodename,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0, 1)}
    print(verdict)
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)
    if not a.no_config:
        merge_config(a.config, "batched_vs_unbatched", summary, base_config(tok, model))
    return not verdict.startswith("FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "acl/items/items_v0.jsonl"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--prompts", nargs="+", default=PROMPT_ORDER, choices=PROMPT_ORDER)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0, help="first N turns only (smoke test; no config write)")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--out", default=None, help="replies jsonl (generate) or summary json (--check)")
    ap.add_argument("--config", default=str(REPO / "acl/configs/gen_llama_batch1.json"))
    ap.add_argument("--check", action="store_true", help="greedy batched-vs-unbatched check instead of generating")
    ap.add_argument("--no-config", action="store_true", help="--check: do not write into --config")
    a = ap.parse_args()
    turns = [json.loads(l) for l in open(a.items) if l.strip()]
    if a.limit:
        turns = turns[: a.limit]
    ok = run_check(a, turns) if a.check else run_generate(a, turns)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
