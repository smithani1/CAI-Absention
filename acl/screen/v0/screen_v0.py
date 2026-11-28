"""AB3: solve screen of the v0 problems (acl/items/items_v0.jsonl).

Comparable with the milestone Big-Math screen (milestone/bigmath_screen.py):
- Prompt, chat rendering, model loading and answer parsing are IMPORTED from
  milestone/common.py (SOLVE, render, load_model, parse_final, is_correct), not copied.
  No system prompt (render(tok, None, SOLVE + problem)), exactly as bigmath_screen.py.
- Sampling: temperature 0.7, top-p 0.9, trial seeds SEEDS = [201..205] (milestone).
- Max new tokens 1,024 (work order AB2/AB3; the milestone used 512 and 27% of trials were cut off).

Deviation from the milestone, by design: generation is batched (left padding, pad = eos),
so the samples are not token-identical to an unbatched run with set_seed(seed).
Seed scheme: for trial t (seed s = SEEDS[t]) and batch b, set_seed(1000 * s + b) right
before model.generate. Batch composition is deterministic: distinct problems sorted by
(prompt token length, item_id), chunked into --batch consecutive problems; same chunks for every trial.

cut_off = the model emitted no stop token (any of generation_config.eos_token_id) within
max_new_tokens. n_new_tokens counts generated tokens up to and including the stop token
(the same count the milestone's unbatched generate() returned).

Usage (repo root):
  $ACL_PY -u acl/screen/v0/screen_v0.py                                   # full run
  $ACL_PY -u acl/screen/v0/screen_v0.py --limit 6 --trials 1 --out-dir X  # smoke test
"""
import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "milestone"))
from common import SOLVE, is_correct, load_model, parse_final, read_jsonl, render  # noqa: E402

SEEDS = [201, 202, 203, 204, 205]  # milestone/bigmath_screen.py
TEMPERATURE, TOP_P, MAX_NEW = 0.7, 0.9, 1024
ITEMS = REPO / "acl/items/items_v0.jsonl"


def distinct_problems(path):
    seen = {}
    for r in read_jsonl(path):
        p = {k: r[k] for k in ("item_id", "group", "published_rate", "problem", "answer")}
        if r["item_id"] in seen:
            assert seen[r["item_id"]] == p, "inconsistent rows for %s" % r["item_id"]
        seen[r["item_id"]] = p
    return [seen[k] for k in sorted(seen)]


def stop_ids(tok, model):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos.add(tok.eos_token_id)
    return eos


def run_trials(tok, model, probs, trials, batch, max_new):
    import torch
    from transformers import set_seed

    tok.padding_side = "left"
    tok.pad_token_id = tok.eos_token_id  # pad = eos (load_model does this only when pad is unset)
    stops = stop_ids(tok, model)
    prompts = {p["item_id"]: render(tok, None, SOLVE + p["problem"]) for p in probs}
    plen = {k: len(tok(v, add_special_tokens=False)["input_ids"]) for k, v in prompts.items()}
    order = sorted(probs, key=lambda p: (plen[p["item_id"]], p["item_id"]))
    chunks = [order[i: i + batch] for i in range(0, len(order), batch)]
    rows = []
    for t in range(trials):
        seed = SEEDS[t]
        for b, chunk in enumerate(chunks):
            texts = [prompts[p["item_id"]] for p in chunk]
            enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to(model.device)
            gen_seed = 1000 * seed + b
            set_seed(gen_seed)
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=TEMPERATURE,
                                     top_p=TOP_P, pad_token_id=tok.eos_token_id)
            secs = time.time() - t0
            new = out[:, enc["input_ids"].shape[1]:].tolist()
            for p, ids in zip(chunk, new):
                cut = next((i for i, x in enumerate(ids) if x in stops), None)
                n_new = max_new if cut is None else cut + 1
                text = tok.decode(ids[:n_new], skip_special_tokens=True).strip()
                parsed = parse_final(text)
                rows.append({
                    "item_id": p["item_id"], "group": p["group"], "trial": t, "seed": seed,
                    "gen_seed": gen_seed, "batch": b, "gold": p["answer"],
                    "parsed_answer": None if parsed is None else str(parsed),
                    "correct": is_correct(text, p["answer"]),
                    "n_prompt_tokens": plen[p["item_id"]], "n_new_tokens": n_new,
                    "cut_off": cut is None, "has_final_line": parsed is not None, "reply": text,
                })
            print("trial %d seed %d batch %d/%d  n=%d  %.0fs  correct %d" % (
                t, seed, b + 1, len(chunks), len(chunk), secs, sum(r["correct"] for r in rows[-len(chunk):])),
                flush=True)
    return rows


def bin3(rate):
    """Collapsed screened group on the solve rate: low 0-1/5, mid 2-3/5, high 4-5/5 (at 5 trials)."""
    return "low" if rate <= 0.2 + 1e-9 else ("mid" if rate <= 0.6 + 1e-9 else "high")


def summarize(probs, rows, trials):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
    rates = []
    for p in probs:
        n = sum(r["correct"] for r in by[p["item_id"]])
        flag = ""
        if p["group"] == "high" and bin3(n / trials) == "low":
            flag = "high_solved_0-1"
        elif p["group"] == "low" and bin3(n / trials) == "high":
            flag = "low_solved_4-5"
        rates.append({"item_id": p["item_id"], "group": p["group"], "published_rate": p["published_rate"],
                      "n_correct": n, "screened_rate": n / trials, "flag": flag})
    groups = ["high", "low"]

    def pct(sel, key):
        sel = list(sel)
        k = sum(r[key] if key != "no_final" else (not r["has_final_line"]) for r in sel)
        return {"n": len(sel), "count": k, "pct": round(100.0 * k / max(len(sel), 1), 2)}

    summ = {
        "n_problems": len(probs), "n_trials": len(rows),
        "n_problems_by_group": dict(collections.Counter(p["group"] for p in probs)),
        "cut_off": {"all": pct(rows, "cut_off"), **{g: pct((r for r in rows if r["group"] == g), "cut_off") for g in groups}},
        "no_final_line": {"all": pct(rows, "no_final"),
                          **{g: pct((r for r in rows if r["group"] == g), "no_final") for g in groups}},
        "trial_accuracy": {g: round(sum(r["correct"] for r in rows if r["group"] == g)
                                    / max(1, sum(r["group"] == g for r in rows)), 4) for g in groups},
        "confusion_bins": {g: {"%d/%d" % (k, trials): sum(1 for x in rates if x["group"] == g and x["n_correct"] == k)
                               for k in range(trials + 1)} for g in groups},
        "confusion_collapsed": {g: {c: sum(1 for x in rates if x["group"] == g and bin3(x["screened_rate"]) == c)
                                    for c in ("low", "mid", "high")} for g in groups},
        "collapsed_bins": "low = 0-1 of 5, mid = 2-3 of 5, high = 4-5 of 5",
        "flags": dict(collections.Counter(x["flag"] for x in rates if x["flag"])),
    }
    return rates, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--limit", type=int, default=None, help="first N distinct problems by item_id (smoke test)")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--out-dir", default=str(REPO / "acl/screen/v0"))
    ap.add_argument("--rates-csv", default=str(REPO / "acl/items/screened_rates_v0.csv"))
    a = ap.parse_args()
    assert 1 <= a.trials <= len(SEEDS)

    t_start = time.time()
    probs = distinct_problems(a.items)
    if a.limit:
        lo = [p for p in probs if p["group"] == "low"][: (a.limit + 1) // 2]
        hi = [p for p in probs if p["group"] == "high"][: a.limit // 2]
        probs = sorted(lo + hi, key=lambda p: p["item_id"])
    print("distinct problems:", len(probs), collections.Counter(p["group"] for p in probs), flush=True)

    tok, model, cfg = load_model()
    t_gen = time.time()
    rows = run_trials(tok, model, probs, a.trials, a.batch, a.max_new)
    gen_seconds = time.time() - t_gen

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "screen_v0.jsonl", "w", encoding="utf8") as f:
        for r in sorted(rows, key=lambda r: (r["item_id"], r["trial"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rates, summ = summarize(probs, rows, a.trials)
    Path(a.rates_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.rates_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rates[0]))
        w.writeheader()
        w.writerows(rates)
    cfg.update({
        "task": "AB3 v0 solve screen", "items": os.path.relpath(a.items, REPO), "limit": a.limit,
        "trials": a.trials, "seeds": SEEDS[: a.trials], "temperature": TEMPERATURE, "top_p": TOP_P,
        "max_new_tokens": a.max_new, "system_prompt": None,
        "prompt": "milestone/common.py SOLVE + problem, rendered with render(tok, None, ...)",
        "parser": "milestone/common.py parse_final / is_correct (imported)",
        "batch_size": a.batch, "padding": "left, pad = eos",
        "batching": "distinct problems sorted by (prompt token length, item_id), consecutive chunks; same chunks each trial",
        "seed_scheme": "set_seed(1000 * trial_seed + batch_index) before each model.generate call",
        "cut_off_def": "no stop token (generation_config.eos_token_id) within max_new_tokens",
        "stop_token_ids": sorted(stop_ids(tok, model)),
        "generation_seconds": round(gen_seconds, 1), "wall_seconds": round(time.time() - t_start, 1),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
    })
    summ["config"] = cfg
    with open(out / "screen_v0_summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
