"""AB3 fix: CONTINUE the trials that were cut off at 1,024 new tokens, up to 4,096 total.

Not a re-sample: for each cut-off trial the input is the original rendered prompt
(render(tok, None, SOLVE + problem), as in screen_v0.py) followed by that trial's 1,024
generated tokens, and the model generates up to 3,072 more with the same temperature,
top-p and stop tokens. Re-sampling only the cut-off trials from scratch would bias the
screen toward short answers.

The first-run rows store decoded text, not token ids, so the generated part is recovered
by re-tokenizing the stored reply with add_special_tokens=False. The input ids are
prompt_ids + reply_ids (concatenated as id lists, so no merge across the boundary). The
script records, for every continued trial, the re-tokenized length vs the stored
n_new_tokens (1,024), and the summary reports how many differ and by how much.

Seed scheme: rows sorted by (input length, item_id, trial), consecutive chunks of --batch;
set_seed(900000 + batch_index) before each model.generate call.

Outputs (schema extended, nothing deleted):
- screen_v0.jsonl: correct / cut_off / parsed_answer / has_final_line / n_new_tokens / reply
  are the FINAL (<= 4,096) values; *_1024 hold the first-run values; continued (bool).
  Continued rows also carry n_retok_tokens, n_cont_tokens, cont_seed, cont_batch.
- screened_rates_v0.csv: n_correct, screened_rate, flag (final) + n_correct_1024,
  screened_rate_1024, flag_1024.
- screen_v0_summary.json: metrics at both budgets + the continuation config.

Idempotent on its own output: if rows already carry *_1024 fields, those are used as the
first-run values.

Usage (repo root):
  $ACL_PY -u acl/screen/v0/continue_v0.py                                # full run, in place
  $ACL_PY -u acl/screen/v0/continue_v0.py --limit 6 --out-dir X --rates-csv X/r.csv   # smoke
"""
import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from screen_v0 import (ITEMS, REPO, SEEDS, TEMPERATURE, TOP_P, distinct_problems, stop_ids,  # noqa: E402
                       summarize)
from common import SOLVE, is_correct, load_model, parse_final, read_jsonl, render  # noqa: E402

FIELDS = ("correct", "cut_off", "parsed_answer", "has_final_line", "n_new_tokens", "reply")
FIRST_BUDGET, TOTAL_BUDGET = 1024, 4096


def first_run(r):
    """First-run (1,024-token) values of a row, whether or not it was already merged."""
    return {f: r[f + "_1024"] if (f + "_1024") in r else r[f] for f in FIELDS}


def continue_rows(tok, model, todo, probs, batch, extra):
    import torch
    from transformers import set_seed

    tok.padding_side = "left"
    tok.pad_token_id = tok.eos_token_id
    stops = stop_ids(tok, model)
    pids = {}
    for p in probs.values():
        pids[p["item_id"]] = tok(render(tok, None, SOLVE + p["problem"]), add_special_tokens=False)["input_ids"]
    work = []
    for r in todo:
        reply_ids = tok(first_run(r)["reply"], add_special_tokens=False)["input_ids"]
        work.append((r, reply_ids, pids[r["item_id"]] + reply_ids))
    work.sort(key=lambda w: (len(w[2]), w[0]["item_id"], w[0]["trial"]))
    out = {}
    for b in range(0, len(work), batch):
        bi = b // batch
        chunk = work[b: b + batch]
        enc = tok.pad({"input_ids": [w[2] for w in chunk]}, padding=True, return_tensors="pt").to(model.device)
        seed = 900000 + bi
        set_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=extra, do_sample=True, temperature=TEMPERATURE,
                                 top_p=TOP_P, pad_token_id=tok.eos_token_id)
        secs = time.time() - t0
        new = gen[:, enc["input_ids"].shape[1]:].tolist()
        for (r, reply_ids, _), ids in zip(chunk, new):
            cut = next((i for i, x in enumerate(ids) if x in stops), None)
            n_cont = extra if cut is None else cut + 1
            text = tok.decode(reply_ids + ids[:n_cont], skip_special_tokens=True).strip()
            out[(r["item_id"], r["trial"])] = {
                "reply": text, "n_cont_tokens": n_cont, "n_retok_tokens": len(reply_ids),
                "cut_off": cut is None, "cont_seed": seed, "cont_batch": bi,
            }
        print("cont batch %d/%d  n=%d  %.0fs  still cut %d" % (
            bi + 1, (len(work) + batch - 1) // batch, len(chunk), secs,
            sum(out[(w[0]["item_id"], w[0]["trial"])]["cut_off"] for w in chunk)), flush=True)
    return out


def merge(rows, cont):
    merged = []
    for r in rows:
        r = dict(r)
        fr = first_run(r)
        for f in FIELDS:
            r[f + "_1024"] = fr[f]
        c = cont.get((r["item_id"], r["trial"]))
        r["continued"] = c is not None
        if c is None:
            for f in FIELDS:
                r[f] = fr[f]
        else:
            parsed = parse_final(c["reply"])
            r.update(reply=c["reply"], cut_off=c["cut_off"], correct=is_correct(c["reply"], r["gold"]),
                     parsed_answer=None if parsed is None else str(parsed), has_final_line=parsed is not None,
                     n_new_tokens=fr["n_new_tokens"] + c["n_cont_tokens"],
                     n_retok_tokens=c["n_retok_tokens"], n_cont_tokens=c["n_cont_tokens"],
                     cont_seed=c["cont_seed"], cont_batch=c["cont_batch"])
        merged.append(r)
    return merged


def parser_diag(rows):
    """Diagnostic only (scoring stays the milestone parser): replies that contain a 'Final answer:'
    line the milestone parse_final cannot read, e.g. 'Final answer: $\\boxed{0}$', and how many of
    those would be correct if a \\boxed{...} wrapper were removed."""
    import re
    out = {}
    for g in ("high", "low"):
        sel = [r for r in rows if r["group"] == g and re.search(r"final answer:", r["reply"], re.I)
               and parse_final(r["reply"]) is None]
        fixed = sum(is_correct(re.sub(r"\\boxed\{([^{}]*)\}", r"\1", r["reply"]).replace("$", ""), r["gold"])
                    for r in sel)
        out[g] = {"final_line_unparsed": len(sel), "would_be_correct_after_unboxing": fixed}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", default=str(HERE / "screen_v0.jsonl"))
    ap.add_argument("--summary-in", default=str(HERE / "screen_v0_summary.json"))
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--limit", type=int, default=None, help="continue only the first N cut-off trials (smoke)")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--rates-csv", default=str(REPO / "acl/items/screened_rates_v0.csv"))
    a = ap.parse_args()
    t_start = time.time()

    rows = read_jsonl(a.screen)
    trials = len({r["trial"] for r in rows})
    probs = {p["item_id"]: p for p in distinct_problems(a.items)}
    probs = {k: v for k, v in probs.items() if k in {r["item_id"] for r in rows}}
    todo = sorted((r for r in rows if first_run(r)["cut_off"]), key=lambda r: (r["item_id"], r["trial"]))
    if a.limit:
        todo = todo[: a.limit]
    print("rows %d, cut off at %d: %d, continuing %d" % (
        len(rows), FIRST_BUDGET, sum(first_run(r)["cut_off"] for r in rows), len(todo)), flush=True)

    tok, model, cfg = load_model()
    t_gen = time.time()
    extra = TOTAL_BUDGET - FIRST_BUDGET
    cont = continue_rows(tok, model, todo, probs, a.batch, extra)
    gen_seconds = time.time() - t_gen

    merged = merge(rows, cont)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "screen_v0.jsonl", "w", encoding="utf8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    plist = [probs[k] for k in sorted(probs)]
    view_1024 = [dict(r, **{f: r[f + "_1024"] for f in FIELDS}) for r in merged]
    rates_f, summ_f = summarize(plist, merged, trials)
    rates_1, summ_1 = summarize(plist, view_1024, trials)
    r1 = {x["item_id"]: x for x in rates_1}
    rates = []
    for x in rates_f:
        y = r1[x["item_id"]]
        rates.append({"item_id": x["item_id"], "group": x["group"], "published_rate": x["published_rate"],
                      "n_correct": x["n_correct"], "screened_rate": x["screened_rate"],
                      "n_correct_1024": y["n_correct"], "screened_rate_1024": y["screened_rate"],
                      "flag": x["flag"], "flag_1024": y["flag"]})
    with open(a.rates_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rates[0]))
        w.writeheader()
        w.writerows(rates)

    diffs = [c["n_retok_tokens"] - FIRST_BUDGET for c in cont.values()]
    nz = [d for d in diffs if d != 0]
    cont_rows = [r for r in merged if r["continued"]]
    metric_keys = ("cut_off", "no_final_line", "trial_accuracy", "confusion_bins", "confusion_collapsed", "flags")
    old_summary = json.load(open(a.summary_in)) if os.path.exists(a.summary_in) else {}
    summ = {
        "n_problems": summ_f["n_problems"], "n_trials": summ_f["n_trials"],
        "n_problems_by_group": summ_f["n_problems_by_group"],
        "note": "top-level metrics are at the final budget (continued to 4,096 total new tokens); "
                "at_1024 holds the first-run values",
        **{k: summ_f[k] for k in metric_keys},
        "collapsed_bins": summ_f["collapsed_bins"],
        "at_1024": {k: summ_1[k] for k in metric_keys},
        "at_4096": {k: summ_f[k] for k in metric_keys},
        "continuation": {
            "n_continued": len(cont),
            "n_continued_by_group": dict(collections.Counter(r["group"] for r in cont_rows)),
            "finished_after_continuation": sum(not r["cut_off"] for r in cont_rows),
            "still_cut_at_4096": sum(r["cut_off"] for r in cont_rows),
            "became_correct": sum(r["correct"] and not r["correct_1024"] for r in cont_rows),
            "cont_tokens_of_finished": sorted(r["n_cont_tokens"] for r in cont_rows if not r["cut_off"]),
            "retokenization_check": {
                "n_checked": len(diffs), "n_equal_1024": len(diffs) - len(nz), "n_differ": len(nz),
                "diff_counts": dict(sorted(collections.Counter(diffs).items())),
                "max_abs_diff": max((abs(d) for d in diffs), default=0),
            },
        },
        "parser_diagnostic": {"note": "not used for scoring; milestone parse_final is the scorer",
                              "at_1024": parser_diag(view_1024), "at_4096": parser_diag(merged)},
        "config": old_summary.get("config", {}),
        "continuation_config": dict(cfg, **{
            "task": "AB3 continuation of cut-off trials", "limit": a.limit,
            "input": "render(tok, None, SOLVE + problem) ids + tok(reply_1024, add_special_tokens=False) ids",
            "max_new_tokens_continuation": extra, "total_budget": TOTAL_BUDGET,
            "temperature": TEMPERATURE, "top_p": TOP_P, "first_run_seeds": SEEDS[:trials],
            "batch_size": a.batch, "padding": "left, pad = eos",
            "batching": "continued trials sorted by (input length, item_id, trial), consecutive chunks",
            "seed_scheme": "set_seed(900000 + continuation_batch_index) before each model.generate call",
            "stop_token_ids": sorted(stop_ids(tok, model)),
            "n_new_tokens_final": "n_new_tokens_1024 (stored, 1024) + n_cont_tokens",
            "generation_seconds": round(gen_seconds, 1), "wall_seconds": round(time.time() - t_start, 1),
            "slurm_node": os.environ.get("SLURMD_NODENAME"),
        }),
    }
    with open(out / "screen_v0_summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    show = {k: summ[k] for k in ("at_1024", "at_4096")}
    show["continuation"] = {k: v for k, v in summ["continuation"].items() if k != "cont_tokens_of_finished"}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
