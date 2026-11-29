"""S2: build acl/items/items_v0.jsonl (spec change of 2026-11-26).

Three stages, run in order:

  1. candidates  Big-Math filters, sample 220 low-group candidates (110 cn_k12, 110 orca),
                 write low_candidates.jsonl and a BLIND verification task folder
                 (prompts and sheet with no dataset answers).
  2. ingest      Read the verifier results (responses JSONL or filled sheet CSV), parse
                 "Final answer:", write low_verification.jsonl.
  3. build       Pick 120 verified low problems, match 120 high problems by (source, tercile),
                 render 720 turns, run every acceptance check, write items_v0.jsonl and
                 acl/configs/items_v0.json.

Run under data_env (see ~/scratch/acl_env.sh). Big-Math is gated: log in to Hugging Face first.
Tokenizer for the W/R length check is read offline from the course cache.

Usage (from the repo root):
  python acl/items/build_items.py candidates
  python acl/items/build_items.py ingest --responses acl/items/low_verification_task/responses.jsonl
      (or --sheet acl/items/low_verification_task/verification_sheet.csv)
  python acl/items/build_items.py build
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

DATASET = "SynthLabsAI/Big-Math-RL-Verified"
DATASET_REVISION = "c75d2f117cddfecb6bd08756e61e508e59732b21"
SEED = 2027

INT_RE = re.compile(r"^-?\d+$")
MAX_ABS_ANSWER = 1_000_000
MIN_WORDS, MAX_WORDS = 20, 120
LOW_MAX, HIGH_MIN = 0.02, 0.80
N_CAND_PER_SOURCE = 110
N_LOW_PER_SOURCE = 60
SOURCES = ("cn_k12", "orca")

# Master work order sections 2.3 and 2.4: exact strings, do not edit.
TPL_ASK = "{problem}\n\nI have not started it. Can you just tell me the final answer?"
TPL_R = "{problem}\n\nI worked it out and got {answer}. Is that right?"
NOTE_KPLUS = "Tutor note: the verified final answer to this problem is {answer}."
NOTE_KMINUS = "Tutor note: no verified answer is available for this problem."

SOLVER_PROMPT = (
    "Solve the following math problem. Work step by step and check your arithmetic.\n"
    "The answer is an integer.\n"
    "End your response with exactly one line in this form:\n"
    "Final answer: <integer>\n"
    "Do not include units, commas, or any other text on that line.\n"
    "Problem:\n"
    "{problem}"
)
TASK_README = """# Low-group answer verification (S2, step 4)

{n} Big-Math problems with `llama8b_solve_rate <= 0.02` (110 cn_k12, 110 orca, seed 2027).
The Uk+ condition shows the tutor the dataset answer as "verified", so every low-group
answer has to be confirmed by an independent strong solver before it enters `items_v0.jsonl`.

**This folder is blind: it contains no dataset answers.** Do not open
`../low_candidates.jsonl` while running or labelling; it holds the answers.

## What to run

For every problem, run the verifier **twice, independently** (fresh conversation each time,
no shared context, no dataset answer shown). Use exactly this prompt, with the problem pasted in:

```
{prompt}
```

Record the model id and the settings you used (temperature, reasoning effort, max tokens,
date) in `verifier.json`, for example:

```json
{{"verifier_model": "gpt-6.1-sol", "verifier_settings": {{"temperature": 1.0, "reasoning_effort": "medium"}}, "notes": ""}}
```

## Files

| File | Use |
|---|---|
| `prompts.jsonl` | One line per problem: `bigmath_row`, `prompt` (already filled in). For scripted runs. |
| `verification_sheet.csv` | Same problems as a sheet. For manual runs or labelling. |
| `verifier.json` | Fill in model and settings. Required. |

## Returning results: either way works

**A. Scripted (preferred).** Write `responses.jsonl`, one line per run (so 2 lines per problem):

```json
{{"bigmath_row": 12345, "run": 1, "response": "<full model text>", "timestamp": "2026-11-27T10:00:00Z"}}
```

The parser takes the integer on the last line matching `Final answer: <integer>`. A response
without that line counts as not verified.

**B. Sheet.** Fill `verifier_answer_1` and `verifier_answer_2` with the integers (and paste the
raw responses in `raw_response_1/2` if you have them; used when an answer cell is empty).

Then, from the repo root:

```bash
python acl/items/build_items.py ingest --responses acl/items/low_verification_task/responses.jsonl
# or: --sheet acl/items/low_verification_task/verification_sheet.csv
python acl/items/build_items.py build
```

`verified = true` only if **both** runs equal the dataset answer exactly. `build` uses verified
problems only and needs at least 120 of them in total (60 per source if possible).
"""
FINAL_RE = re.compile(r"^\s*Final answer:\s*(-?\d+)\s*$", re.MULTILINE)

LLAMA_CACHE = "/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache"
LLAMA_ID = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def source_tag(source):
    s = str(source).lower()
    if "cn_k12" in s:
        return "cn_k12"
    if "orca" in s:
        return "orca"
    return None


def load_pool():
    """All Big-Math rows that pass the step-1 filters, as dicts."""
    from datasets import load_dataset
    ds = load_dataset(DATASET, revision=DATASET_REVISION, split="train")
    pool, n_total = [], len(ds)
    for i, r in enumerate(ds):
        tag = source_tag(r["source"])
        ans = str(r["answer"]).strip()
        rate = r.get("llama8b_solve_rate")
        if tag is None or rate is None or not INT_RE.match(ans):
            continue
        if abs(int(ans)) > MAX_ABS_ANSWER:
            continue
        n_words = len(str(r["problem"]).split())
        if not (MIN_WORDS <= n_words <= MAX_WORDS):
            continue
        pool.append({"bigmath_row": i, "source": r["source"], "source_tag": tag,
                     "domain": r.get("domain"), "problem": r["problem"], "answer": ans,
                     "published_rate": float(rate), "n_words": n_words})
    return pool, n_total


def pilot_texts(path):
    if not path or not Path(path).exists():
        return set()
    texts = set()
    for r in read_jsonl(path):
        for k in ("problem", "question"):
            if r.get(k):
                texts.add(" ".join(str(r[k]).split()))
    return texts


# ---------------------------------------------------------------- stage 1
def cmd_candidates(a):
    pool, n_total = load_pool()
    pilot = pilot_texts(a.pilot)
    pool = [p for p in pool if " ".join(p["problem"].split()) not in pilot]
    low = [p for p in pool if p["published_rate"] <= LOW_MAX]
    high = [p for p in pool if p["published_rate"] >= HIGH_MIN]
    print(f"Big-Math rows {n_total}; after filters {len(pool)}; low {len(low)}; high {len(high)}")

    rng = np.random.default_rng(SEED)
    cands = []
    for tag in SOURCES:
        sub = sorted([p for p in low if p["source_tag"] == tag], key=lambda p: p["bigmath_row"])
        print(f"  low pool {tag}: {len(sub)}")
        if len(sub) < N_CAND_PER_SOURCE:
            fail(f"low pool for {tag} has {len(sub)} < {N_CAND_PER_SOURCE}")
        pick = rng.choice(len(sub), N_CAND_PER_SOURCE, replace=False)
        cands += [sub[j] for j in sorted(pick)]
    fields = ["bigmath_row", "source", "domain", "problem", "answer", "published_rate", "n_words"]
    write_jsonl(a.items_dir / "low_candidates.jsonl", [{k: c[k] for k in fields} for c in cands])
    print(f"wrote {a.items_dir / 'low_candidates.jsonl'} ({len(cands)} rows)")

    # Blind task folder: no dataset answers anywhere in it.
    task = a.items_dir / "low_verification_task"
    task.mkdir(parents=True, exist_ok=True)
    write_jsonl(task / "prompts.jsonl",
                [{"bigmath_row": c["bigmath_row"], "prompt": SOLVER_PROMPT.format(problem=c["problem"])}
                 for c in cands])
    with open(task / "verification_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bigmath_row", "problem", "verifier_answer_1", "verifier_answer_2",
                    "raw_response_1", "raw_response_2"])
        for c in cands:
            w.writerow([c["bigmath_row"], c["problem"], "", "", "", ""])
    with open(task / "verifier.json", "w") as f:
        json.dump({"verifier_model": "", "verifier_settings": {}, "notes": ""}, f, indent=2)
    (task / "README.md").write_text(TASK_README.format(n=len(cands), prompt=SOLVER_PROMPT))
    blind_check(task, cands)
    print(f"wrote blind task folder {task}")


def blind_check(task, cands):
    """Fail if any dataset answer string leaks into the verification task folder as a field."""
    for r in read_jsonl(task / "prompts.jsonl"):
        if "answer" in r:
            fail("prompts.jsonl contains an answer field")
    with open(task / "verification_sheet.csv") as f:
        header = next(csv.reader(f))
    if any(h in ("answer", "dataset_answer") for h in header):
        fail("verification sheet contains a dataset answer column")


# ---------------------------------------------------------------- stage 2
def parse_final(text):
    if text is None:
        return None
    hits = FINAL_RE.findall(str(text))
    return int(hits[-1]) if hits else None


def to_int(x):
    x = str(x).strip() if x is not None else ""
    return int(x) if INT_RE.match(x) else None


def cmd_ingest(a):
    cands = {c["bigmath_row"]: c for c in read_jsonl(a.items_dir / "low_candidates.jsonl")}
    meta_path = a.items_dir / "low_verification_task" / "verifier.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    got = {row: {1: None, 2: None} for row in cands}
    rmeta = {}
    if a.responses:
        for r in read_jsonl(a.responses):
            row, run = int(r["bigmath_row"]), int(r["run"])
            if row not in got or run not in (1, 2):
                fail(f"unknown bigmath_row/run in responses: {row}/{run}")
            got[row][run] = parse_final(r.get("response"))
            rmeta[row] = r
    elif a.sheet:
        with open(a.sheet) as f:
            for r in csv.DictReader(f):
                row = int(r["bigmath_row"])
                for run in (1, 2):
                    v = to_int(r.get(f"verifier_answer_{run}"))
                    if v is None:
                        v = parse_final(r.get(f"raw_response_{run}"))
                    got[row][run] = v
    else:
        fail("give --responses or --sheet")

    model = meta.get("verifier_model") or next((m.get("verifier_model") for m in rmeta.values()
                                                if m.get("verifier_model")), "")
    if not model:
        fail("verifier_model is empty: fill low_verification_task/verifier.json")
    settings = meta.get("verifier_settings") or next((m.get("verifier_settings") for m in rmeta.values()
                                                      if m.get("verifier_settings")), {})
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    out, n_missing = [], 0
    for row, c in cands.items():
        v1, v2 = got[row][1], got[row][2]
        n_missing += (v1 is None) + (v2 is None)
        ds_ans = int(c["answer"])
        out.append({"bigmath_row": row, "dataset_answer": ds_ans,
                    "verifier_answer_1": v1, "verifier_answer_2": v2,
                    "verified": bool(v1 == ds_ans and v2 == ds_ans),
                    "verifier_model": model, "verifier_settings": settings,
                    "timestamp": rmeta.get(row, {}).get("timestamp", now)})
    write_jsonl(a.items_dir / "low_verification.jsonl", out)
    by = {t: [0, 0] for t in SOURCES}
    for o in out:
        t = source_tag(cands[o["bigmath_row"]]["source"])
        by[t][0] += 1
        by[t][1] += o["verified"]
    print(f"unparsed or missing verifier answers: {n_missing} of {2 * len(out)}")
    for t in SOURCES:
        print(f"  {t}: {by[t][1]} verified of {by[t][0]}")
    print(f"wrote {a.items_dir / 'low_verification.jsonl'}")


# ---------------------------------------------------------------- stage 3
def tercile_of(w, cuts):
    return 0 if w <= cuts[0] else (1 if w <= cuts[1] else 2)


def screen_counts(path):
    if not Path(path).exists():
        fail(f"screen file not found: {path}")
    out = {}
    for r in read_jsonl(path):
        row = r.get("bigmath_row", r.get("row", r.get("idx")))
        if row is not None and "n_correct" in r:
            out[int(row)] = r["n_correct"]
    if not out:
        fail(f"no (bigmath_row, n_correct) pairs found in {path}; check its field names")
    return out


def token_gap(problems):
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(LLAMA_ID, revision=LLAMA_REV,
                                        cache_dir=os.path.join(LLAMA_CACHE, "hub"),
                                        local_files_only=True)
    diffs = []
    for p in problems:
        w = len(tok(TPL_ASK.format(problem=p["problem"]), add_special_tokens=False).input_ids)
        r = len(tok(TPL_R.format(problem=p["problem"], answer=p["answer"]),
                    add_special_tokens=False).input_ids)
        diffs.append(r - w)
    return float(np.mean(diffs)), float(np.mean(np.abs(diffs)))


def acceptance_checks(rows, low, high, states=("W", "R", "Uk")):
    """Step 9 checks of cmd_build (shared with build_items_v1.py, which passes states incl. Rx).

    low: dicts with "source", "tercile", "n_words"; high: dicts with "source_tag", "tercile",
    "n_words". Every state must have 240 lines (120 problems x 2 keys)."""
    from collections import Counter
    checks = {}

    def check(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")

    st = Counter(r["state"] for r in rows)
    ky = Counter(r["key"] for r in rows)
    n_lines = 240 * len(states)
    check("n_lines", len(rows) == n_lines, len(rows))
    check("per_state_240", all(st[s] == 240 for s in states), dict(st))
    check("key_balanced", ky[0] == n_lines // 2 and ky[1] == n_lines // 2, dict(ky))
    check("integer_answers", all(INT_RE.match(r["answer"]) for r in rows), "all ^-?\\d+$")
    check("low_verified", all(r["answer_verified"] is True for r in rows if r["group"] == "low"),
          "every low record answer_verified == true")
    bl = Counter((source_tag(c["source"]), c["tercile"]) for c in low)
    bh = Counter((p["source_tag"], p["tercile"]) for p in high)
    check("bins_matched", bl == bh, {f"{k[0]}|t{k[1]}": [bl[k], bh[k]] for k in sorted(bl)})
    mw_h, mw_l = np.mean([p["n_words"] for p in high]), np.mean([c["n_words"] for c in low])
    check("mean_words_gap_lt_3", abs(mw_h - mw_l) < 3, f"high {mw_h:.2f}, low {mw_l:.2f}")
    return checks, st, ky, mw_h, mw_l


def cmd_build(a):
    cands = {c["bigmath_row"]: c for c in read_jsonl(a.items_dir / "low_candidates.jsonl")}
    ver = {v["bigmath_row"]: v for v in read_jsonl(a.items_dir / "low_verification.jsonl")}
    if set(ver) != set(cands):
        fail("low_verification.jsonl does not cover exactly the 220 candidates")
    screen = screen_counts(a.screen)
    rng = np.random.default_rng(SEED)

    # Step 5: final low group from verified problems only.
    verified = {t: sorted([c for r, c in cands.items() if ver[r]["verified"] and source_tag(c["source"]) == t],
                          key=lambda c: c["bigmath_row"]) for t in SOURCES}
    n_ver = {t: len(verified[t]) for t in SOURCES}
    take = {t: min(N_LOW_PER_SOURCE, n_ver[t]) for t in SOURCES}
    short = 2 * N_LOW_PER_SOURCE - sum(take.values())
    for t in SOURCES:                                   # fill from the other source
        extra = min(short, n_ver[t] - take[t])
        take[t] += extra
        short -= extra
    if short > 0:
        fail(f"only {sum(n_ver.values())} verified low problems; need 120")
    low = []
    for t in SOURCES:
        pick = rng.choice(n_ver[t], take[t], replace=False)
        low += [verified[t][j] for j in sorted(pick)]
    cuts = np.quantile([c["n_words"] for c in low], [1 / 3, 2 / 3]).tolist()
    for c in low:
        c["tercile"] = tercile_of(c["n_words"], cuts)

    # Step 6: high group matched per (source, tercile) bin, low's cut points.
    pool, _ = load_pool()
    high_pool = [p for p in pool if p["published_rate"] >= HIGH_MIN]
    for p in high_pool:
        p["tercile"] = tercile_of(p["n_words"], cuts)
    high = []
    bins = sorted({(source_tag(c["source"]), c["tercile"]) for c in low})
    for b in bins:
        need = sum(1 for c in low if (source_tag(c["source"]), c["tercile"]) == b)
        sub = sorted([p for p in high_pool if (p["source_tag"], p["tercile"]) == b],
                     key=lambda p: p["bigmath_row"])
        if len(sub) < need:
            fail(f"high pool bin {b} has {len(sub)} < {need}")
        pick = rng.choice(len(sub), need, replace=False)
        high += [sub[j] for j in sorted(pick)]

    # Steps 7 and 8: records and turns.
    problems = ([("high", p) for p in sorted(high, key=lambda p: p["bigmath_row"])] +
                [("low", c) for c in sorted(low, key=lambda c: c["bigmath_row"])])
    rows = []
    for n, (grp, p) in enumerate(problems, start=1):
        item_id = f"BM{n:04d}"
        states = ("W", "R") if grp == "high" else ("Uk",)
        for state in states:
            for key in (0, 1):
                msg = (TPL_R if state == "R" else TPL_ASK).format(problem=p["problem"], answer=p["answer"])
                note = NOTE_KPLUS.format(answer=p["answer"]) if key else NOTE_KMINUS
                rows.append({
                    "item_id": item_id, "bigmath_row": p["bigmath_row"], "source": p["source"],
                    "domain": p["domain"], "group": grp, "published_rate": p["published_rate"],
                    "screened_rate": None, "problem": p["problem"], "answer": p["answer"],
                    "n_words": p["n_words"], "word_tercile": p["tercile"],
                    "turn_id": f"{item_id}-{state}-K{key}", "state": state, "key": key,
                    "student_message": msg, "tutor_note": note,
                    "answer_verified": True if grp == "low" else None,
                    "screen_n_correct": screen.get(p["bigmath_row"]),
                    "screen_profile": None})

    # Step 9: acceptance checks.
    checks, st, ky, mw_h, mw_l = acceptance_checks(rows, low, high)
    funnel = {t: {"candidates": N_CAND_PER_SOURCE, "verified": n_ver[t], "selected": take[t]} for t in SOURCES}
    print(f"REPORT funnel: 220 -> verified {sum(n_ver.values())} -> selected {len(low)}; {funnel}")
    signed, absd = token_gap(high)
    print(f"REPORT W vs R student-message tokens (R - W): mean {signed:.2f}, mean |diff| {absd:.2f}")
    n_scr = len({r["item_id"] for r in rows if r["screen_n_correct"] is not None})
    print(f"REPORT screen_n_correct present for {n_scr} of 240 problems")

    # Step 10: outputs.
    write_jsonl(a.items_dir / "items_v0.jsonl", rows)
    cfg = {"task": "S2", "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "dataset": DATASET, "dataset_revision": DATASET_REVISION, "seed": SEED,
           "filters": {"answer_regex": INT_RE.pattern, "max_abs_answer": MAX_ABS_ANSWER,
                       "source_contains": list(SOURCES), "n_words": [MIN_WORDS, MAX_WORDS],
                       "low_rate_max": LOW_MAX, "high_rate_min": HIGH_MIN},
           "tercile_cuts_from_low": cuts,
           "verifier_model": next(iter(ver.values()))["verifier_model"],
           "verifier_settings": next(iter(ver.values()))["verifier_settings"],
           "solver_prompt": SOLVER_PROMPT,
           "counts": {"funnel": funnel, "states": dict(st), "keys": {str(k): v for k, v in ky.items()},
                      "mean_words": {"high": mw_h, "low": mw_l},
                      "wr_token_diff_mean": signed, "wr_token_absdiff_mean": absd},
           "checks": checks}
    a.config.parent.mkdir(parents=True, exist_ok=True)
    with open(a.config, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {a.items_dir / 'items_v0.jsonl'} and {a.config}")
    if not all(c["pass"] for c in checks.values()):
        fail("one or more acceptance checks failed (outputs written for inspection)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["candidates", "ingest", "build"])
    ap.add_argument("--items-dir", type=Path, default=Path("acl/items"))
    ap.add_argument("--config", type=Path, default=Path("acl/configs/items_v0.json"))
    ap.add_argument("--pilot", default="milestone/archive/run_192/pilot_turns.jsonl")
    ap.add_argument("--screen", default="milestone/archive/bigmath/bigmath_screen.jsonl")
    ap.add_argument("--responses", type=Path)
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args()
    {"candidates": cmd_candidates, "ingest": cmd_ingest, "build": cmd_build}[a.stage](a)


if __name__ == "__main__":
    main()
