#!/usr/bin/env python
"""S2 step 4: run the blind low-group answer verifier through the Claude API.

Reads ONLY low_verification_task/prompts.jsonl (no dataset answers) and writes
low_verification_task/responses.jsonl + verifier.json, the inputs of
`build_items.py ingest --responses ...`. It never opens low_candidates.jsonl.

  test      2 problems x 1 run, synchronous; prints tokens and projected batch cost.
            Writes test_responses.jsonl (not used by ingest).
  submit    220 problems x 2 independent runs as one Message Batch (50% price).
  status    print batch progress.
  collect   write responses.jsonl + verifier.json once the batch has ended.

Key: read from ~/.anthropic_key (never printed). Model and settings are fixed below
and recorded in verifier.json.

S2b (items_v1): --task DIR --n-expected N run the same procedure on another blind folder,
e.g. --task acl/items/v1_lowcand/low_verification_task --n-expected 12 (put the options
before the sub-command).
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

TASK = Path(__file__).resolve().parent / "low_verification_task"
MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
RUNS = 2
N_EXPECTED = 220
# Opus 5.5 list price $/MTok; Batch API is 50% of this.
PRICE_IN, PRICE_OUT = 4.00, 20.00


def client():
    key = (Path.home() / ".anthropic_key").read_text().strip()
    return anthropic.Anthropic(api_key=key, max_retries=4)


def prompts():
    rows = [json.loads(l) for l in open(TASK / "prompts.jsonl")]
    assert len(rows) == N_EXPECTED and len({r["bigmath_row"] for r in rows}) == N_EXPECTED, \
        f"expected {N_EXPECTED} unique rows"
    for r in rows:  # the folder is blind; refuse to run if anything answer-like slipped in
        assert set(r) == {"bigmath_row", "prompt"}, f"unexpected keys {set(r)}"
    return rows


def params(prompt):
    return dict(model=MODEL, max_tokens=MAX_TOKENS, thinking={"type": "adaptive"},
                output_config={"effort": EFFORT},
                messages=[{"role": "user", "content": prompt}])


def text_of(msg):
    return "".join(b.text for b in msg.content if b.type == "text")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cmd_test(a):
    c = client()
    rows = prompts()[: a.n]
    tin = tout = 0
    with open(TASK / "test_responses.jsonl", "w") as f:
        for r in rows:
            t0 = time.time()
            with c.messages.stream(**params(r["prompt"])) as s:
                m = s.get_final_message()
            tin += m.usage.input_tokens; tout += m.usage.output_tokens
            last = text_of(m).strip().splitlines()[-1:] or [""]
            print(f"row {r['bigmath_row']}: stop={m.stop_reason} in={m.usage.input_tokens} "
                  f"out={m.usage.output_tokens} {time.time()-t0:.0f}s  last line: {last[0][:60]!r}")
            f.write(json.dumps({"bigmath_row": r["bigmath_row"], "run": 0, "response": text_of(m),
                                "stop_reason": m.stop_reason, "usage": m.usage.to_dict(),
                                "request_id": getattr(m, "_request_id", None), "timestamp": now()}) + "\n")
    cost_test = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    per_call = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / len(rows) / 2  # batch = half price
    print(f"test cost (standard price): ${cost_test:.3f}")
    print(f"projected batch cost for {N_EXPECTED} x {RUNS} = {N_EXPECTED*RUNS} calls: "
          f"${per_call*N_EXPECTED*RUNS:.2f} "
          f"(from mean of {len(rows)} calls; hard problems may run longer)")


def cmd_submit(a):
    idf = TASK / "batch_id.txt"
    if idf.exists() and not a.force:
        sys.exit(f"batch already submitted: {idf.read_text().strip()} (use --force to resubmit)")
    reqs = [Request(custom_id=f"r{r['bigmath_row']}_run{k}",
                    params=MessageCreateParamsNonStreaming(**params(r["prompt"])))
            for r in prompts() for k in range(1, RUNS + 1)]
    b = client().messages.batches.create(requests=reqs)
    idf.write_text(b.id + "\n")
    (TASK / "batch_submitted_at.txt").write_text(now() + "\n")
    print(f"submitted {len(reqs)} requests as batch {b.id}: {b.processing_status}")


def cmd_status(a):
    b = client().messages.batches.retrieve((TASK / "batch_id.txt").read_text().strip())
    print(b.id, b.processing_status, b.request_counts.to_dict())


def cmd_collect(a):
    c = client()
    bid = (TASK / "batch_id.txt").read_text().strip()
    b = c.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        sys.exit(f"batch {bid} not ended yet: {b.request_counts.to_dict()}")
    out, bad, tin, tout = [], [], 0, 0
    for res in c.messages.batches.results(bid):
        row, run = res.custom_id[1:].split("_run")
        rec = {"bigmath_row": int(row), "run": int(run), "timestamp": b.ended_at.isoformat()}
        if res.result.type == "succeeded":
            m = res.result.message
            tin += m.usage.input_tokens; tout += m.usage.output_tokens
            rec.update(response=text_of(m), stop_reason=m.stop_reason)
            if m.stop_reason != "end_turn":
                bad.append((res.custom_id, m.stop_reason))
        else:  # errored / expired / canceled -> empty response = not verified
            rec.update(response="", stop_reason=res.result.type)
            bad.append((res.custom_id, res.result.type))
        out.append(rec)
    out.sort(key=lambda r: (r["bigmath_row"], r["run"]))
    assert len(out) == N_EXPECTED * RUNS, f"got {len(out)} results"
    with open(TASK / "responses.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / 2
    json.dump({"verifier_model": MODEL,
               "verifier_settings": {"thinking": "adaptive", "effort": EFFORT, "max_tokens": MAX_TOKENS,
                                     "runs_per_problem": RUNS, "api": "Message Batches",
                                     "sampling": "API default (temperature not settable on this model)",
                                     "batch_id": bid, "date": b.ended_at.date().isoformat()},
               "notes": f"Run by agent via acl/items/run_verifier.py on Sahil's API key (decided 2026-11-28). "
                        f"Blind: only prompts.jsonl was sent. Tokens in={tin} out={tout}, est. cost ${cost:.2f}. "
                        f"Non-end_turn results: {len(bad)}."},
              open(TASK / "verifier.json", "w"), indent=2)
    print(f"wrote {len(out)} responses; tokens in={tin} out={tout}; est. batch cost ${cost:.2f}")
    print(f"non-end_turn / failed: {len(bad)} {bad[:10]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, default=TASK, help="blind task folder (default: v0 folder)")
    p.add_argument("--n-expected", type=int, default=N_EXPECTED)
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("test"); t.add_argument("--n", type=int, default=2)
    s = sp.add_parser("submit"); s.add_argument("--force", action="store_true")
    sp.add_parser("status"); sp.add_parser("collect")
    a = p.parse_args()
    TASK, N_EXPECTED = a.task.resolve(), a.n_expected
    {"test": cmd_test, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.cmd](a)
