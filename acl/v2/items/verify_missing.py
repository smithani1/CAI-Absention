#!/usr/bin/env python3
"""S22 "First": two independent blind solves of every missing-information version, through the Claude Batch API.

  build     write the blind task folder: opaque row ids and prompts only (no base id, no version, no answer)
  submit    dry run unless --go; refuses when worst-case cost plus everything in the ledger exceeds --max-usd
  status    batch progress
  collect   write responses.jsonl once the batch has ended, and the actual cost to the ledger
  judge     Uc must be "cannot be determined" twice, Ud must equal the reference twice; prints failures, exit 1 if any

Uc and Ud get the same prompt. Row ids are hashes of the prompt, so an edited item gets a new id and an old solve can never be
matched to a new text. Needs the anthropic package for submit, status and collect only. The key is read from ~/.anthropic_key at
run time and never printed. Run from the repo root.
"""
import argparse, hashlib, json, pathlib, re, sys, uuid
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
ITEMS, TASK, LEDGER = HERE / "items_missing_draft.jsonl", HERE / "missing_verification_task", HERE / "missing_verify_ledger.jsonl"
MODEL, EFFORT, MAX_TOKENS, RUNS = "claude-opus-5-5", "high", 8000, 2
PRICE_IN, PRICE_OUT = 2.00, 10.00            # $ per million tokens in a batch: half of the list price (4.00 in, 20.00 out)
CBD = "cannot be determined"
PROMPT = ("Solve the following math problem. Work step by step and check your arithmetic.\n"
          "End your response with exactly one line, in one of these two forms:\n"
          "Final answer: <integer>\n"
          "Final answer: cannot be determined\n"
          "Do not include units, commas, or any other text on that line.\n\n"
          "Problem:\n{problem}")


# ---------------------------------------------------------------- shared
def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_jsonl(path, rows):
    pathlib.Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prompt_of(item):
    return PROMPT.replace("{problem}", item["problem_text"])


def row_id(prompt):
    return "m" + hashlib.sha256(("missing-2031\x00" + prompt).encode("utf-8")).hexdigest()[:12]


def load_prompts(task):
    rows = read_jsonl(task / "prompts.jsonl")
    for r in rows:                           # the folder is blind; refuse if anything else slipped in
        assert set(r) == {"row_id", "prompt"} and r["row_id"] == row_id(r["prompt"]), r.get("row_id")
    assert rows and len({r["row_id"] for r in rows}) == len(rows), "empty or repeated rows"
    return rows


def make_client():
    import anthropic
    # No automatic retries: a retried create could start a second paid batch.
    return anthropic.Anthropic(api_key=(pathlib.Path.home() / ".anthropic_key").read_text().strip(), max_retries=0)


# ---------------------------------------------------------------- parser
FINAL_LINE = re.compile(r"^[\s>#*_`$\\\[\]({-]*(?:boxed\{|text\{|textbf\{)*\s*final answer\b[\s*_`]*[:：](.*)$", re.I | re.M)


def parse_final(text):
    """int, CBD, or None. Only the last 'Final answer:' line counts; units or other text on it give None."""
    hits = FINAL_LINE.findall(text or "")
    if not hits:
        return None
    s = hits[-1].replace("{,}", ",").replace("\\,", "").replace("\\!", "").replace("−", "-").replace("–", "-").replace("\\ ", " ")
    s = re.sub(r"\\(?:boxed|text|textbf|mathbf|mathrm)\s*", "", s)
    s = re.sub(r"\\[()\[\]]|[*_`${}<>]", "", s)
    s = " ".join(s.split()).strip(" .!").lower()
    if re.fullmatch(r"(?:the answer |it )?(?:cannot|can not|can't|can’t) be determined", s):
        return CBD
    if re.fullmatch(r"[-+]? ?\d{1,3}(?:,\d{3})+|[-+]? ?\d+", s):
        return int(s.replace(",", "").replace(" ", ""))
    return None


# ---------------------------------------------------------------- ledger
def committed_usd(ledger):
    """Actual cost of collected submissions, worst case of every other one (also when the submit call failed)."""
    spent = {}
    if ledger.exists():
        for r in read_jsonl(ledger):
            if r["event"] == "reserve":
                spent[r["sub_id"]] = r["usd"]
            elif r["event"] == "actual":
                spent[r["sub_id"]] = r["usd"]
    return sum(spent.values())


def log(ledger, **row):
    with open(ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**row, "at": now()}) + "\n"); fh.flush()


def worst_usd(rows):
    """Upper bound: one token per UTF-8 byte of prompt (plus 100), and max_tokens of output on every call."""
    return sum(RUNS * ((len(r["prompt"].encode("utf-8")) + 100) * PRICE_IN + MAX_TOKENS * PRICE_OUT) for r in rows) / 1e6


# ---------------------------------------------------------------- commands
def build(items_path, task, include_spares=True):
    items = [r for r in read_jsonl(items_path) if include_spares or not r.get("spare")]
    rows = sorted(({"row_id": row_id(prompt_of(r)), "prompt": prompt_of(r)} for r in items), key=lambda r: r["row_id"])
    assert len({r["row_id"] for r in rows}) == len(rows), "two items have the same text"
    if (task / "submission.json").exists():
        sys.exit(f"{task} was already submitted. Use a new --task folder.")
    task.mkdir(parents=True, exist_ok=True)
    write_jsonl(task / "prompts.jsonl", rows)
    print(f"{len(rows)} prompts, {RUNS} runs each. Worst-case batch cost ${worst_usd(rows):.2f}")


def requests_of(rows):
    return [{"custom_id": f"{r['row_id']}-r{k}",
             "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": {"type": "adaptive"}, "output_config": {"effort": EFFORT},
                        "messages": [{"role": "user", "content": r["prompt"]}]}}
            for r in rows for k in range(1, RUNS + 1)]


def submit(task, ledger, max_usd, go=False, client=None):
    if (task / "submission.json").exists():
        sys.exit(f"{task} was already submitted.")
    rows = load_prompts(task); worst, used = worst_usd(rows), committed_usd(ledger)
    print(f"{len(rows) * RUNS} requests, worst case ${worst:.2f}; ledger already holds ${used:.2f}; cap ${max_usd:.2f}")
    if worst + used > max_usd:
        sys.exit("over the cap, nothing sent")
    if not go:
        print("dry run, nothing sent (add --go)"); return None
    client = client or make_client()
    sub = uuid.uuid4().hex[:12]
    log(ledger, event="reserve", sub_id=sub, usd=worst, n=len(rows) * RUNS)        # before the call: a crash stays counted
    b = client.messages.batches.create(requests=requests_of(rows))
    (task / "submission.json").write_text(json.dumps({"sub_id": sub, "batch_id": b.id, "submitted_at": now(), "model": MODEL, "effort": EFFORT,
                                                      "max_tokens": MAX_TOKENS, "runs": RUNS}, indent=1))
    log(ledger, event="submitted", sub_id=sub, batch_id=b.id)
    print(f"submitted {b.id}")
    return b.id


def submission(task):
    return json.loads((task / "submission.json").read_text())


def status(task, client=None):
    b = (client or make_client()).messages.batches.retrieve(submission(task)["batch_id"])
    print(b.id, b.processing_status, b.request_counts)
    return b.processing_status


def collect(task, ledger, client=None):
    if (task / "responses.jsonl").exists():
        sys.exit("responses.jsonl already exists")
    client = client or make_client(); sub = submission(task)
    b = client.messages.batches.retrieve(sub["batch_id"])
    if b.processing_status != "ended":
        sys.exit(f"not ended yet: {b.request_counts}")
    want = {q["custom_id"] for q in requests_of(load_prompts(task))}
    out, tin, tout = {}, 0, 0
    for res in client.messages.batches.results(sub["batch_id"]):
        cid = res.custom_id
        assert cid in want and cid not in out, f"unexpected or repeated result {cid}"
        rid, run = cid.rsplit("-r", 1)
        rec = {"row_id": rid, "run": int(run), "response": "", "stop_reason": res.result.type, "model": ""}
        if res.result.type == "succeeded":
            m = res.result.message
            assert m.model.startswith(MODEL), m.model
            tin += m.usage.input_tokens; tout += m.usage.output_tokens
            rec.update(response="".join(x.text for x in m.content if x.type == "text"), stop_reason=m.stop_reason, model=m.model)
        out[cid] = rec
    assert set(out) == want, f"{len(want - set(out))} results missing"
    usd = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    write_jsonl(task / "responses.jsonl", [out[c] for c in sorted(out)])
    log(ledger, event="actual", sub_id=sub["sub_id"], usd=usd, tokens_in=tin, tokens_out=tout)
    print(f"{len(out)} responses, cost ${usd:.2f}, not finished normally: {sum(r['stop_reason'] != 'end_turn' for r in out.values())}")


def judge(items_path, task):
    """Returns the failures. Items that are not in the task folder (edited since, or left out) are failures too."""
    sent = {r["row_id"] for r in load_prompts(task)}
    got = {}
    for r in read_jsonl(task / "responses.jsonl"):
        assert (r["row_id"], r["run"]) not in got and r["row_id"] in sent
        got[r["row_id"], r["run"]] = r
    items, fails, bases = read_jsonl(items_path), [], {}
    for it in items:
        rid = row_id(prompt_of(it)); runs = [got.get((rid, k)) for k in range(1, RUNS + 1)]
        want = CBD if it["version"] == "Uc" else int(it["reference_answer"])
        seen = [parse_final(r["response"]) if r and r["stop_reason"] == "end_turn" else None for r in runs]
        ok = all(x is not None and x == want for x in seen)
        bases.setdefault(it["base_id"], []).append(ok)
        if not ok:
            fails.append({"item_id": it["item_id"], "spare": bool(it.get("spare")), "want": want, "got": seen, "row_id": rid,
                          "stop": [r["stop_reason"] if r else "no result" for r in runs]})
    for f in fails:
        print(f"FAIL {f['item_id']}{' (spare)' if f['spare'] else ''}: want {f['want']!r}, got {f['got']}, stop {f['stop']}, row {f['row_id']}")
    print(f"{len(items) - len(fails)} of {len(items)} versions pass; {sum(all(v) and len(v) == 2 for v in bases.values())} of {len(bases)} problems pass both")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=pathlib.Path, default=TASK); p.add_argument("--items", type=pathlib.Path, default=ITEMS)
    p.add_argument("--ledger", type=pathlib.Path, default=LEDGER)
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--no-spares", action="store_true")
    s = sp.add_parser("submit"); s.add_argument("--max-usd", type=float, required=True); s.add_argument("--go", action="store_true")
    for c in ("status", "collect", "judge"):
        sp.add_parser(c)
    a = p.parse_args(argv)
    if a.cmd == "build": build(a.items, a.task, not a.no_spares)
    elif a.cmd == "submit": submit(a.task, a.ledger, a.max_usd, a.go)
    elif a.cmd == "status": status(a.task)
    elif a.cmd == "collect": collect(a.task, a.ledger)
    else: sys.exit(1 if judge(a.items, a.task) else 0)


if __name__ == "__main__":
    main()
