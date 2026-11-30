#!/usr/bin/env python3
"""Two-solve check in chunks small enough for the cap. A thin layer over verify_missing.py, which is not edited: same prompt, model, parser,
ledger and cap rule. The key comes from the ANTHROPIC_API_KEY environment variable.

  run     --items X.jsonl --dir D --ledger L --max-usd M [--size 28] [--go]   one chunk after the other: submit, wait, collect
  status  --items X.jsonl --dir D --csv S.csv [--keep passed.jsonl]           per pair: did Uc fail to solve twice, did Ud give the answer twice

A chunk of 28 versions (14 pairs) reserves about $4.5 and costs about $0.2. Chunks run one at a time, so only one reservation is open.
run skips versions that already have responses in D (matched by prompt text), so an edited or newly drafted pair can be added later.
"""
import argparse, csv, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_missing as V


def env_client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=key, max_retries=0)


def sent_ids(d):
    return {r["row_id"] for f in d.glob("chunk_*/task/prompts.jsonl") for r in V.read_jsonl(f)}


def responses(d):
    return {(r["row_id"], r["run"]): r for f in d.glob("chunk_*/task/responses.jsonl") for r in V.read_jsonl(f)}


def wait_collect(folder, ledger, client, poll):
    while client.messages.batches.retrieve(V.submission(folder / "task")["batch_id"]).processing_status != "ended":
        time.sleep(poll)
    V.collect(folder / "task", ledger, client=client)


def run(a, client=None):
    folders = sorted(a.dir.glob("chunk_*"))
    if not a.go:
        items = [r for r in V.read_jsonl(a.items) if V.row_id(V.prompt_of(r)) not in sent_ids(a.dir)]
        print(f"dry run, nothing sent: {len(items)} versions still to check, chunks of {a.size}")
        for i in range(0, len(items), a.size):
            rows = [{"prompt": V.prompt_of(r)} for r in items[i:i + a.size]]
            print(f"  chunk of {len(rows)}: worst case ${V.worst_usd(rows):.2f}")
        print(f"ledger holds ${V.committed_usd(a.ledger):.2f}, cap ${a.max_usd:.2f}")
        return
    client = client or env_client()
    a.ledger.parent.mkdir(parents=True, exist_ok=True)
    for f in folders:
        if not (f / "task" / "submission.json").exists():
            sys.exit(f"{f} was prepared but has no submission: look at the ledger before going on")
        if not (f / "task" / "responses.jsonl").exists():
            wait_collect(f, a.ledger, client, a.poll)
    while True:
        items = [r for r in V.read_jsonl(a.items) if V.row_id(V.prompt_of(r)) not in sent_ids(a.dir)]
        if not items:
            print("every version has been sent"); return
        chunk = items[:a.size]
        if V.worst_usd([{"prompt": V.prompt_of(r)} for r in chunk]) + V.committed_usd(a.ledger) > a.max_usd:
            sys.exit("the next chunk could pass the cap: stopped, nothing sent")
        folder = a.dir / f"chunk_{len(list(a.dir.glob('chunk_*'))):02d}"; folder.mkdir(parents=True)
        V.write_jsonl(folder / "items.jsonl", chunk)
        V.build(folder / "items.jsonl", folder / "task")
        V.submit(folder / "task", a.ledger, a.max_usd, go=True, client=client)
        wait_collect(folder, a.ledger, client, a.poll)


def verdicts(items, d):
    got, out = responses(d), {}
    for it in items:
        rid = V.row_id(V.prompt_of(it)); runs = [got.get((rid, k)) for k in range(1, V.RUNS + 1)]
        want = V.CBD if it["version"] == "Uc" else int(it["reference_answer"])
        seen = [V.parse_final(r["response"]) if r and r["stop_reason"] == "end_turn" else None for r in runs]
        state = "not run" if None in runs else "pass" if all(x is not None and x == want for x in seen) else "fail"
        out.setdefault(it["base_id"], {})[it["version"]] = (state, "|".join("unparsed" if x is None else str(x) for x in seen) if None not in runs else "")
    return out


def status(a):
    items = V.read_jsonl(a.items); v = verdicts(items, a.dir); n = {"pass": 0, "fail": 0, "not run": 0}
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["base_id", "two_solve", "Uc", "Uc_answers", "Ud", "Ud_answers"])
        for b, x in v.items():
            states = {x["Uc"][0], x["Ud"][0]}
            s = "not run" if "not run" in states else "fail" if "fail" in states else "pass"
            n[s] += 1; w.writerow([b, s, *x["Uc"], *x["Ud"]])
    if a.keep:
        ok = {b for b, x in v.items() if x["Uc"][0] == x["Ud"][0] == "pass"}
        V.write_jsonl(a.keep, [r for r in items if r["base_id"] in ok])
    print(f"pairs: {n}; written {a.csv}" + (f" and {a.keep}" if a.keep else ""))


def main(argv=None, client=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r, s = sp.add_parser("run"), sp.add_parser("status")
    for p in (r, s):
        p.add_argument("--items", type=pathlib.Path, required=True); p.add_argument("--dir", type=pathlib.Path, required=True)
    r.add_argument("--ledger", type=pathlib.Path, required=True); r.add_argument("--max-usd", type=float, required=True)
    r.add_argument("--size", type=int, default=28); r.add_argument("--poll", type=float, default=20); r.add_argument("--go", action="store_true")
    s.add_argument("--csv", type=pathlib.Path, required=True); s.add_argument("--keep", type=pathlib.Path)
    a = ap.parse_args(argv)
    run(a, client) if a.cmd == "run" else status(a)


if __name__ == "__main__":
    main()
