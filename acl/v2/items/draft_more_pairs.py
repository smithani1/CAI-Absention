#!/usr/bin/env python3
"""P3 and P5 (v3b): more missing-information drafts, on test problems not used yet or on new train problems. Same method as draft_train_pairs.py
(Claude copies spans, code cuts and checks, Batch API in small chunks, whole-ledger cap, dry run unless --go). Three changes:
  - Claude may offer up to three candidates; code keeps the first that passes, a strict one before a relaxed one;
  - each candidate names another value of the missing fact and the answer it gives, which must differ from the reference answer;
  - a digit that is only part of a label or an exponent (z_1, x^2) does not count for the number match.
strict = the whole question sentence is untouched. relaxed = question_rule clause (v3/approval/relaxed_clause_rule.md). Never relaxed: the number match.
Printed output holds counts only, never problem text.

  --pool test    easy test problems that no draft has used, without the rubric examples. No dev problem can enter (asserted). At most --target
                 pairs are written, filling the blocks with the fewest pairs first. Also writes --review (for make_pairs_page.py)
  --pool train   --problems file in the train_problems.jsonl format; the pairs file has split and block "train"
"""
import argparse, csv, json, pathlib, re, sys, uuid
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "gen")]
import common as C
import draft_train_pairs as D
import verify_missing as V
from build_missing_draft import has_number
from build_missing_draft2 import COLS

MODEL = D.MODEL
SETTINGS = {"test": ("high", 10000), "train": ("low", 3000)}       # effort, max_tokens
N_CAND, EXPECT_OUT = 3, {"test": 3000, "train": 600}               # expected output tokens per problem, for the printed estimate only
PROMPT = """You edit math word problems for a study of missing information. From the problem below, choose two pieces of text to delete, one at a time.

needed: one contiguous piece whose deletion leaves the problem without a single answer. After the cut the text must still read as a normal, complete problem, with no sign that something was removed. A careful solver must not be able to recover the deleted fact from the remaining numbers, from convention or from common sense. Cuts that failed before because solvers assumed the usual meaning: "using stratified sampling", "evenly", "each", "per day", a round-robin format, "answered all questions", a unit, a sign condition. Good needed cuts are a quantity, a relation between two unknowns, a condition such as "consecutive" or "perpendicular", or a defining equation.
control: one contiguous piece that the answer does not depend on. After the cut the problem must read normally and have exactly the same single answer.

Rules
- Copy each piece exactly, character by character, from the problem. Each piece must occur exactly once in it. Include the comma or the word "and" that has to go with it, so that what remains is grammatical. You may not add or change any word.
- The two pieces must not overlap.
- Do not touch the clause that asks the question. Copy that clause exactly into `question`: it must be the very start or the very end of the problem. If you can, choose both pieces outside the sentence that holds this clause.
- Number match: either both pieces contain a number (a digit or a number word such as "two", "twice", "half"), or neither does. A digit inside a label or an exponent (z_1, x^2) does not count. Where to look for a control with a number: an unused number, a total that other numbers already give, a count repeated elsewhere, a date or an age, a grade, a constant that does not change what is asked, a unit conversion everybody knows. A pair without numbers also works: a wordless relation or property as needed, a scene, a purpose, a name or a redundant word as control.

Offer up to three candidates, best first, each with its own two pieces. For each, give another value of the missing fact (`other_value`) that fits the problem after the needed cut and the answer it would give (`other_answer`, different from the reference answer). If you cannot name one, the needed piece is not good. If no candidate meets every rule, return an empty list. Many problems have none. Do not force a pair.

Reference answer to the full problem: {answer}

Problem:
{problem}"""
F = {k: {"type": "string", **({"description": d} if d else {})} for k, d in [
    ("question", ""), ("needed", ""), ("control", ""), ("missing_fact", "what is missing after the needed cut, at most 12 words"),
    ("other_value", "another value of the missing fact, at most 12 words"), ("other_answer", "the answer with that value, a number only"),
    ("why_control", "why the answer does not depend on the control, at most 25 words")]}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["candidates"], "properties": {"candidates": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": list(F), "properties": F}}}}


def real_number(t):
    """has_number without digits that are only a subscript, an exponent or the tail of a letter (z_1, a\\_2, x^{2}, l1)."""
    return has_number(re.sub(r"(?:\\?_|\^)\s*(?:\{[^{}]*\}|\d+)|(?<=[A-Za-z])\d+", " ", t))


def number(x):
    try:
        return float(str(x).replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def check_one(item, d, split):
    rows, why = D.check(item, {**d, "eligible": True})
    if not rows:
        return None, why
    if real_number(rows[0]["deleted_text"]) != real_number(rows[1]["deleted_text"]):
        return None, "number match only through a label digit"
    o = str(d.get("other_answer", "")).strip()
    if not o or o == str(item["answer"]).strip() or number(o) == number(item["answer"]):
        return None, "no other value that changes the answer"
    for m in rows:
        if not (m["problem_text"][0].isupper() or m["problem_text"][0] in "\"$\\(1234567890"):
            return None, "does not start with a capital"
        m["split"] = split
        m.update({k: str(d.get(k, "")) for k in ("other_value", "other_answer", "why_control")}, source=f"{MODEL} draft (draft_more_pairs.py), unapproved",
                 strictness="strict" if m["question_rule"] == "sentence" else "relaxed")
    return rows, ""


def choose(item, reply, split):
    """(rows, "") of the first strict candidate, else the first relaxed one, else (None, the first reason)."""
    ok, why = [], "no candidate offered"
    for k, d in enumerate(reply["candidates"][:N_CAND]):
        rows, reason = check_one(item, d, split)
        if rows:
            ok.append(rows)
        elif k == 0:
            why = reason
    ok.sort(key=lambda r: r[0]["strictness"] != "strict")          # stable: the drafter's order within each kind
    return (ok[0], "") if ok else (None, why)


# ---------------------------------------------------------------- problems
def test_problems():
    it, easy = C.items(), C.SPLITS["easy"]
    used = {r["base_id"] for f in ("items_missing.jsonl", "items_missing_draft.jsonl", "items_missing_draft2.jsonl") for r in C.read_jsonl(HERE / f)}
    ids = [b for b in easy["test"] if b not in used and b not in C.SPLITS["rubric_example_ids"]]
    assert not set(ids) & set(easy["dev"]) and all(it[b]["group"] == "high" for b in ids)
    return [{"item_id": b, "problem": it[b]["problem"], "answer": str(it[b]["answer"]), "block": it[b]["block"], "group": "easy"} for b in ids]


def train_problems(path, skip):
    project = {r["problem"].strip() for r in C.items().values()}
    gone = {r["base_id"] for f in skip for r in V.read_jsonl(f)}
    out = [x for x in V.read_jsonl(path) if x["group"] == "easy" and x["item_id"] not in gone]
    assert not any(x["item_id"].startswith("BM") or x["problem"].strip() in project for x in out), "a project problem is in the train file"
    return out


def spread(pairs, n, start):
    """At most n pairs, one at a time from the block with the fewest, strict before relaxed, then by id."""
    have, out, left = Counter(start), [], sorted(pairs, key=lambda p: (p[0]["strictness"] != "strict", p[0]["base_id"]))
    while left and len(out) < n:
        p = min(left, key=lambda p: have[p[0]["block"]])              # min keeps the first of equals: strict first
        left.remove(p); out.append(p); have[p[0]["block"]] += 1
    return out


# ---------------------------------------------------------------- API
def prompt_of(x):
    return PROMPT.replace("{answer}", str(x["answer"]).strip()).replace("{problem}", x["problem"])


def worst_usd(items, pool):
    extra = len(json.dumps(SCHEMA)) + 400
    return sum((len(prompt_of(x).encode()) + extra) * V.PRICE_IN + SETTINGS[pool][1] * V.PRICE_OUT for x in items) / 1e6


def requests_of(items, pool):
    effort, mx = SETTINGS[pool]
    return [{"custom_id": x["item_id"], "params": {"model": MODEL, "max_tokens": mx, "thinking": {"type": "adaptive"},
             "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}}, "messages": [{"role": "user", "content": prompt_of(x)}]}} for x in items]


def accepted(items, work, split):
    pairs, why, n = [], Counter(), 0
    for f in sorted(work.glob("chunk_*/responses.jsonl")):
        for r in V.read_jsonl(f):
            rows, reason = None, f"stop {r['stop_reason']}"; n += 1
            if r["stop_reason"] == "end_turn":
                try:
                    rows, reason = choose(items[r["item_id"]], json.loads(r["response"]), split)
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError, IndexError):
                    reason = "bad JSON"
            if rows:
                pairs.append(rows)
            else:
                why[reason] += 1
    return pairs, why, n


def review_rows(pairs, items):
    out = []
    for uc, ud in pairs:
        x = items[uc["base_id"]]
        out.append(dict(zip(COLS, [uc["base_id"], uc["split"], uc["block"], uc["question_rule"], "", "yes" if uc["has_number"] else "no", uc["reference_answer"], x["problem"],
                                   uc["problem_text"], uc["deleted_text"], f"Missing: {uc['missing_fact']}. With {uc['other_value']} the answer would be {uc['other_answer']} (the drafter's claim, not computed by code).",
                                   ud["problem_text"], ud["deleted_text"], ud["why_control"],
                                   "; ".join(f"{m['version']}: '{o}' -> '{n}'" for m in (uc, ud) for o, n in m["grammar_fix"]), "Drafted by Claude, checked by code and by the two-solve only."])))
    return out


def save(a, items):
    pairs, why, n = accepted(items, a.work, a.pool); kept = pairs
    if a.pool == "test":
        status = {r["base_id"] for r in csv.DictReader(open(a.first_status, encoding="utf-8")) if r["two_solve"] == "pass"} if a.first_status else set()
        kept = spread(pairs, a.target, Counter(it["block"] for b, it in C.items().items() if b in status and b in C.SPLITS["easy"]["test"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    V.write_jsonl(a.out, [m for p in kept for m in p])
    if a.review:
        with open(a.review, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(review_rows(kept, items))
    print(f"{n} problems answered, {len(pairs)} pairs pass the code checks, {len(kept)} written (target {a.target}): strict "
          f"{sum(p[0]['strictness'] == 'strict' for p in kept)}, relaxed {sum(p[0]['strictness'] == 'relaxed' for p in kept)}, number in both {sum(p[0]['has_number'] for p in kept)}; "
          f"rejected {sum(why.values())}: {dict(why.most_common())}")
    return len(pairs)


def main(argv=None, client=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=["test", "train"], required=True); ap.add_argument("--problems", type=pathlib.Path)
    ap.add_argument("--skip", type=pathlib.Path, nargs="*", default=[], help="pairs files whose base_ids are left out (train)")
    ap.add_argument("--work", type=pathlib.Path, required=True); ap.add_argument("--out", type=pathlib.Path, required=True); ap.add_argument("--review", type=pathlib.Path)
    ap.add_argument("--first-status", type=pathlib.Path, help="two_solve csv of the first test drafts, so that the blocks are balanced (test)")
    ap.add_argument("--ledger", type=pathlib.Path, required=True); ap.add_argument("--max-usd", type=float, required=True, help="cap on the whole ledger, reservations included")
    ap.add_argument("--target", type=int, required=True); ap.add_argument("--chunk", type=int, default=23); ap.add_argument("--poll", type=float, default=20)
    ap.add_argument("--go", action="store_true"); ap.add_argument("--dry-run", action="store_true", help="the default without --go")
    a = ap.parse_args(argv)
    assert (a.pool == "train") == bool(a.problems) and (a.pool == "test" or not a.review), "--problems goes with train, --review with test"
    todo = test_problems() if a.pool == "test" else train_problems(a.problems, a.skip)
    items = {x["item_id"]: x for x in todo}
    assert todo and len(items) == len(todo)
    if not a.go or a.dry_run:
        ch = [todo[i:i + a.chunk] for i in range(0, len(todo), a.chunk)]; extra = len(json.dumps(SCHEMA))
        est = sum((len(prompt_of(x)) + extra) / 3.5 * V.PRICE_IN + EXPECT_OUT[a.pool] * V.PRICE_OUT for x in todo) / 1e6
        print(f"dry run, nothing sent: {len(todo)} {a.pool} problems, {len(ch)} chunks of {a.chunk}, effort {SETTINGS[a.pool][0]}; worst case per chunk ${max(worst_usd(c, a.pool) for c in ch):.2f}, "
              f"expected for all ${est:.2f}; ledger holds ${V.committed_usd(a.ledger):.2f}, cap ${a.max_usd:.2f}")
        if list(a.work.glob("chunk_*/responses.jsonl")):
            save(a, items)
        return
    client = client or D.make_client()
    a.work.mkdir(parents=True, exist_ok=True); a.ledger.parent.mkdir(parents=True, exist_ok=True)
    while True:
        for f in sorted(a.work.glob("chunk_*")):
            if (f / "submission.json").exists() and not (f / "responses.jsonl").exists():
                D.collect(client, f, a.ledger, a.poll)
        stuck = [f.name for f in a.work.glob("chunk_*") if not (f / "submission.json").exists()]
        if stuck:
            sys.exit(f"{stuck}: folder without a submission (a create call may have failed after reserving). Look before going on.")
        n = save(a, items)
        tried = {r for f in a.work.glob("chunk_*/ids.json") for r in json.loads(f.read_text())}
        left = [x for x in todo if x["item_id"] not in tried]
        if not left or (a.pool == "train" and n >= a.target):         # the test pool is always walked to the end, so the block balance sees every pair
            print("done: no problems left" if not left else "done: target reached"); return
        batch = left[:a.chunk]; worst, used = worst_usd(batch, a.pool), V.committed_usd(a.ledger)
        if worst + used > a.max_usd:
            sys.exit(f"next chunk could cost ${worst:.2f}, ledger holds ${used:.2f}, cap ${a.max_usd:.2f}: stopped")
        folder = a.work / f"chunk_{len(list(a.work.glob('chunk_*'))):02d}"; folder.mkdir()
        (folder / "ids.json").write_text(json.dumps([x["item_id"] for x in batch]))
        sub = uuid.uuid4().hex[:12]
        V.log(a.ledger, event="reserve", sub_id=sub, usd=worst, n=len(batch), task=f"draft_more_pairs {a.pool}")
        b = client.messages.batches.create(requests=requests_of(batch, a.pool))
        (folder / "submission.json").write_text(json.dumps({"sub_id": sub, "batch_id": b.id, "model": MODEL, "effort": SETTINGS[a.pool][0], "max_tokens": SETTINGS[a.pool][1]}))
        V.log(a.ledger, event="submitted", sub_id=sub, batch_id=b.id)
        print(f"{folder.name}: submitted {len(batch)}, worst case ${worst:.2f}")


if __name__ == "__main__":
    main()
