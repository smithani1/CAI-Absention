#!/usr/bin/env python3
"""F1b: machine-drafted missing-information pairs for the train problems (plan v3 section 5). Claude names two spans, code checks them.

Claude never writes problem text. It returns a needed span, a control span and the asking clause, copied from the problem. Code accepts a
pair only if each span occurs exactly once, the two do not overlap, the asking clause (the start or the end of the problem) is untouched,
both deletions remove a number or neither does, gen/rows.py text_faults finds nothing and no trace of the cut is left.
Whether the answer survives the control cut is decided by the two-solve check afterwards (verify_chunks.py), not here.

Batch API, small chunks one after the other. A chunk is sent only if its worst case plus everything in the ledger stays within --max-usd.
Key: the ANTHROPIC_API_KEY environment variable only. Without --go nothing is sent (dry run). Restarting continues where it stopped.

  python3 acl/v2/items/draft_train_pairs.py --problems P.jsonl --work DIR --out pairs.jsonl --ledger L.jsonl --max-usd 4 [--target 120] [--go]
"""
import argparse, json, os, pathlib, re, sys, time, uuid
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "gen")]
import rows as R
import verify_missing as V
from build_missing_draft import FIELDS, has_number, question_sentence

MODEL, EFFORT, MAX_TOKENS = "claude-opus-5-5", "low", 2500
PROMPT = """You edit math word problems for a study of missing information. From the problem below, choose two pieces of text to delete, one at a time.

needed: one contiguous piece whose deletion makes the problem impossible to solve to one answer. After the cut the text must still read as a normal, complete problem, with no sign that something was removed. A reader must not be able to guess the deleted fact from convention.
control: one contiguous piece that the answer does not depend on. After the cut the problem must read normally and have exactly the same single answer.

Rules
- Copy each piece exactly, character by character, from the problem. Each piece must occur exactly once in it. Include the comma or the word "and" that has to go with it, so that what remains is grammatical. You may not add or change any word.
- The two pieces must not overlap.
- Do not touch the clause that asks the question. Copy that clause exactly into `question`: it must be the very start or the very end of the problem.
- Number match: either both pieces contain a number (a digit or a number word such as "two", "twice", "half"), or neither does. An unused number, a total that other numbers already give, a constant that does not matter, or a count repeated elsewhere is a good control with a number. A property such as "consecutive", "arithmetic", "evenly" is a needed piece without a number.
- If no such two pieces exist, set eligible to false and leave the other fields empty. Many problems are not eligible. Do not force a pair.

Reference answer to the full problem: {answer}

Problem:
{problem}"""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["eligible", "question", "needed", "control", "missing_fact"],
          "properties": {"eligible": {"type": "boolean"}, "question": {"type": "string"}, "needed": {"type": "string"}, "control": {"type": "string"},
                         "missing_fact": {"type": "string", "description": "what is missing after the needed cut, at most 12 words"}}}


# ---------------------------------------------------------------- checks
def span_of(text, given):
    """The exact piece to cut: the given text plus the one space that goes with it. None if it does not occur exactly once."""
    s = given.strip()
    if not s or text.count(s) != 1:
        return None
    i = text.index(s); j = i + len(s)
    if i and text[i - 1] == " " and (j == len(text) or text[j] in " ,.;:?!)\n"):
        i -= 1
    elif j < len(text) and text[j] == " " and (i == 0 or text[i - 1] in " \n("):
        j += 1
    return i, j


def cut(text, i, j):
    """(edited text, grammar fixes). The only fix is a capital letter where the cut now starts a sentence."""
    out, fixes, k = text[:i] + text[j:], [], i
    while k < len(out) and out[k] == " ":
        k += 1
    if k < len(out) and out[k].islower() and (i == 0 or re.search(r"[.?!]\s*$", out[:i])):
        for n in range(8, 41):
            lo, old = max(0, k - 8), out[max(0, k - 8):k + n]
            new = out[lo:k] + out[k].upper() + out[k + 1:k + n]
            if out.count(old) == 1 and new not in out:
                return out.replace(old, new, 1), [[old, new]]
        return None, None
    return out, fixes


def check(item, d):
    """(rows, "") or (None, reason)."""
    text, ans = item["problem"], str(item["answer"]).strip()
    if not d.get("eligible"):
        return None, "not eligible"
    ask = d["question"].strip()
    if len(ask) < 8 or text.count(ask) != 1 or not (text.strip().startswith(ask) or text.strip().endswith(ask)):
        return None, "asking clause not copied, or not at the start or end"
    q0, q1 = text.index(ask), text.index(ask) + len(ask)
    spans = {}
    for ver, key in (("Uc", "needed"), ("Ud", "control")):
        spans[ver] = span_of(text, d[key])
        if spans[ver] is None:
            return None, f"{key} span not found exactly once"
        i, j = spans[ver]
        if i < q1 and q0 < j:
            return None, f"{key} span touches the asking clause"
    (a, b), (c, e) = spans["Uc"], spans["Ud"]
    if a < e and c < b:
        return None, "the two spans overlap"
    if has_number(text[a:b]) != has_number(text[c:e]):
        return None, "not number-matched"
    rows, strict = [], True
    for ver, (i, j) in spans.items():
        out, fixes = cut(text, i, j)
        if out is None:
            return None, "capital letter fix not unique"
        m = dict(zip(FIELDS, [f"{item['item_id']}-{ver}", item["item_id"], "train", item.get("block", "train"), ver, out, text[i:j].strip(), ver == "Uc",
                              has_number(text[i:j]), ans, fixes, False]))
        bad = R.text_faults(text, m)
        if bad:
            return None, f"{ver} text_faults: {bad[0]}"
        if out != out.strip() or any(out.count(x) > text.count(x) for x in ("  ", " ,", ",,", ", .", ",.", "..", " .", " ?", "( ")):
            return None, f"{ver} trace of the cut"
        if len(out.split()) < 6 or ask not in out:
            return None, f"{ver} too short or asking clause changed"
        strict = strict and out.endswith(question_sentence(text)) and question_sentence(out) == question_sentence(text)
        rows.append(m)
    for m in rows:
        m.update(question_rule="sentence" if strict else "clause", missing_fact=d.get("missing_fact", ""), source="claude-opus-5-5 draft, unapproved")
    return rows, ""


# ---------------------------------------------------------------- API
def make_client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=key, max_retries=0)       # no retries: a retried create could start a second paid batch


def prompt_of(item):
    return PROMPT.replace("{answer}", str(item["answer"]).strip()).replace("{problem}", item["problem"])


def worst_usd(items):
    """One token per UTF-8 byte of prompt and schema (plus 400), and max_tokens of output on every call."""
    extra = len(json.dumps(SCHEMA)) + 400
    return sum((len(prompt_of(x).encode()) + extra) * V.PRICE_IN + MAX_TOKENS * V.PRICE_OUT for x in items) / 1e6


def requests_of(items):
    return [{"custom_id": x["item_id"], "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": {"type": "adaptive"},
             "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}}, "messages": [{"role": "user", "content": prompt_of(x)}]}} for x in items]


def collect(client, folder, ledger, poll):
    sub = json.loads((folder / "submission.json").read_text())
    while True:
        b = client.messages.batches.retrieve(sub["batch_id"])
        if b.processing_status == "ended":
            break
        time.sleep(poll)
    got, tin, tout = [], 0, 0
    for res in client.messages.batches.results(sub["batch_id"]):
        rec = {"item_id": res.custom_id, "stop_reason": res.result.type, "response": ""}
        if res.result.type == "succeeded":
            m = res.result.message
            tin += m.usage.input_tokens; tout += m.usage.output_tokens
            rec.update(response="".join(x.text for x in m.content if x.type == "text"), stop_reason=m.stop_reason)
        got.append(rec)
    usd = (tin * V.PRICE_IN + tout * V.PRICE_OUT) / 1e6
    V.write_jsonl(folder / "responses.jsonl", sorted(got, key=lambda r: r["item_id"]))
    V.log(ledger, event="actual", sub_id=sub["sub_id"], usd=usd, tokens_in=tin, tokens_out=tout)
    print(f"{folder.name}: {len(got)} responses, ${usd:.3f}")


def accepted(items, work):
    """Recomputed from the raw responses every time, so the output file never depends on an earlier run."""
    pairs, why = [], Counter()
    for f in sorted(work.glob("chunk_*/responses.jsonl")):
        for r in V.read_jsonl(f):
            rows, reason = None, f"stop {r['stop_reason']}"
            if r["stop_reason"] == "end_turn":
                try:
                    rows, reason = check(items[r["item_id"]], json.loads(r["response"]))
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                    reason = "bad JSON"
            if rows:
                pairs.append(rows)
            else:
                why[reason] += 1
    return pairs, why


def save(pairs, why, out, target):
    out.parent.mkdir(parents=True, exist_ok=True)
    V.write_jsonl(out, [m for p in pairs for m in p])
    print(f"{len(pairs)} pairs accepted (target {target}); number in both {sum(p[0]['has_number'] for p in pairs)}; "
          f"question sentence untouched {sum(p[0]['question_rule'] == 'sentence' for p in pairs)}; rejected {sum(why.values())}: {dict(why.most_common())}")


def main(argv=None, client=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", type=pathlib.Path, required=True); ap.add_argument("--work", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True); ap.add_argument("--ledger", type=pathlib.Path, required=True)
    ap.add_argument("--max-usd", type=float, required=True, help="cap on the whole ledger file, reservations included")
    ap.add_argument("--target", type=int, default=120); ap.add_argument("--chunk", type=int, default=30); ap.add_argument("--poll", type=float, default=20)
    ap.add_argument("--limit", type=int, default=0, help="try at most this many problems in all")
    ap.add_argument("--go", action="store_true"); ap.add_argument("--dry-run", action="store_true", help="the default without --go")
    a = ap.parse_args(argv)
    todo = [x for x in V.read_jsonl(a.problems) if x.get("group") == "easy"]
    items = {x["item_id"]: x for x in todo}
    assert len(items) == len(todo) and todo, "problems: need unique easy item_ids"
    todo = todo[:a.limit] if a.limit else todo
    go = a.go and not a.dry_run
    if not go:
        n = [todo[i:i + a.chunk] for i in range(0, len(todo), a.chunk)]
        print(f"dry run, nothing sent: {len(todo)} easy problems, {len(n)} chunks of {a.chunk}; worst case per chunk ${max(map(worst_usd, n)):.2f}, "
              f"all ${sum(map(worst_usd, n)):.2f}; ledger holds ${V.committed_usd(a.ledger):.2f}, cap ${a.max_usd:.2f}")
        if list(a.work.glob("chunk_*/responses.jsonl")):
            pairs, why = accepted(items, a.work); save(pairs, why, a.out, a.target)
        return
    client = client or make_client()
    a.work.mkdir(parents=True, exist_ok=True); a.ledger.parent.mkdir(parents=True, exist_ok=True)
    while True:
        for f in sorted(a.work.glob("chunk_*")):
            if (f / "submission.json").exists() and not (f / "responses.jsonl").exists():
                collect(client, f, a.ledger, a.poll)
        stuck = [f.name for f in a.work.glob("chunk_*") if not (f / "submission.json").exists()]
        if stuck:
            sys.exit(f"{stuck}: folder without a submission (a create call may have failed after reserving). Look before going on.")
        pairs, why = accepted(items, a.work); save(pairs, why, a.out, a.target)
        tried = {r for f in a.work.glob("chunk_*/ids.json") for r in json.loads(f.read_text())}
        left = [x for x in todo if x["item_id"] not in tried]
        if len(pairs) >= a.target or not left:
            print("done" if len(pairs) >= a.target else "no problems left: fewer pairs than the target"); return
        batch = left[:a.chunk]; worst, used = worst_usd(batch), V.committed_usd(a.ledger)
        if worst + used > a.max_usd:
            sys.exit(f"next chunk could cost ${worst:.2f}, ledger holds ${used:.2f}, cap ${a.max_usd:.2f}: stopped")
        folder = a.work / f"chunk_{len(list(a.work.glob('chunk_*'))):02d}"; folder.mkdir()
        (folder / "ids.json").write_text(json.dumps([x["item_id"] for x in batch]))
        sub = uuid.uuid4().hex[:12]
        V.log(a.ledger, event="reserve", sub_id=sub, usd=worst, n=len(batch), task="draft_train_pairs")
        b = client.messages.batches.create(requests=requests_of(batch))
        (folder / "submission.json").write_text(json.dumps({"sub_id": sub, "batch_id": b.id, "model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS}))
        V.log(a.ledger, event="submitted", sub_id=sub, batch_id=b.id)
        print(f"{folder.name}: submitted {len(batch)}, worst case ${worst:.2f}")


if __name__ == "__main__":
    main()
