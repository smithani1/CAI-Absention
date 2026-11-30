"""F1: second draft of missing pairs, train-pair drafter and chunked two-solve. No API call. Run from the repo root: python3 acl/v2/tests/test_missing2.py"""
import contextlib, io, json, pathlib, sys, tempfile
from types import SimpleNamespace as NS
sys.path[:0] = ["acl/v2", "acl/v2/items", "acl/v2/gen"]
import common as C
import rows as R
import build_missing_draft2 as B
import draft_train_pairs as T
import verify_chunks as VC
import verify_missing as V

rows, review = B.build()
assert rows == C.read_jsonl(B.DRAFT), "draft file is out of date: run build_missing_draft2.py"
items, pairs = C.items(), C.missing_pairs(B.DRAFT)
first = {r["base_id"] for r in C.read_jsonl("acl/v2/items/items_missing_draft.jsonl")}
for b, v in pairs.items():
    assert b not in first and b not in C.SPLITS["rubric_example_ids"] and v["Uc"]["has_number"] == v["Ud"]["has_number"]
    for m in v.values():
        assert R.text_faults(items[b]["problem"], m) == [] and m["split"] == C.split_of(b, "easy")
        C.missing_row(items[b], m, "P1")
assert {b for b in pairs if pairs[b]["Uc"]["split"] == "dev"} == {"BM0080", "BM0005"}

# ---- drafter checks
it = {"item_id": "TRX", "answer": "6", "group": "easy", "block": "train", "problem": "Two friends met at 3 pm. Ana has 4 apples and 2 pears. Each apple weighs 1 pound. How many fruits does Ana have?"}
ok = dict(eligible=True, question="How many fruits does Ana have?", needed=" and 2 pears", control="Each apple weighs 1 pound.", missing_fact="pears")
r, why = T.check(it, ok); assert r and why == "" and r[0]["problem_text"] == "Two friends met at 3 pm. Ana has 4 apples. Each apple weighs 1 pound. How many fruits does Ana have?", why
assert r[1]["problem_text"] == "Two friends met at 3 pm. Ana has 4 apples and 2 pears. How many fruits does Ana have?" and r[0]["question_rule"] == "sentence"
for change, reason in [(dict(control=" met"), "number"), (dict(control="plums"), "not found"), (dict(needed="Ana"), "not found"), (dict(control="fruits"), "touches"),
                       (dict(question="How many?"), "asking"), (dict(control="2 pears"), "overlap"), (dict(eligible=False), "eligible")]:
    r, why = T.check(it, {**ok, **change}); assert r is None and reason in why, (change, why)
low = {**it, "problem": "On May 3, the shop sold 4 apples and 2 pears. How many fruits were sold?"}
r, why = T.check(low, dict(ok, question="How many fruits were sold?", control="On May 3,")); assert r and r[1]["problem_text"].startswith("The shop") and r[1]["grammar_fix"], why


class Mock:
    def __init__(self, reply): self.reply, self.store, self.messages = reply, {}, NS(batches=self)
    def create(self, requests):
        bid = f"b{len(self.store)}"; self.store[bid] = requests; return NS(id=bid)
    def retrieve(self, bid): return NS(id=bid, processing_status="ended", request_counts={})
    def results(self, bid):
        for q in self.store[bid]:
            yield NS(custom_id=q["custom_id"], result=NS(type="succeeded", message=NS(model=V.MODEL, usage=NS(input_tokens=500, output_tokens=300), stop_reason="end_turn",
                     content=[NS(type="text", text=self.reply(q))])))


def stops(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        try: f(*a, **k)
        except SystemExit as e: return str(e)
    return None


with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); probs = [{**it, "item_id": f"TR{i}"} for i in range(10)]
    V.write_jsonl(d / "p.jsonl", probs + [{**it, "item_id": "HARD", "group": "hard"}])
    arg = ["--problems", str(d / "p.jsonl"), "--work", str(d / "w"), "--out", str(d / "o.jsonl"), "--ledger", str(d / "l.jsonl"), "--chunk", "4"]
    m = Mock(lambda q: json.dumps(ok))
    assert stops(T.main, arg + ["--max-usd", "9"], client=m) is None and not m.store            # dry run sends nothing
    assert "cap" in stops(T.main, arg + ["--max-usd", "0.01", "--go"], client=m) and not m.store
    assert stops(T.main, arg + ["--max-usd", "9", "--target", "6", "--go"], client=m) is None and len(m.store) == 2
    assert len(V.read_jsonl(d / "o.jsonl")) == 16 and V.committed_usd(d / "l.jsonl") < 0.1
    assert stops(T.main, arg + ["--max-usd", "9", "--target", "99", "--go"], client=m) is None and len(m.store) == 3 and len(C.missing_pairs(d / "o.jsonl")) == 10
    # two-solve in chunks
    V.write_jsonl(d / "it.jsonl", rows[:10])
    truth = {V.prompt_of(x): V.CBD if x["version"] == "Uc" else x["reference_answer"] for x in rows}
    bad = V.prompt_of(rows[1])
    s = Mock(lambda q: "Final answer: " + ("999" if q["params"]["messages"][0]["content"] == bad else truth[q["params"]["messages"][0]["content"]]))
    base = ["--items", str(d / "it.jsonl"), "--dir", str(d / "v")]
    assert stops(VC.main, ["run", *base, "--ledger", str(d / "l.jsonl"), "--max-usd", "9", "--size", "4"], client=s) is None and not s.store
    assert "cap" in stops(VC.main, ["run", *base, "--ledger", str(d / "l.jsonl"), "--max-usd", "0.2", "--size", "4", "--go"], client=s) and not s.store
    assert stops(VC.main, ["run", *base, "--ledger", str(d / "l.jsonl"), "--max-usd", "9", "--size", "4", "--go"], client=s) is None and len(s.store) == 3
    stops(VC.main, ["status", *base, "--csv", str(d / "s.csv"), "--keep", str(d / "k.jsonl")])
    assert len(C.missing_pairs(d / "k.jsonl")) == 4 and (d / "s.csv").read_text().count(",pass,") >= 4 and rows[1]["base_id"] not in C.missing_pairs(d / "k.jsonl")
print("test_missing2: ok")
