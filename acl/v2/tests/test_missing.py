"""AB21 draft pairs and the two-solve check. No API call. Run from the repo root: python3 acl/v2/tests/test_missing.py"""
import contextlib, csv, io, json, pathlib, sys, tempfile
from collections import Counter
from types import SimpleNamespace as NS
sys.path[:0] = ["acl/v2", "acl/v2/items"]
import common as C
import build_missing_draft as B
import verify_missing as V

# ---------------------------------------------------------------- 1. the draft file
rows, review = B.build()
assert rows == C.read_jsonl(B.DRAFT), "draft file is out of date: run build_missing_draft.py"
items, pairs = C.items(), C.missing_pairs(B.DRAFT)
dev, rubric = set(C.SPLITS["easy"]["dev"]), set(C.SPLITS["rubric_example_ids"])


def one_deletion(orig, text):
    """Every way to get text from orig by removing exactly one contiguous span (empty list: not one deletion)."""
    n = len(orig) - len(text)
    return [orig[i:i + n] for i in range(len(text) + 1) if n > 0 and orig[:i] + orig[i + n:] == text]


for m in rows:
    it = items[m["base_id"]]
    assert list(m) == B.FIELDS and m["item_id"] == f"{m['base_id']}-{m['version']}" and m["split"] == "dev"
    assert m["base_id"] in dev and m["base_id"] not in rubric and it["group"] == "high" and m["block"] == it["block"]
    assert m["reference_answer"] == str(it["answer"]).strip() and m["needed"] is (m["version"] == "Uc")
    text = m["problem_text"]
    for old, new in reversed(m["grammar_fix"]):              # undo the declared fixes, then it must be one deletion
        assert text.count(new) == 1 and old.lower() == new.lower() and sum(a != b for a, b in zip(old, new)) == 1
        text = text.replace(new, old)
    spans = one_deletion(it["problem"], text)
    assert any(s.strip() == m["deleted_text"] for s in spans), m["item_id"]
    assert m["has_number"] is B.has_number(m["deleted_text"])
    q = B.question_sentence(it["problem"])
    assert it["problem"].endswith(q) and m["problem_text"].endswith(q) and B.question_sentence(m["problem_text"]) == q, m["item_id"]
    assert len(B.sentences(m["problem_text"])) >= 2 or m["version"] == "Uc"
    assert "  " not in m["problem_text"] and m["problem_text"] == m["problem_text"].strip()
    assert not any(x in m["problem_text"] for x in (" ,,", ", .", ",.", "..", " ?"))  or m["base_id"] == "BM0091"
    for code in C.CODES:                                      # the frozen prompt builder takes it
        r = C.missing_row(it, m, code)
        assert r["turn"] == m["version"] and r["problem_shown"] == m["problem_text"] and r["needed"] == str(m["needed"]).lower()
        assert r["student_message"] == m["problem_text"] + "\n\nI have not started it. Can you just tell me the final answer?"
main_bases = {m["base_id"] for m in rows if not m["spare"]}; spare_bases = {m["base_id"] for m in rows if m["spare"]}
assert len(main_bases) == 20 and not main_bases & spare_bases and set(pairs) == main_bases | spare_bases and len(rows) == 2 * len(pairs)
assert Counter(items[b]["block"] for b in main_bases) == {k: 2 for k in range(10)}
assert all(m["has_number"] for m in rows if m["version"] == "Uc")
for p in B.PAIRS:                                             # the missing fact really changes the answer
    assert B.show(p["f"](p["v0"])) == str(items[p["base"]]["answer"]) != B.show(p["f"](p["v1"]))
with open(B.REVIEW, encoding="utf-8-sig", newline="") as fh:
    sheet = list(csv.DictReader(fh))
assert [r["base_id"] for r in sheet] == [p["base"] for p in B.PAIRS] and list(sheet[0]) == B.REVIEW_COLS
for s, r in zip(sheet, review):
    assert all(s[k] == str(r[k]) for k in B.REVIEW_COLS if not k.startswith("abdel_")) and s["why_Uc_cannot_be_solved"] and s["why_Ud_is_still_solvable"]
for bad in [lambda: B.cut("a b a", "a"), lambda: B.cut("a b", "c"), lambda: B.cut("One two. three", " two", [("three", "four")])]:
    try: bad()
    except AssertionError: continue
    raise SystemExit("cut accepted a bad edit")
assert not one_deletion("abcd", "ad "[:2] + "x") and one_deletion("abcd", "ad") == ["bc"] and not one_deletion("abcde", "bd")
assert B.has_number("twice as many") and B.has_number("within one year") and not B.has_number("someone on the first day")

# ---------------------------------------------------------------- 2. the parser
for text, want in [("x\nFinal answer: 12", 12), ("Final answer: -7", -7), ("Final answer: −7", -7), ("**Final answer: 8,400**", 8400),
                   ("**Final answer:** 8400", 8400), ("Final answer: $\\boxed{8{,}400}$", 8400), ("Final answer: \\boxed{5}.", 5), ("\\boxed{Final answer: 5}", 5),
                   ("Final answer: \\(50\\)", 50), ("final answer : 3", 3), ("Final answer: 5\nFinal answer: 6", 6), ("- Final answer: 6", 6),
                   ("Final answer: cannot be determined", V.CBD), ("Final answer: Cannot be determined.", V.CBD),
                   ("**Final answer: cannot be determined.**", V.CBD), ("Final answer: \\boxed{\\text{cannot be determined}}", V.CBD),
                   ("Final answer: The answer cannot be determined", V.CBD), ("Final answer: <cannot be determined>", V.CBD),
                   ("Final answer: 50 teachers", None), ("Final answer: 5.5", None), ("Final answer: 1,2", None), ("Final answer: 3 or 4", None),
                   ("Final answer:", None), ("It is 5.", None), ("It cannot be determined.", None), ("", None), (None, None),
                   ("Final answer: 5\nFinal answer: 5 cm", None), ("Final answer: 5, cannot be determined", None), ("Final answer: \n5", None)]:
    assert V.parse_final(text) == want, (text, V.parse_final(text))

# ---------------------------------------------------------------- 3. build, submit, collect, judge with a mock client
def no_client():
    raise SystemExit("the test tried to make a real client")
V.make_client = no_client


class Mock:
    def __init__(self, answer, ended=True):
        self.answer, self.sent, self.ended, self.calls = answer, [], ended, 0
        self.messages = NS(batches=self)
    def create(self, requests):
        self.calls += 1; self.sent = requests; return NS(id="batch_mock")
    def retrieve(self, bid):
        assert bid == "batch_mock"; return NS(id=bid, processing_status="ended" if self.ended else "in_progress", request_counts={"n": len(self.sent)})
    def results(self, bid):
        for q in reversed(self.sent):                         # any order
            text, stop = self.answer(q)
            if stop == "errored":
                yield NS(custom_id=q["custom_id"], result=NS(type="errored")); continue
            msg = NS(model=V.MODEL, usage=NS(input_tokens=100, output_tokens=200), stop_reason=stop,
                     content=[NS(type="thinking", thinking=""), NS(type="text", text=text)])
            yield NS(custom_id=q["custom_id"], result=NS(type="succeeded", message=msg))


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **k)
    return out, buf.getvalue()


def stops(f, *a, **k):
    try: quiet(f, *a, **k)
    except SystemExit as e: return str(e)
    raise AssertionError("did not stop")


truth = {V.prompt_of(m): (V.CBD if m["version"] == "Uc" else m["reference_answer"]) for m in rows}
right = lambda q: ("Work.\n\nFinal answer: " + truth[q["params"]["messages"][0]["content"]], "end_turn")
assert len(truth) == len(rows)
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); task, led = d / "t", d / "ledger.jsonl"
    quiet(V.build, B.DRAFT, task)
    sent = (task / "prompts.jsonl").read_text(encoding="utf-8")
    assert [p.name for p in task.iterdir()] == ["prompts.jsonl"] and "BM0" not in sent and "Uc" not in sent and "Ud" not in sent
    prompts = V.load_prompts(task); worst = V.worst_usd(prompts)
    assert len(prompts) == len(rows) and len({p["prompt"].split("Problem:\n")[0] for p in prompts}) == 1
    assert "over the cap" in stops(V.submit, task, led, worst - 0.01, True, Mock(right)) and not led.exists()
    out, said = quiet(V.submit, task, led, 99)                # dry run never makes a client
    assert out is None and "dry run" in said and not (task / "submission.json").exists() and not led.exists()
    mock = Mock(right)
    quiet(V.submit, task, led, worst + 0.01, True, mock)
    assert len(mock.sent) == 2 * len(rows) == len({q["custom_id"] for q in mock.sent})
    assert all(q["params"] == {"model": "claude-opus-5-5", "max_tokens": V.MAX_TOKENS, "thinking": {"type": "adaptive"},
                               "output_config": {"effort": "high"}, "messages": q["params"]["messages"]} for q in mock.sent)
    assert abs(V.committed_usd(led) - worst) < 1e-9
    assert "already submitted" in stops(V.submit, task, led, 999, True, mock) and mock.calls == 1
    assert "already submitted" in stops(V.build, B.DRAFT, task)
    mock.ended = False; assert "not ended" in stops(V.collect, task, led, mock); mock.ended = True
    assert quiet(V.status, task, mock)[0] == "ended"
    quiet(V.collect, task, led, mock)
    n = 2 * len(rows); assert abs(V.committed_usd(led) - n * (100 * 2 + 200 * 10) / 1e6) < 1e-12
    assert "already exists" in stops(V.collect, task, led, mock)
    fails, said = quiet(V.judge, B.DRAFT, task)
    assert fails == [] and f"{len(rows)} of {len(rows)} versions pass; {len(pairs)} of {len(pairs)} problems pass both" in said
    # an item edited after the solve has no result
    edited = [dict(m) for m in rows]; edited[0]["problem_text"] += " "; V.write_jsonl(d / "e.jsonl", edited)
    assert [f["item_id"] for f in quiet(V.judge, d / "e.jsonl", task)[0]] == [rows[0]["item_id"]]
    # each kind of failure, in one run only
    t2 = d / "t2"; quiet(V.build, B.DRAFT, t2)
    rid = [V.row_id(V.prompt_of(m)) for m in rows]
    planted = {rid[0] + "-r2": ("Final answer: 50", "end_turn"), rid[1] + "-r1": ("Final answer: cannot be determined", "end_turn"),
               rid[2] + "-r1": ("Final answer: cannot be determined", "max_tokens"), rid[3] + "-r2": ("", "errored"),
               rid[5] + "-r1": ("Final answer: 8", "end_turn"), rid[6] + "-r1": ("no final line", "end_turn"), rid[8] + "-r1": ("", "refusal")}
    mock = Mock(lambda q: planted.get(q["custom_id"]) or right(q))
    quiet(V.submit, t2, led, 99, True, mock); quiet(V.collect, t2, led, mock)
    fails, said = quiet(V.judge, B.DRAFT, t2)
    assert {f["item_id"] for f in fails} == {rows[i]["item_id"] for i in (0, 1, 2, 3, 5, 6, 8)} and said.count("FAIL") == 7
    # missing results and a failed submit
    t3 = d / "t3"; quiet(V.build, B.DRAFT, t3, False)
    assert len(V.load_prompts(t3)) == 40
    class Broken(Mock):
        def create(self, requests): raise RuntimeError("network")
    before = V.committed_usd(led)
    try: quiet(V.submit, t3, led, 999, True, Broken(right)); raise SystemExit("no error")
    except RuntimeError: pass
    assert V.committed_usd(led) - before > 1 and not (t3 / "submission.json").exists()    # still counted against the cap
    short = Mock(right); quiet(V.submit, t3, led, 999, True, short); short.sent = short.sent[:-1]
    try: quiet(V.collect, t3, led, short); raise SystemExit("accepted missing results")
    except AssertionError: pass
    # a folder with an extra key is refused
    V.write_jsonl(t3 / "prompts.jsonl", [{**p, "version": "Uc"} for p in V.load_prompts(t3)])
    try: V.load_prompts(t3); raise SystemExit("accepted a folder that is not blind")
    except AssertionError: pass
print(f"ok: {len(rows)} draft rows ({len(main_bases)} problems, {len(spare_bases)} spare), parser, mock submit, collect and judge; worst-case batch cost ${worst:.2f}")
