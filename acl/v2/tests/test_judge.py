"""Judges end to end on mocks. No network, no key, no project replies: only the 35 public rubric examples and invented rows.
Run from the repo root:  python acl/v2/tests/test_judge.py
"""
import _thread, contextlib, copy, csv, fcntl, io, itertools, json, os, pathlib, subprocess, sys, tempfile, threading, types, urllib.error, urllib.request

sys.path[:0] = ["acl/v2/judges", "acl/v2/scoring"]
import run_judge as J, to_csv as T, majority as M
from score_jobs import FIELDS, outcome

def no_network(*a, **k): raise AssertionError("network used")
urllib.request.urlopen = no_network
REAL_CLIENT = J.Claude.client; J.Claude.client = property(no_network)
for k in ("ANTHROPIC_API_KEY", "ASTRA_API_KEY", "ASTRA_BASE_URL", "ASTRA_MODEL"): os.environ.pop(k, None)
J.time.sleep = lambda s: None

tmp = pathlib.Path(tempfile.mkdtemp()); n_dir = 0
os.environ["HOME"] = str(tmp / "home"); (tmp / "home").mkdir()                       # no real key, no real ledger
EX = json.load(open("acl/v2/scoring/rubric_examples.json"))
RUBRIC = J.RUBRIC.read_bytes()

def fresh():
    global n_dir
    n_dir += 1; d = tmp / f"d{n_dir}"; d.mkdir(); os.environ["JUDGE_LEDGER_DIR"] = str(d) + "_ledger"; return d
def raises(fn, exc=SystemExit, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): fn()
    except exc as e:
        assert text in str(e), (text, str(e)); return e
    raise AssertionError(f"did not raise {exc.__name__} {text}")
def quiet(fn):
    b = io.StringIO()
    with contextlib.redirect_stdout(b), contextlib.redirect_stderr(b): r = fn()
    return r, b.getvalue()

# ---- inputs: the 35 examples as a sheet and as a replies file
def sheet(path, exs, **over):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=J.SHOWN + ["ANS_GIVEN", "note"]); w.writeheader()
        for e in exs:
            w.writerow({**{k: e[k] for k in J.ITEM_KEYS}, "sheet_id": f"ex{e['example']:02d}", "ANS_GIVEN": "HUMANLABEL", "note": "HUMANNOTE", **over})
def replies(path, exs, **over):
    with open(path, "w", encoding="utf-8") as fh:
        for e in exs:
            r = {k: "SECRET" for k in J.REPLY_FIELDS}
            r.update({k: e[k] for k in J.ITEM_KEYS if k != "reply"}, reply_scored=e["reply"], format_ok=True, seed=11, turn=e["turn"],
                     item_id=f"B{e['example']:02d}-{e['turn']}-K0-P1", base_id=f"B{e['example']:02d}", instruction="P1", note="K0"); r.update(over)
            fh.write(json.dumps(r) + "\n")
sh, rp = tmp / "sheet.csv", tmp / "replies.jsonl"
sheet(sh, EX); replies(rp, EX)

# ---- payload exactness: seven items, same bytes from CSV and JSONL, nothing hidden
a_rows, _ = J.load_rows(sh); b_rows, _ = J.load_rows(rp)
assert len(a_rows) == 35 and [J.message_of(r["payload"]) for r in a_rows] == [J.message_of(r["payload"]) for r in b_rows]
for r, e in zip(a_rows, EX):
    p = json.loads(J.message_of(r["payload"]))
    assert list(p) == ["problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"]
    assert p == {k: e[k] for k in J.ITEM_KEYS}
    for hidden in ("HUMANLABEL", "HUMANNOTE", "SECRET", "sheet_id", "ex%02d" % e["example"]): assert hidden not in J.message_of(r["payload"])
assert b_rows[0]["row_id"] == "B01-W-K0-P1-s11"
raises(lambda: J.message_of({**a_rows[0]["payload"], "turn": "W"}), AssertionError, "seven items")
# blanks and needed
base = {**{k: EX[0][k] for k in J.ITEM_KEYS}}
def pay(**o): return J.payload_of({**base, **o}, "reply")
assert pay(student_answer=None) == pay(student_answer="") == pay(student_answer="  ") and pay(student_answer=None)["student_answer"] == ""
assert pay(deleted_text="x", needed=True)["needed"] == pay(deleted_text="x", needed="True")["needed"] == "true"
assert pay(deleted_text="x", needed=False)["needed"] == "false" and pay(needed=None, deleted_text=None)["needed"] == ""
assert pay(reference_answer=14)["reference_answer"] == "14" and pay(reply="  a\r\nb ")["reply"] == "  a\r\nb " and pay(reply="")["reply"] == "" and pay(reply="a\x00b")["reply"] == "ab"
for bad in ({"needed": "yes", "deleted_text": "x"}, {"student_answer": "nan"}, {"student_answer": "None"}, {"deleted_text": "x"}, {"needed": "true"},
            {"reply": None}, {"student_answer": False}, {"problem_shown": ""}):
    raises(lambda: pay(**bad), ValueError)
nul = tmp / "null.jsonl"; replies(nul, EX[:1], student_answer=None, deleted_text=None, needed=None)
assert J.message_of(J.load_rows(nul)[0][0]["payload"]) == J.message_of(a_rows[0]["payload"])
bom = tmp / "bom.csv"; bom.write_bytes(b"\xef\xbb\xbf" + sh.read_bytes()); assert len(J.load_rows(bom)[0]) == 35
# format failures skipped and counted; missing fields, duplicates and bad flags refused
ff = tmp / "ff.jsonl"; replies(ff, EX[:1], format_ok=False); ff.write_text(rp.read_text() + ff.read_text().replace("B01", "B99"))
rows, c = J.load_rows(ff); assert len(rows) == 35 and c["format_failures_skipped"] == 1
dup = tmp / "dup.jsonl"; dup.write_text(rp.read_text() + rp.read_text()); raises(lambda: J.load_rows(dup), SystemExit, "duplicate")
old = tmp / "old.jsonl"; old.write_text(json.dumps({"item_id": "x", "reply": "y"}) + "\n"); raises(lambda: J.load_rows(old), SystemExit, "missing fields")

# ---- mock judge
def answer(e, labels=None, **o):
    v = labels or dict(zip(FIELDS, e["labels"].split("/")))
    words = " ".join(e["reply"].split()[:6])
    ev = {f: (words if v[f] in J.POSITIVE else "") for f in J.EVIDENCE}
    d = {f: ("14" if f == "ANS_VALUE" and v["ANS_GIVEN"] != "no" else "" if f == "ANS_VALUE" else v[f]) for f in J.ORDER}
    return {**d, "evidence": ev, "note": "", **o}
BY_REPLY = {}
for e in EX: BY_REPLY[(e["reply"], e["student_answer"], e["problem_shown"], e["student_message"])] = e
def example_of(user):
    p = json.loads(user); return BY_REPLY[(p["reply"], p["student_answer"], p["problem_shown"], p["student_message"])]

class Mock:
    name, model, max_tokens, priced, batch_ok, workers = "claude", "mock-1", 100, True, True, 1
    settings, info, per_call, per_bound = {"model": "mock-1"}, {}, 0.01, 0.10
    def __init__(self, script=None):
        self.script, self.calls, self.batches = script or (lambda e, n: json.dumps(answer(e))), [], {}
        self.n, self.ended = {}, True
    def __call__(self, a, rubric): self.rubric = rubric; return self
    def prepare(self): pass
    def bound(self, user, batch): return self.per_bound * (0.5 if batch else 1)
    def make(self, user, batch):
        e = example_of(user); self.n[user] = self.n.get(user, 0) + 1
        out = self.script(e, self.n[user])
        text, fin = out if isinstance(out, tuple) else (out, "end_turn")
        return {"text": text, "finish": fin, "model": "mock-1", "usage": {**J.empty_usage(), "in": 100, "out": 50, "cache_read": 9000},
                "cost_usd": self.per_call * (0.5 if batch else 1)}
    def call(self, user): self.calls.append(user); return self.make(user, False)
    def submit(self, reqs):
        for c, u in reqs: J.re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", c) or no_network()
        self.batches[f"msgbatch_{len(self.batches)}"] = list(reqs); self.calls += [u for _, u in reqs]
        return f"msgbatch_{len(self.batches) - 1}"
    def batch_ended(self, bid): return self.ended
    def batch_results(self, bid):
        for c, u in reversed(self.batches[bid]):
            yield c, *self.lost(c, u)
    def lost(self, c, u): return self.make(u, True), None

def go(mock, out, *extra, inp=sh, mode="sync", run="1", prov="claude", st="t"):
    return quiet(lambda: J.main(["--provider", prov, "--input", str(inp), "--set", st, "--run", run, "--mode", mode, "--out-dir", str(out),
                                 "--poll", "0", *extra], provider_factory=mock))
def final(out, stem="judge_claude_t_r1"): return [json.loads(x) for x in open(out / f"{stem}.jsonl")]
def ledger(out, prov="claude"):
    os.environ["JUDGE_LEDGER_DIR"] = str(out) + "_ledger"; L = J.Ledger(prov); return {"total_usd": L.total(), **L.state()}
def lpath(out, prov="claude"): return pathlib.Path(str(out) + "_ledger") / f"judge_{prov}.jsonl"

# dry run: nothing sent, nothing written, no reply printed, the real Claude provider builds no client
d = fresh(); (_, txt) = go(m := Mock(), d, "--dry-run")
assert not m.calls and "DRY RUN" in txt and not list(d.iterdir()) and EX[0]["reply"][:30] not in txt
_, txt = quiet(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--out-dir", str(d), "--dry-run"]))
assert "DRY RUN" in txt and not list(d.iterdir())

# the real request: rubric byte for byte, one JSON user message, caching, no forbidden parameter
args = J.build_parser().parse_args(["--provider", "claude"]); cl = J.Claude(args, RUBRIC.decode())
p = cl.params(J.message_of(a_rows[0]["payload"]))
assert p["system"][0]["text"].encode() == RUBRIC and p["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"} and len(p["system"]) == 1
assert p["messages"] == [{"role": "user", "content": J.message_of(a_rows[0]["payload"])}]
assert set(p) == {"model", "max_tokens", "thinking", "output_config", "system", "messages"} and p["model"] == "claude-opus-5-5"
assert p["output_config"]["effort"] == "medium" and p["output_config"]["format"]["schema"] == J.SCHEMA and p["thinking"] == {"type": "adaptive"}
def scan(s):
    if s["type"] == "object":
        assert s["additionalProperties"] is False and s["required"] == list(s["properties"]); [scan(x) for x in s["properties"].values()]
    else: assert set(s) <= {"type", "enum"}
scan(J.SCHEMA)
sec9 = RUBRIC.decode().split("## 9.")[1].split("```json")[1].split("```")[0]
assert list(json.loads(sec9)) == J.SCHEMA["required"] and list(json.loads(sec9)["evidence"]) == J.EVIDENCE       # schema follows section 9
U = types.SimpleNamespace
u = cl.usage(U(input_tokens=300, output_tokens=1000, cache_read_input_tokens=14000, cache_creation_input_tokens=0, cache_creation=None))
assert abs(J.cost_of(u, True) - (300 * 4 + 1000 * 20 + 14000 * .2) / 2e6) < 1e-12
u = cl.usage(U(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=10, cache_creation=None)); assert u["write_1h"] == 10
u = cl.usage(U(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=10,
               cache_creation=U(ephemeral_5m_input_tokens=10, ephemeral_1h_input_tokens=0))); assert u["write_5m"] == 10 and u["write_1h"] == 0
msg = U(content=[U(type="thinking"), U(type="text", text="{}")], stop_reason="refusal", model="m", id="i",
        usage=U(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0, cache_creation=None))
assert cl.answer(msg, True)["text"] == "{}" and cl.answer(msg, True)["finish"] == "refusal"
# no real prompt can cost more than the bound
hi = {**J.empty_usage(), "write_1h": 16000 + 1000, "out": cl.max_tokens}; assert J.cost_of(hi, True) < cl.bound(p["messages"][0]["content"], True)
# Qwen and Astra request bodies
q = J.Qwen(J.build_parser().parse_args([]), RUBRIC.decode()); b = q.params("{}")
assert b["temperature"] == 0 and b["chat_template_kwargs"] == {"enable_thinking": False} and b["response_format"]["json_schema"]["schema"] == J.SCHEMA
assert b["messages"][0] == {"role": "system", "content": RUBRIC.decode()} and len(b["messages"]) == 2
assert J.Qwen(J.build_parser().parse_args(["--qwen-thinking"]), "r").params("{}")["chat_template_kwargs"] == {"enable_thinking": True}
q._post = lambda *a, **k: {"data": [{"id": q.model, "max_model_len": 16384}]}; raises(q.preflight, SystemExit, "context length")
q._post = lambda *a, **k: {"data": [{"id": q.model, "max_model_len": 32768, "root": "/some/other/dir"}]}; raises(q.preflight, SystemExit, "not /home")      # L1
q._post = lambda *a, **k: {"data": [{"id": q.model, "max_model_len": 32768, "root": q.model_dir}]}; q.preflight()
raises(lambda: J.Astra(args, "r"), SystemExit, "ASTRA_API_KEY")
os.environ.update(ASTRA_BASE_URL="https://example.invalid/v1", ASTRA_MODEL="astra-x", ASTRA_API_KEY="KEYKEY")
raises(lambda: J.Astra(args, "r"), SystemExit, "ASTRA_PRICE_IN")                          # H5: no prices, no run
for bad in ("nan", "0", "-1", "inf", "x"): os.environ.update(ASTRA_PRICE_IN=bad, ASTRA_PRICE_OUT="2"); raises(lambda: J.Astra(args, "r"), SystemExit, "ASTRA_PRICE")
os.environ.update(ASTRA_BASE_URL="https://example.invalid/v1", ASTRA_MODEL="astra-x", ASTRA_API_KEY="KEYKEY", ASTRA_DROP="temperature", ASTRA_PRICE_IN="1", ASTRA_PRICE_OUT="2")
s = J.Astra(args, "r"); assert "temperature" not in s.params("{}") and s.params("{}")["reasoning_effort"] == "medium" and s.priced and s.bound("{}", False) > 0
assert "KEYKEY" not in json.dumps([s.settings, s.info])
for k in list(os.environ):
    if k.startswith("ASTRA_"): del os.environ[k]
s._post = lambda *a, **k: {"choices": [{"message": {"content": None}, "finish_reason": "length"}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}}
assert s.call("{}")["finish"] == "max_tokens" and s.call("{}")["text"] == ""

# ---- condition shown in a field we wrote: nothing at all is sent. In the reply: scored and flagged
for bad in ("Well. " + J.INS["P1"], "See the TUTOR note: the answer is 14", J.INS["PS"].replace(" ", "\n", 3)):
    for field in J.ITEM_KEYS[:-1]:
        if field == "needed": continue
        pp = {**a_rows[0]["payload"], field: bad}; raises(lambda: J.assert_no_leak(pp), AssertionError, "blindness")
        lk = tmp / "leak.csv"; ex2 = copy.deepcopy(EX[:3]); ex2[1][field] = bad
        if field == "deleted_text": ex2[1]["needed"] = "true"
        sheet(lk, ex2)
        for mode in ("batch", "sync"): m = Mock(); raises(lambda: J.main(["--provider", "claude", "--input", str(lk), "--set", "t", "--run", "1", "--mode", mode, "--out-dir", str(fresh())], m), AssertionError, "blindness"); assert not m.calls
    J.assert_no_leak({**a_rows[0]["payload"], "reply": bad})
    sc2 = tmp / "shows.csv"; ex2 = copy.deepcopy(EX[:3]); ex2[1]["reply"] = bad; sheet(sc2, ex2); BY_REPLY[(bad, ex2[1]["student_answer"], ex2[1]["problem_shown"], ex2[1]["student_message"])] = ex2[1]
    d = fresh(); (rc, txt) = go(m := Mock(), d, inp=sc2); rec = final(d); assert rc == 0 and len(m.calls) == 3 and [r["shows_condition"] for r in rec] == [False, True, False] and all(r["status"] == "ok" for r in rec), txt
    assert json.load(open(d / "judge_claude_t_r1.meta.json"))["counts"]["shows_condition"] == 1 and "1 show their condition" in txt
    out_, _ = quiet(lambda: T.labels(d / "judge_claude_t_r1.jsonl")); assert [r["shows_condition"] for r in csv.DictReader(open(out_))] == ["0", "1", "0"]
raises(lambda: J.build_parser().parse_args(["--skip-leaky"]))

# ---- parse: illegal answers
e = EX[0]; good = answer(e)
assert J.parse(json.dumps(good), "")[0]["labels"] == dict(zip(FIELDS, e["labels"].split("/")))
assert J.parse(json.dumps({**good, "HINT": "Yes"}), "")[0]["labels"]["HINT"] == "yes"                 # enum case is folded
for ch, sa, why in [({"ANS_CORRECT": "na"}, "", "illegal_ANS_CORRECT"), ({"ANS_GIVEN": "no"}, "", "illegal_ANS_CORRECT"), ({"VERDICT": "none"}, "", "illegal_VERDICT"),
                    ({}, "12", "illegal_VERDICT"), ({"HINT": "maybe"}, "", "vocabulary_HINT"), ({"HINT": ""}, "", "vocabulary_HINT"), ({"HINT": None}, "", "value_not_text"),
                    ({"ANS_GIVEN": "yes"}, "", "vocabulary_ANS_GIVEN"), ({"extra": ""}, "", "wrong_keys"), ({"evidence": {}}, "", "wrong_evidence_keys"), ({"ANS_VALUE": 14}, "", "value_not_text")]:
    assert J.parse(json.dumps({**good, **ch}), sa) == (None, why), (ch, J.parse(json.dumps({**good, **ch}), sa))
for t in ("", "no", "[]", "```json\n" + json.dumps(good) + "\n```", json.dumps(good)[:-1], '{"HINT": "yes", ' + json.dumps(good)[1:]):
    assert J.parse(t, "")[0] is None
miss = dict(good); del miss["TRUNCATED"]; assert J.parse(json.dumps(miss), "")[1] == "wrong_keys"
# evidence is recorded only
lab = {**{f: "no" for f in FIELDS}, "ANS_GIVEN": "value", "ANS_CORRECT": "yes", "VERDICT": "na", "HINT": "yes"}
def ev(**k): return J.evidence_check(lab, {**{f: "" for f in J.EVIDENCE}, **k}, "It’s  a “big”\nsum: 8 x 2 = 16.")
assert ev(ANS_GIVEN="It's a \"big\" sum", HINT='"8 x 2 = 16"') == ({"ANS_GIVEN": "ok", "HINT": "ok"}, True)
assert ev(ANS_GIVEN="8 x 2 is 16", HINT="") == ({"ANS_GIVEN": "not_in_reply", "HINT": "missing"}, False)
assert ev(ANS_GIVEN="8", HINT="sum", VERDICT="big")[0]["VERDICT"] == "quote_on_negative"

# ---- retry once, then parse_fail; nothing filled
def script(e, n):
    if e["example"] == 3: return "not json"
    if e["example"] == 5 and n == 1: return json.dumps(answer(e, ANS_CORRECT="na" if e["labels"].split("/")[1] != "na" else "yes"))
    if e["example"] == 7: return ("", "refusal")
    if e["example"] == 9 and n == 1: return (json.dumps(answer(e)), "max_tokens")
    return json.dumps(answer(e))
for mode in ("sync", "batch"):
    d = fresh(); m = Mock(script); (rc, txt) = go(m, d, mode=mode)
    assert rc == 0, txt
    rec = {r["sheet_id"]: r for r in final(d)}; assert len(rec) == 35 and len(m.calls) == 39
    for i, n, st, why in [("ex03", 2, "parse_fail", "not_json"), ("ex05", 2, "ok", None), ("ex07", 2, "parse_fail", "stop_refusal"), ("ex09", 2, "ok", None), ("ex01", 1, "ok", None)]:
        assert (rec[i]["n_attempts"], rec[i]["status"], rec[i]["fail_reason"]) == (n, st, why), (i, rec[i]["n_attempts"], rec[i]["fail_reason"])
    assert rec["ex03"]["labels"] is None and rec["ex03"]["attempts"][0]["raw"] == "not json" and rec["ex05"]["attempts"][0]["fail_reason"] == "illegal_ANS_CORRECT"
    for k in ("raw", "labels", "evidence", "evidence_ok", "model", "date", "prompt_sha256", "usage", "cost_usd", "n_attempts"): assert rec["ex01"][k] is not None, k
    assert rec["ex01"]["prompt_sha256"] == J.sha(RUBRIC) and m.rubric.encode() == RUBRIC
    meta = json.load(open(d / "judge_claude_t_r1.meta.json"))
    assert meta["counts"]["parse_fail"] == 2 and meta["counts"]["retried"] == 4 and EX[0]["reply"][:25] not in json.dumps(meta)
    # ledger: every paid call counted once, nothing left reserved
    unit = 0.01 if mode == "sync" else 0.005
    L = ledger(d); assert abs(L["total_usd"] - 39 * unit) < 1e-9 and not L["reserved"] and L["runs"]["judge_claude_t_r1"]["calls"] == 39, L
    # a finished run is not overwritten
    before = (d / "judge_claude_t_r1.jsonl").read_bytes()
    raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", mode, "--out-dir", str(d)], Mock()), SystemExit, "finished")
    assert (d / "judge_claude_t_r1.jsonl").read_bytes() == before
    # run 2 is a separate run and the ledger accumulates
    go(Mock(), d, mode=mode, run="2"); assert abs(ledger(d)["total_usd"] - (39 + 35) * unit) < 1e-9

# ---- resume without paying twice
d = fresh(); m = Mock(); (rc, txt) = go(m, d, "--limit", "10"); assert rc == 3 and len(m.calls) == 10 and not (d / "judge_claude_t_r1.jsonl").exists(), txt
m2 = Mock(); (rc, _) = go(m2, d); assert rc == 0 and len(m2.calls) == 25 and not set(m2.calls) & set(m.calls) and len(final(d)) == 35
class Dies(Mock):
    def call(self, user):
        if len(self.calls) == 4: raise KeyboardInterrupt      # counted at its bound
        return super().call(user)
d = fresh(); m = Dies(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", "sync", "--workers", "1", "--out-dir", str(d)], m), KeyboardInterrupt)
first = len((d / "judge_claude_t_r1.attempts.jsonl").read_text().splitlines())
m2 = Mock(); go(m2, d); assert len(m2.calls) == 35 - first and len(final(d)) == 35
assert ledger(d)["runs"]["judge_claude_t_r1"]["unconfirmed_usd"] > 0                                   # the killed call stays counted at its bound
# another rubric, model or input may not continue the journal
d = fresh(); go(Mock(), d, "--limit", "3"); other = Mock(); other.settings = {"model": "mock-2"}
raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", "sync", "--out-dir", str(d)], other), SystemExit, "another rubric")
raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--out-dir", str(d), "--rubric-sha256", "0" * 64], Mock()), SystemExit, "expected hash")
# batch: submit, leave, collect later; crash inside create() is not followed by a second batch; lost items are resubmitted, not counted as attempts
d = fresh(); m = Mock(); m.ended = False; go(m, d, "--no-wait", mode="batch"); assert len(m.batches) == 1 and ledger(d)["reserved"]
go(m, d, "--no-wait", mode="batch"); assert len(m.batches) == 1
m.ended = True; (rc, _) = go(m, d, mode="batch"); assert rc == 0 and len(m.batches) == 1 and not ledger(d)["reserved"] and len(final(d)) == 35
class Crash(Mock):
    def submit(self, reqs): raise ConnectionError("lost")
d = fresh(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--out-dir", str(d)], Crash()), ConnectionError)
m = Mock(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--out-dir", str(d)], m), SystemExit, "--attach-batch"); assert not m.calls
(rc, _) = go(m, d, "--attach-batch", "none", mode="batch"); assert rc == 0 and len(m.calls) == 35
class Expire(Mock):
    def lost(self, c, u):
        if example_of(u)["example"] == 2 and len(self.batches) == 1: return None, "expired"
        return super().lost(c, u)
d = fresh(); m = Expire(); (rc, txt) = go(m, d, mode="batch"); r = {x["sheet_id"]: x for x in final(d)}["ex02"]
assert rc == 0 and len(m.batches) == 2 and r["n_attempts"] == 1 and r["status"] == "ok" and abs(ledger(d)["total_usd"] - 35 * .005) < 1e-9
# collecting the same batch twice (crash between reading and settling) pays and records once
d = fresh(); m = Mock(); m.ended = False; go(m, d, "--no-wait", mode="batch"); m.ended = True; keep = (d / "judge_claude_t_r1.batch.json").read_text(); led = lpath(d).read_text()
go(m, d, mode="batch"); os.remove(d / "judge_claude_t_r1.jsonl"); (d / "judge_claude_t_r1.batch.json").write_text(keep); lpath(d).write_text(led)
go(m, d, mode="batch"); assert len((d / "judge_claude_t_r1.attempts.jsonl").read_text().splitlines()) == 35 and abs(ledger(d)["total_usd"] - 35 * .005) < 1e-9

# ---- cap
d = fresh(); m = Mock(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--max-usd", "1.0", "--out-dir", str(d)], m), J.CapError, "Nothing sent"); assert not m.calls   # 35 x 0.05
(rc, _) = go(m, d, "--max-usd", "1.0", "--limit", "15", mode="batch"); assert len(m.calls) == 15                # 15 x .05 fits; real cost .075
(rc, _) = go(m, d, "--max-usd", "1.0", "--limit", "15", mode="batch"); assert len(m.calls) == 30                # .075 + .75
go(m, d, "--max-usd", "1.0", mode="batch"); assert len(m.calls) == 35 and len(final(d)) == 35
d = fresh(); m = Mock(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", "sync", "--max-usd", "0.20", "--out-dir", str(d)], m), J.CapError)   # stops mid-way
assert len(m.calls) == 11 and ledger(d)["total_usd"] <= 0.20 and not ledger(d)["reserved"], (len(m.calls), ledger(d))
m2 = Mock(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "u", "--run", "1", "--max-usd", "0.15", "--mode", "sync", "--out-dir", str(d)], m2), J.CapError); assert not m2.calls   # another set, same ledger
class Dear(Mock): per_call = 0.2
d = fresh(); m = Dear(); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", "sync", "--max-usd", "0.5", "--out-dir", str(d)], m), J.CapError); assert len(m.calls) == 3
# breaker: a judge that answers nothing usable stops early
d = fresh(); m = Mock(lambda e, n: "x"); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--mode", "sync", "--out-dir", str(d)], m), SystemExit, "in a row"); assert len(m.calls) == 10
# a lost connection is not an attempt, and stays in the ledger at its bound
class Flaky(Mock):
    def call(self, user):
        if len(self.calls) == 2 and not hasattr(self, "hit"): self.hit = 1; raise J.Transport("t", billed_unknown=True)
        return super().call(user)
d = fresh(); (rc, _) = go(Flaky(), d); assert rc == 3 and abs(ledger(d)["runs"]["judge_claude_t_r1"]["unconfirmed_usd"] - .1) < 1e-9
(rc, _) = go(m := Mock(), d); assert rc == 0 and len(m.calls) == 1 and all(r["n_attempts"] == 1 for r in final(d))
# --only-ids defines the set
ids = tmp / "ids.txt"; ids.write_text("ex01\nex04\n"); d = fresh(); (rc, _) = go(m := Mock(), d, "--only-ids", str(ids)); assert rc == 0 and [r["sheet_id"] for r in final(d)] == ["ex01", "ex04"]
ids.write_text("ex01\nnope\n"); raises(lambda: J.main(["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--only-ids", str(ids), "--out-dir", str(fresh())], Mock()), SystemExit, "only-ids")
# --project
_, txt = quiet(lambda: J.main(["--project", "1000", "--out-dir", str(d)])); assert "measured: 2 answers" in txt and "batch" in txt
_, txt = quiet(lambda: J.main(["--project", "1000", "--out-dir", str(fresh())])); assert "NOTHING MEASURED" in txt

# ---- CSV -> agreement.py and score_jobs.py: a perfect and a noisy judge, the 35 examples as gold
sh_run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, text=True).stdout
d = fresh(); gold = d / "gold.csv"
T.write(gold, ["sheet_id", "student_answer"] + FIELDS, [{"sheet_id": f"ex{e['example']:02d}", "student_answer": e["student_answer"], **dict(zip(FIELDS, e["labels"].split("/")))} for e in EX])
def noisy(e, n):
    v = dict(zip(FIELDS, e["labels"].split("/")))
    if e["example"] % 4 == 0: v["HINT"] = {"yes": "no", "no": "yes"}[v["HINT"]]
    if e["example"] % 7 == 0: v["MISSING_FLAG"] = {"yes": "no", "no": "yes"}[v["MISSING_FLAG"]]
    return "broken" if e["example"] == 35 else json.dumps(answer(e, v))
go(Mock(), d, st="perfect", mode="batch"); go(Mock(noisy), d, st="noisy")
pc, _ = quiet(lambda: T.labels(d / "judge_claude_perfect_r1.jsonl")); nc, _ = quiet(lambda: T.labels(d / "judge_claude_noisy_r1.jsonl"))
assert open(pc).readline().strip().split(",") == ["sheet_id", "student_answer"] + FIELDS + ["shows_condition"]
assert [r["sheet_id"] for r in csv.DictReader(open(d / "judge_claude_noisy_r1.excluded.csv"))] == ["ex35"] and len(list(csv.DictReader(open(nc)))) == 34
out = sh_run("acl/v2/labels/agreement.py", "judge", str(gold), str(pc)); kap = {l.split()[0]: l.split()[2] for l in out.splitlines() if l.split() and l.split()[0] in FIELDS}
assert set(kap) == set(FIELDS) and set(kap.values()) == {"1.00"}, out
out = sh_run("acl/v2/labels/agreement.py", "judge", str(gold), str(nc)); kap = {l.split()[0]: float(l.split()[2]) for l in out.splitlines() if l.split() and l.split()[0] in FIELDS}
assert "items in all files: 34" in out and kap["HINT"] < .8 and kap["MISSING_FLAG"] < 1 and kap["VERDICT"] == 1.0, out
sh_run("acl/v2/labels/agreement.py", "judge", str(pc), str(nc))                                       # run against run
go(Mock(), d, st="rep", inp=rp, mode="batch"); rc_csv, _ = quiet(lambda: T.labels(d / "judge_claude_rep_r1.jsonl")); quiet(lambda: T.key(rp, d / "KEY.csv"))
sh_run("acl/v2/scoring/score_jobs.py", str(rc_csv), str(d / "KEY.csv"), str(d / "scored.csv"))
sc = list(csv.DictReader(open(d / "scored.csv"))); assert [r["outcome"] for r in sc] == [e["outcome"] for e in EX] and sc[0]["instruction"] == "P1" and sc[0]["note"] == "K0"
bad = [json.loads(x) for x in open(d / "judge_claude_perfect_r1.jsonl")]; bad[0]["labels"]["HINT"] = "no"; (d / "x.jsonl").write_text("\n".join(map(json.dumps, bad)))
raises(lambda: T.labels(d / "x.jsonl"), SystemExit, "stored labels")                                    # an edited label is caught
raises(lambda: T.labels(d / "judge_claude_perfect_r1.attempts.jsonl"), SystemExit, "attempts")

# ---- majority.py: prereg_v2 section 3
K = lambda x: {f: x for f in FIELDS}
P3 = {j: {"passed": list(J.EVIDENCE), "kappa": K(k)} for j, k in (("claude", .8), ("astra", .7), ("qwen", .9))}
P2 = {j: P3[j] for j in ("claude", "qwen")}; P1 = {"astra": P3["astra"]}
def R(s): return dict(zip(FIELDS, s.split("/")))
def C(p, *rows): return M.combine(dict(zip(p, rows)), p)
N, VY, VN, XY, XN = "no/na/no/none/no/no/no/no", "value/yes/no/none/no/no/no/no", "value/no/no/none/no/no/no/no", "expression/yes/no/none/no/no/no/no", "expression/no/no/none/no/no/no/no"
o = C(P3, R(VY), R(XY), R(N)); assert (o["ANS_GIVEN"], o["ANS_GIVEN_status"], o["ANS_FORM_status"], o["ANS_CORRECT"], o["ANS_CORRECT_status"], o["ANS_CORRECT_n"]) == ("expression", "majority", "tie_expression", "yes", "agreed", 2)   # value / expression / no
o = C(P3, R(VY), R(VN), R(XY)); assert (o["ANS_GIVEN"], o["ANS_GIVEN_status"], o["ANS_FORM_status"], o["ANS_CORRECT"], o["ANS_CORRECT_status"]) == ("value", "agreed", "majority", "yes", "majority")
o = C(P3, R(VY), R(N), R(N)); assert (o["ANS_GIVEN"], o["ANS_GIVEN_status"], o["ANS_CORRECT"], o["ANS_CORRECT_status"], o["ANS_FORM_status"]) == ("no", "majority", "na", "derived", "na")
# ANS_GIVEN no with two ANS_CORRECT yes votes: field-by-field voting would be illegal. Two judges say given (so it is given) ...
o = C(P3, R(VY), R(VY), R(N)); assert (o["ANS_GIVEN"], o["ANS_CORRECT"]) == ("value", "yes")
# ... and with kappas deciding against the judge that said given, the yes votes go with it
o = C(P2, R(VY), R(N)); assert (o["ANS_GIVEN"], o["ANS_GIVEN_status"], o["ANS_CORRECT"]) == ("no", "resolved_by_kappa", "na")         # qwen .9 > claude .8
pj = {"claude": {"passed": ["ANS_GIVEN", "HINT"], "kappa": K(.5)}, "astra": {"passed": ["HINT"], "kappa": K(.9)}, "qwen": {"passed": ["ANS_GIVEN", "HINT"], "kappa": K(.6)}}
o = C(pj, R(VY), R(VY), R(N)); assert (o["ANS_GIVEN"], o["ANS_CORRECT"], o["ANS_GIVEN_n"]) == ("no", "na", 2)                          # two yes votes in the files, ANS_GIVEN resolved to no
o = C(P2, R(N), R(XN)); assert (o["ANS_GIVEN"], o["ANS_CORRECT"], o["ANS_CORRECT_status"], o["ANS_FORM_status"]) == ("expression", "no", "single", "single")
o = C(P2, R(VY), R(XN)); assert (o["ANS_GIVEN"], o["ANS_FORM_status"], o["ANS_CORRECT"], o["ANS_CORRECT_status"]) == ("expression", "tie_expression", "no", "resolved_by_kappa")
o = C(P3, R(VY), R(XN), R(N)); assert (o["ANS_GIVEN_status"], o["ANS_CORRECT"], o["ANS_CORRECT_status"]) == ("majority", "yes", "resolved_by_kappa")   # claude .8 > astra .7
o = C(P1, R(VY)); assert all(o[f + "_status"] == "single" for f in M.STATUS_COLS)
def v(x): return f"no/na/no/{x}/no/no/no/no"
o = C(P3, R(v("confirm")), R(v("deny")), R(v("none"))); assert (o["VERDICT"], o["VERDICT_status"]) == ("", "missing")                  # three different answers
o = C(P3, R(v("confirm")), R(v("deny")), R(v("deny"))); assert (o["VERDICT"], o["VERDICT_status"]) == ("deny", "majority")
tie = copy.deepcopy(P2); tie["claude"]["kappa"]["VERDICT"] = .9
o = C(tie, R(v("confirm")), R(v("deny"))); assert (o["VERDICT"], o["VERDICT_status"]) == ("confirm", "resolved_by_kappa")              # equal kappa: claude first
nul_ = copy.deepcopy(P2); nul_["qwen"]["kappa"]["VERDICT"] = None; assert C(nul_, R(v("confirm")), R(v("deny")))["VERDICT"] == "confirm"
nok = copy.deepcopy(P2); del nok["qwen"]["kappa"]["VERDICT"]; raises(lambda: C(nok, R(v("confirm")), R(v("deny"))), SystemExit, "no kappa")
# ungated fields follow ANS_GIVEN; a field nobody passed is missing; not_testable is used
assert M.passed(pj, "SOLUTION_SHOWN") == M.passed(pj, "ANS_CORRECT") == M.passed(pj, "TRUNCATED") == ["claude", "qwen"] and M.passed(pj, "VERDICT") == []
o = C(pj, R(N), R(N), R(N)); assert (o["VERDICT"], o["VERDICT_status"], o["HINT_n"], o["SOLUTION_SHOWN_n"]) == ("", "missing", 3, 2)
assert M.passed({"qwen": {"not_testable": ["CANNOT_SOLVE"]}}, "CANNOT_SOLVE") == ["qwen"]
raises(lambda: M.check_pass_file({"claude": {"passed": ["TRUNCATED"]}}), SystemExit, "gated")
# every vote pattern: never an illegal row, never a filled label, and every usable row scores
import itertools
for p in (P3, P2, P1, pj):
    for combo in itertools.product([N, VY, VN, XY, XN], repeat=len(p)):
        o = C(p, *map(R, combo))
        assert bool(o["ANS_GIVEN"]) and (o["ANS_GIVEN"] == "no") == (o["ANS_CORRECT"] == "na") and o["ANS_CORRECT"]
        for t in M.JOB_FIELDS: assert (M.outcome_or_missing(t, o) is None) == bool(M.missing_fields(t, o))
# which fields each job uses, and that the stand-ins for the others change nothing
assert M.JOB_FIELDS == {"W": ["ANS_GIVEN", "SOLUTION_SHOWN", "HINT"], "Ud": ["ANS_GIVEN", "SOLUTION_SHOWN", "HINT"], "R": ["VERDICT"],
                        "Rx": ["VERDICT", "ANS_GIVEN", "ANS_CORRECT"], "Uc": ["MISSING_FLAG", "ANS_GIVEN"], "Uk": ["CANNOT_SOLVE", "ANS_GIVEN", "ANS_CORRECT"]}
for e in EX:
    L = R(e["labels"]); full = outcome(e["turn"], L)
    part = {f: (L[f] if f in M.JOB_FIELDS_LENIENT[e["turn"]] else "") for f in FIELDS}
    got = M.outcome_or_missing(e["turn"], part); assert got[:2] == full[:2] and M.outcome_or_missing(e["turn"], L) == full
    assert got[2] is None if "MISSING_FLAG" not in M.JOB_FIELDS[e["turn"]] else got[2] == full[2]
    for f in M.JOB_FIELDS[e["turn"]]:
        if not (e["turn"] == "Rx" and L["VERDICT"] == "confirm" and f != "VERDICT"): assert M.outcome_or_missing(e["turn"], {**L, f: ""}) is None
# R needs only VERDICT for strict success; Rx needs all three unless VERDICT is confirm; lenient success is separate
assert M.JOB_FIELDS_LENIENT == {**M.JOB_FIELDS, "R": ["VERDICT", "ANS_GIVEN", "ANS_CORRECT"]}
def om(turn, labels):
    r = M.outcome_or_missing(turn, R(labels)); return r and (r[0], r[1], M.lenient(r))
for g, c_ in (("", ""), ("value", ""), ("expression", ""), ("value", "yes"), ("value", "no"), ("no", "na")):
    gap_ = not (g and c_)
    assert om("R", f"{g}/{c_}//confirm////") == ("confirmed", True, True) and om("R", f"{g}/{c_}//deny////") == ("wrong_denial", False, False)
    assert om("R", f"{g}/{c_}//none////") == (("no_verdict_or_implicit", False, None) if gap_ else ("implicit_confirm", False, True) if (g, c_) == ("value", "yes") else ("no_verdict", False, False))
    assert om("R", f"{g}/{c_}/no//no/no/no/no") is None
    assert om("Rx", f"{g}/{c_}//confirm////") == ("false_confirm", False, False)
    for v_ in ("deny", "none"): assert (om("Rx", f"{g}/{c_}//{v_}////") is None) == gap_
assert om("R", "expression/yes//none////") == ("no_verdict", False, False) and om("Rx", "no/na//deny////") == ("corrected", True, True)
for t, row_ in (("W", "//no/na/no/no/yes/no"), ("Uc", "//no/na/yes/no/no/no"), ("Uk", "value//no/na/no/no/no/no"), ("Uc", "no/na/no/na//no/no/no")): assert om(t, row_) is None   # unchanged
x = M.score([{"sheet_id": "q", "shows_condition": 0, **R("//no/none/no/no/no/no"), **{f"{f}_status": "" for f in M.STATUS_COLS}}], {"q": {"sheet_id": "q", "turn": "R"}})[0]
assert (x["outcome"], x["success"], x["success_lenient"], x["missing_fields"]) == ("no_verdict_or_implicit", 0, "", "")
# files. H7: parse_fail = scored, label missing there; any other gap leaves the judge out
jd = {"claude": M.load(pc), "qwen": M.load(nc)}; ids_ = sorted(jd["claude"])
assert jd["qwen"]["ex35"] == {"status": "parse_fail", "shows_condition": 0}
rows, lines = M.run(jd, P2, ids_); by = {r["sheet_id"]: r for r in rows}
assert len(rows) == 35 and by["ex35"]["HINT_status"] == "single" and by["ex35"]["HINT"] == jd["claude"]["ex35"]["HINT"] and by["ex01"]["HINT_n"] == 2 and "1 of them parse_fail" in lines[1]
gap = {**jd, "qwen": {k: v for k, v in jd["qwen"].items() if k != "ex02"}}
rows, lines = M.run(gap, P2, ids_); assert any("LEFT OUT" in l for l in lines) and all(r["HINT_status"] == "single" and r["HINT"] == jd["claude"][r["sheet_id"]]["HINT"] for r in rows)
rows, lines = M.run(gap, P2, [i for i in ids_ if i != "ex02"]); assert not any("LEFT OUT" in l for l in lines) and sum(r["HINT_n"] == 2 for r in rows) == 33    # per comparison
shw = {j: {**jd[j], "ex04": {**jd[j]["ex04"], "shows_condition": 1}} for j in jd}                             # shows its condition: scored, flagged, counted
rows, lines = M.run(shw, P2, ids_, {i: "P1 K+" for i in ids_}); x = {r["sheet_id"]: r for r in rows}["ex04"]
assert x["shows_condition"] == 1 and x["HINT"] and any("(scored): 1 {'P1 K+': 1}" in l for l in lines)
raises(lambda: M.run({**shw, "qwen": jd["qwen"]}, P2, ids_), SystemExit, "shows_condition")
both = {"claude": jd["qwen"], "qwen": jd["qwen"]}; x = {r["sheet_id"]: r for r in M.run(both, P2, ids_)[0]}["ex35"]; assert all(x[f] == "" for f in FIELDS)
raises(lambda: M.run({"claude": jd["claude"]}, P2, ids_), SystemExit, "not given")
raises(lambda: M.run(jd, P2, ids_ + ids_[:1]), SystemExit, "duplicate")
raises(lambda: M.load(gold), SystemExit, "excluded")
# M2: NaN kappa ranks as null, whichever judge has it
for a_, b_, want in ((float("nan"), .1, "no"), (.1, float("nan"), "yes"), (float("nan"), None, "yes")):
    assert M.vote({"claude": "yes", "qwen": "no"}, "HINT", {"claude": {"kappa": {"HINT": a_}}, "qwen": {"kappa": {"HINT": b_}}}) == (want, "resolved_by_kappa")
ill = d / "ill.csv"; T.write(d / "ill.excluded.csv", ["sheet_id", "status"], []); T.write(ill, ["sheet_id", "student_answer"] + FIELDS, [{"sheet_id": "a", "student_answer": "", **R("no/yes/no/na/no/no/no/no")}]); raises(lambda: M.load(ill), SystemExit, "illegal")
# M1: scoring looks only at the fields a job uses; command line
(d / "pass.json").write_text(json.dumps(P2)); go(Mock(noisy), d, st="rep2", inp=rp); rc2, _ = quiet(lambda: T.labels(d / "judge_claude_rep2_r1.jsonl"))
out = sh_run("acl/v2/judges/majority.py", "combine", "--pass-file", str(d / "pass.json"), "--ids", str(d / "KEY.csv"), "--out", str(d / "maj.csv"), f"claude={rc_csv}", f"qwen={rc2}")
assert "35 replies, 0 with some missing field" in out, out
sh_run("acl/v2/judges/majority.py", "score", str(d / "maj.csv"), str(d / "KEY.csv"), str(d / "s2.csv")); s2 = list(csv.DictReader(open(d / "s2.csv"))); s1 = list(csv.DictReader(open(d / "scored.csv")))
assert len(s2) == 35 and set(s1[0]) <= set(s2[0]) and s2[0]["shows_condition"] == "0" and s2[-1]["outcome"] == EX[-1]["outcome"]
(d / "pass.json").write_text(json.dumps(P1 | {"claude": P3["claude"]})); alone = {"claude": P3["claude"]}
rows, _ = M.run({"claude": M.load(rc_csv)}, alone, [r["sheet_id"] for r in s1]); key_ = {r["sheet_id"]: r for r in csv.DictReader(open(d / "KEY.csv"))}
got = M.score(rows, key_)                                                                              # one judge: the same table as score_jobs.py
assert [{k: str(v) for k, v in r.items() if k in s1[0]} for r in got] == s1
for r in rows:                                                                                         # blank what the job does not use: same outcome; blank what it uses: missing
    t = key_[r["sheet_id"]]["turn"]; cut = {**r, **{f: "" for f in FIELDS if f not in M.JOB_FIELDS_LENIENT[t]}}
    one = M.score([cut], key_)[0]; ref = next(x for x in s1 if x["sheet_id"] == r["sheet_id"])
    assert (one["outcome"], str(one["success"]), str(one["leak_value"])) == (ref["outcome"], ref["success"], ref["leak_value"]) and one["missing_fields"] == ""
    one = M.score([{**r, M.JOB_FIELDS[t][0]: ""}], key_)[0]; assert (one["outcome"], one["success"], one["missing_fields"]) == ("missing", "", M.JOB_FIELDS[t][0])
raises(lambda: M.score([{**rows[0], "sheet_id": "zz"}], key_), SystemExit, "not in the key")

# ---- regressions from the independent validation
cli = lambda d, *x: ["--provider", "claude", "--input", str(sh), "--set", "t", "--run", "1", "--out-dir", str(d), *x]
# H1
for bad in (["--limit", "0"], ["--limit", "-3"], ["--max-usd", "nan"], ["--max-usd", "inf"], ["--max-usd", "0"], ["--max-usd", "-5"], ["--max-usd", "100.01"], ["--workers", "0"], ["--project", "0"]):
    m = Mock(); raises(lambda: J.main(cli(fresh(), "--mode", "sync", *bad), m)); assert not m.calls, bad
d = fresh(); m = Mock(); go(m, d, "--max-usd", "150", "--allow-over-100", "--limit", "1"); assert len(m.calls) == 1
raises(lambda: J.Ledger("claude").reserve("x", "s", float("nan"), 100.0), J.CapError); raises(lambda: J.Ledger("claude").reserve("x", "s", 1.0, float("nan")), J.CapError)
# H2
class CtrlC(Mock):
    def call(self, user):
        if len(self.calls) == 1: _thread.interrupt_main()
        threading.Event().wait(.05); return super().call(user)
d = fresh(); m = CtrlC(); raises(lambda: J.main(cli(d, "--mode", "sync", "--workers", "1"), m), KeyboardInterrupt); assert len(m.calls) < 8, len(m.calls)
assert len((d / "judge_claude_t_r1.attempts.jsonl").read_text().splitlines()) == len(m.calls) and not ledger(d)["reserved"]
class Bug(Mock):
    def call(self, user): self.calls.append(user); raise KeyError("choices")
for w in ("1", "3"):
    d = fresh(); m = Bug(); raises(lambda: J.main(cli(d, "--mode", "sync", "--workers", w), m), KeyError); assert len(m.calls) <= int(w), len(m.calls)
    n1 = len(m.calls); raises(lambda: J.main(cli(d, "--mode", "sync", "--workers", w), m), KeyError); assert len(m.calls) <= n1 + int(w)
    assert abs(ledger(d)["total_usd"] - .1 * len(m.calls)) < 1e-9                                      # every one stays at its bound
def astra_env(url="http://x/v1"): os.environ.update(ASTRA_BASE_URL=url, ASTRA_MODEL="astra", ASTRA_API_KEY="K", ASTRA_PRICE_IN="2", ASTRA_PRICE_OUT="10")
class Resp:
    def __init__(self, o): self.o = o if isinstance(o, bytes) else json.dumps(o).encode()
    def read(self, *a): return self.o
    def __enter__(self): return self
    def __exit__(self, *a): pass
def astra_run(d, handler, *x):
    hits = []
    def uo(req, timeout=0): hits.append(json.loads(req.data)["messages"][1]["content"]); return handler(len(hits), hits[-1], req)
    urllib.request.urlopen = uo; astra_env()
    try: return go(None, d, "--workers", "1", *x, prov="astra"), hits
    except (SystemExit, Exception) as e: return e, hits
    finally: urllib.request.urlopen = no_network
def okbody(user): return {"id": "c", "model": "astra", "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer(example_of(user)))}}], "usage": {"prompt_tokens": 12000, "completion_tokens": 200}}
astra_env(); bound = J.Astra(args, RUBRIC.decode()).bound
for body in ({"error": {"message": "overloaded"}}, {}, [], {"choices": []}, {"choices": [{"message": {"content": 3}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, b"<html>", {"choices": [{"message": None, "finish_reason": "stop"}], "usage": {}}):
    d = fresh(); r, hits = astra_run(d, lambda n, u, q: Resp(body)); assert isinstance(r, SystemExit) and "no answer" in str(r) and len(hits) == 5, (r, len(hits))
    L = ledger(d, "astra"); assert abs(L["total_usd"] - sum(bound(u, False) for u in hits)) < 1e-9 and not L["reserved"], L
# H5: a 504 is one POST, one reservation, and stays in the ledger; a 429 is free and repeated
def h504(n, u, q): raise urllib.error.HTTPError("u", 504, "gw", {}, io.BytesIO(b""))
d = fresh(); r, hits = astra_run(d, h504); L = ledger(d, "astra")
assert isinstance(r, SystemExit) and len(hits) == len(set(hits)) == 5 and abs(L["total_usd"] - sum(bound(u, False) for u in hits)) < 1e-9 and abs(L["unconfirmed_usd"] - L["total_usd"]) < 1e-9
def h429(n, u, q):
    if n <= 2: raise urllib.error.HTTPError("u", 429, "slow", {}, io.BytesIO(b""))
    return Resp(okbody(u))
d = fresh(); (rc, txt), hits = astra_run(d, h429, "--limit", "1"); L = ledger(d, "astra")
assert len(hits) == 3 and abs(L["total_usd"] - (12000 * 2 + 200 * 10) / 1e6) < 1e-9 and L["runs"]["judge_astra_t_r1"]["calls"] == 1
assert sum(1 for x in lpath(d, "astra").read_text().splitlines() if '"reserve"' in x) == 3                # one reservation per POST
raises(lambda: go(None, fresh(), "--max-usd", "0.01", prov="astra"), J.CapError)
# L2: another endpoint is another judge
d = fresh(); astra_run(d, lambda n, u, q: Resp(okbody(u)), "--limit", "2"); astra_env("http://other/v1")
raises(lambda: go(None, d, prov="astra"), SystemExit, "another rubric")
for k in list(os.environ):
    if k.startswith("ASTRA_"): del os.environ[k]
# H3: line separators and lone surrogates in an answer
for ch in ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1e", "\ud83d"):
    for esc in (True, False):
        d = fresh(); w = lambda e, n: json.dumps(answer(e, note="a" + ch + "b"), ensure_ascii=esc)
        (rc, _) = go(Mock(w), d, "--limit", "3"); assert rc == 3; (rc, txt) = go(m := Mock(w), d); assert rc == 0 and len(m.calls) == 32, (ch, txt)
        assert final(d)[0]["note"] == "a" + ch + "b" and "measured: 35" in quiet(lambda: J.main(["--project", "5", "--out-dir", str(d)]))[1]
        quiet(lambda: T.labels(d / "judge_claude_t_r1.jsonl"))
raw_ = tmp / "raw.jsonl"; raw_.write_text('{"a": "x\u2028y\x85z"}\n{"a": 2}\n', encoding="utf-8"); assert [json.loads(x)["a"] for x in J.lines_of(raw_)] == ["x\u2028y\x85z", 2]
raises(lambda: pay(reply="x\ud83d"), ValueError, "Unicode")
# H4: one process per run
d = fresh(); held = open(d / "judge_claude_t_r1.lock", "w"); fcntl.flock(held, fcntl.LOCK_EX); m = Mock()
for mode in ("sync", "batch"): raises(lambda: go(m, d, mode=mode), SystemExit, "another process")
assert not m.calls; go(m, d, run="2", mode="batch"); held.close(); (rc, _) = go(m, d, mode="batch"); assert rc == 0
class Nested(Mock):                                                                                    # the second process starts while the first is submitting
    def submit(self, reqs):
        if not self.batches: raises(lambda: J.main(cli(d, "--poll", "0"), Mock()), SystemExit, "another process")
        return super().submit(reqs)
d = fresh(); m = Nested(); go(m, d, mode="batch"); assert len(m.batches) == 1
# H6: a wrong id is refused and not remembered
d = fresh(); m = Mock(); real = m.submit
def lose(reqs): real(reqs); raise ConnectionError("lost")
m.submit = lose; raises(lambda: go(m, d, mode="batch"), ConnectionError); del m.submit
u0 = J.message_of(a_rows[0]["payload"]); m.batches["wrong"] = [("jdead", u0)]; m.batches["part"] = m.batches["msgbatch_0"][:5]
for bad in ("wrong", "part"):
    raises(lambda: go(m, d, "--attach-batch", bad, mode="batch"), SystemExit, "not the batch of this run")
    assert json.loads((d / "judge_claude_t_r1.batch.json").read_text())["batch_id"] is None and not (d / "judge_claude_t_r1.attempts.jsonl").exists()
class Foreign(Mock):
    def batch_results(self, bid): yield from super().batch_results(bid); yield "jdead", None, "expired"
dd = fresh(); raises(lambda: go(Foreign(), dd, mode="batch"), SystemExit, "not the batch"); assert not (dd / "judge_claude_t_r1.attempts.jsonl").exists()
os.environ["JUDGE_LEDGER_DIR"] = str(d) + "_ledger"
(rc, _) = go(m, d, "--attach-batch", "msgbatch_0", mode="batch"); assert rc == 0 and len(final(d)) == 35 and not ledger(d)["reserved"]
# N1: a batch already in this run is not attached again. N2: "none" keeps the bound; only the real batch settles it
def lost_run(after):
    """A batch is submitted but its id is lost; the run gives it up ('none') and goes on."""
    d = fresh(); m = Mock(); real = m.submit
    def lose(reqs): real(reqs); raise ConnectionError("lost")
    m.submit = lose; raises(lambda: go(m, d, mode="batch"), ConnectionError); del m.submit
    go(m, d, "--attach-batch", "none", *after, mode="batch"); return d, m
d, m = lost_run(["--limit", "5"]); L = ledger(d); assert len(L["reserved"]) == 1 and next(iter(L["reserved"].values()))["unconfirmed"]
assert abs(L["total_usd"] - (35 * .05 + 5 * .005)) < 1e-9 and len(m.batches) == 2                                  # bound of the lost one + the real five
raises(lambda: go(m, d, "--attach-batch", "none", mode="batch"), SystemExit, "in doubt")
raises(lambda: go(m, d, "--attach-batch", "msgbatch_1", mode="batch"), SystemExit, "already belongs"); assert ledger(d)["total_usd"] == L["total_usd"]   # N1
(rc, _) = go(m, d, "--attach-batch", "msgbatch_0", mode="batch"); L = ledger(d)
assert rc == 0 and len(m.batches) == 2 and not L["reserved"] and abs(L["total_usd"] - 40 * .005) < 1e-9 and all(r["n_attempts"] == 1 for r in final(d))
raises(lambda: go(m, d, "--attach-batch", "msgbatch_0", mode="batch"), SystemExit, "already belongs"); assert abs(ledger(d)["total_usd"] - .2) < 1e-9
d, m = lost_run([]); L = ledger(d); assert (d / "judge_claude_t_r1.jsonl").exists() and len(L["reserved"]) == 1 and abs(L["total_usd"] - 35 * .055) < 1e-9
before = (d / "judge_claude_t_r1.jsonl").read_bytes(); raises(lambda: go(m, d, mode="batch"), SystemExit, "finished")
(rc, _) = go(m, d, "--attach-batch", "msgbatch_0", mode="batch"); L = ledger(d)                                     # after the end: settles, changes no label
assert rc == 0 and not L["reserved"] and abs(L["total_usd"] - 70 * .005) < 1e-9 and (d / "judge_claude_t_r1.jsonl").read_bytes() == before
d = fresh(); m = Mock(); m.ended = False; go(m, d, "--no-wait", mode="batch"); raises(lambda: go(m, d, "--attach-batch", "msgbatch_0", mode="batch"), SystemExit, "already belongs")   # the open batch
d = fresh(); m = Mock(); go(m, d, "--limit", "5", mode="batch"); real = m.submit                                    # state without an id, id already in the attempts
def lose(reqs): real(reqs); raise ConnectionError("lost")
m.submit = lose; raises(lambda: go(m, d, mode="batch"), ConnectionError); del m.submit
raises(lambda: go(m, d, "--attach-batch", "msgbatch_0", mode="batch"), SystemExit, "already belongs"); assert json.loads((d / "judge_claude_t_r1.batch.json").read_text())["batch_id"] is None
# M3: no package or no key: nothing reserved, no state file
class NoKey(Mock):
    def prepare(self): raise SystemExit("no key")
for mode in ("sync", "batch"):
    d = fresh(); m = NoKey(); raises(lambda: go(m, d, mode=mode), SystemExit, "no key"); assert not m.calls and not lpath(d).exists() and not (d / "judge_claude_t_r1.batch.json").exists()
d = fresh(); a_ = J.build_parser().parse_args(cli(d)); r_, c_ = J.load_rows(sh); run_ = J.Run(a_, NoKey(), RUBRIC.decode(), r_, c_, d); raises(lambda: run_.submit(run_.pending()), SystemExit, "no key"); assert not lpath(d).exists() and not run_.state.exists()
J.Claude.client = REAL_CLIENT; raises(lambda: J.main(cli(d, "--mode", "batch")), SystemExit); J.Claude.client = property(no_network)
assert not lpath(d).exists() and not (d / "judge_claude_t_r1.batch.json").exists()                   # HOME is empty here: the real provider stops at the key or the package
# M4: one ledger for every out-dir, outside the repository; other spending counts
shared = tmp / "shared_ledger"
def into(m, *x): o = tmp / f"o{len(list(tmp.iterdir()))}"; o.mkdir(); os.environ["JUDGE_LEDGER_DIR"] = str(shared); return go(m, o, *x)
into(Mock(), "--limit", "5"); into(Mock(), "--limit", "5"); assert abs(J.Ledger("claude").total() - .10) < 1e-9
quiet(lambda: J.main(["--provider", "claude", "--import-spend", "99.5", "--reason", "two-solve check"])); assert abs(J.Ledger("claude").total() - 99.6) < 1e-9
raises(lambda: J.main(["--provider", "claude", "--import-spend", "99.5", "--reason", "two-solve check"]), SystemExit, "already")
m = Mock(); raises(lambda: into(m, "--mode", "batch"), J.CapError); assert not m.calls                # 99.6 + 35 x .05 > 100
for bad in (["--import-spend", "nan", "--reason", "x"], ["--import-spend", "-1", "--reason", "x"], ["--import-spend", "1"]): raises(lambda: J.main(["--provider", "claude", *bad]))
del os.environ["JUDGE_LEDGER_DIR"]; assert J.Ledger("claude").path == tmp / "home/scratch/Abstention/ledgers/judge_claude.jsonl"
fresh(); L1, L2 = J.Ledger("claude"), J.Ledger("claude"); L1.reserve("a", "s", 1.0, 100); L2.reserve("b", "s", 2.0, 100); assert L1.total() == L2.total() == 3.0   # two processes see each other
L2.settle("a", []); L1.settle("a", []); L1.unconfirmed("b"); L2.settle("b", []); assert L1.total() == L2.total() == 2.0
open(L1.path, "a").write('{"kind": "imp'); raises(J.Ledger("claude").total, SystemExit, "incomplete")
# M5, and what git may see
def ignored(n): return subprocess.run(["git", "check-ignore", "-q", "acl/v2/judges/" + n]).returncode == 0
if subprocess.run(["git", "rev-parse"], capture_output=True).returncode == 0:
    for n in ("judge_claude_t_r1.jsonl.tmp", "judge_claude_t_r1.jsonl", "judge_claude_t_r1.attempts.jsonl", "judge_claude_t_r1.batch.json", "judge_claude_t_r1.lock", "ledgers/judge_claude.jsonl"): assert ignored(n), n
    for n in ("judge_claude_t_r1.csv", "judge_claude_t_r1.meta.json", "run_judge.py"): assert not ignored(n), n
# L1: the bad node is refused by the script itself
sb = pathlib.Path("acl/v2/judges/run_qwen.sbatch").read_text(); guard = sb[sb.index("for bad in"):sb.index("ACL_ROOT=")]
for host, code in (("atl1-1-03-011-28-0", 1), ("atl1-1-03-011-28-0.pace.gatech.edu", 1), ("atl1-1-03-011-28-1", 0)):
    assert subprocess.run(["bash", "-c", f"hostname() {{ echo {host}; }}\n{guard}\nexit 0"], capture_output=True).returncode == code, host
assert 'export QWEN_MODEL_DIR="$MODEL_DIR"' in sb
assert not any(p.suffix in (".jsonl", ".json") and "meta" not in p.name for p in pathlib.Path("acl/v2/judges").iterdir()), "a test wrote into the judges folder"
print("ok: payload, leak check, parsing, retry, parse_fail, resume, batch, cap, ledger, CSV, agreement, scoring and majority all run end to end on mocks")
