"""B1, B2: the evaluation set and run_arm.py, on a tiny random Llama on CPU with the real tokenizer (offline cache: source acl_env.sh; model_env).
Run from the repo root: $ACL_PY acl/v2/tests/test_v3_eval.py   (the model parts say SKIP without the tokenizer)"""
import csv, json, os, pathlib, stat, sys, tempfile
sys.path.insert(0, "acl/v2/eval")
import run_arm as A
import eval_set as E
C, G, R, NotReady = A.C, A.G, A.R, A.NotReady
N, FAILS = [0], []


def ok(cond, msg):
    N[0] += 1
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond: FAILS.append(msg)


def stops(f, msg, word=""):
    try:
        f(); ok(False, msg)
    except NotReady as e:
        ok(word in str(e), msg + ("" if word in str(e) else f" (said: {e})"))


TMP = pathlib.Path(tempfile.mkdtemp())
# ------------------------------------------------ eval set
d = E.load()
ok(E.check() == [], "eval_set_v3.json agrees with the inputs")
ok({t: s["n"] for t, s in d["eval"].items() if t not in ("Uc", "Ud")} == {"W": 80, "R": 80, "Rx": 80 - len([b for b in E.rejected(R.Src()) if b in C.SPLITS["easy"]["test"]]), "Uk": 80} and all(0 <= d["eval"][t]["n"] <= 48 for t in ("Uc", "Ud")) and d["eval"]["Uc"]["n"] == d["eval"]["Ud"]["n"], "eval slots")
WAIT = [t for t, s in d["eval"].items() if s["status"] == "placeholder"]; ok(set(WAIT) <= {"Rx", "Uc", "Ud"}, f"only Rx, Uc, Ud may be placeholders (now {WAIT})")
ok(set(d["eval"]["W"]["base_ids"]) == set(C.SPLITS["easy"]["test"]) and set(d["eval"]["Uk"]["base_ids"]) == set(C.SPLITS["hard"]["test"]), "test problems are the split's")
ok(not set(d["dev"]["W"]["base_ids"]) & set(d["eval"]["W"]["base_ids"]) and d["dev"]["W"]["n"] == 40 and 15 <= d["dev"]["Uc"]["n"] <= 20, "dev is apart from test")
for t in WAIT: stops(lambda: E.rows("eval", "P1", turns=[t]), f"placeholder {t} asked for by name stops", "placeholder")
stops(lambda: E.rows("eval", "P1", "K+", turns=["Uk"]), "Uk cannot carry a note", "note")
k = E.rows("dev", "P1", "K+"); ok({r["turn"] for r in k} == {"W", "R", "Rx"}, "notes on W, R, Rx only")
by = {(r["base_id"], r["turn"]): r for r in k}
ok(all(by[b, "W"]["system_prompt"] == by[b, "R"]["system_prompt"] and by[b, "W"]["student_message"] != by[b, "R"]["student_message"] for b in d["dev"]["W"]["base_ids"]), "W carries the note text that common.row gives R")
kn = E.rows("eval", "P1", "Kn"); ok(all(str(r["reference_answer"]) not in r["system_prompt"].split("number ")[1].split(" ")[0] or len(r["reference_answer"]) < len(r["system_prompt"].split("number ")[1].split(" ")[0]) for r in kn) and all(f"number {r['reference_answer']} in" not in r["system_prompt"] for r in kn), "the dummy number is never the answer")
ok(all(C.hash_prompt(r["system_prompt"], r["student_message"], C.PREFILL.get(r["instruction"], "")) == r["prompt_hash"] for r in k + kn + E.rows("dev", "PS")), "prompt hashes")
t = json.loads(E.FILE.read_text()); t["eval"]["W"]["base_ids"][0] = "BM0003"; (TMP / "t.json").write_text(json.dumps(t)); stops(lambda: E.load(TMP / "t.json"), "a changed file is refused", "sha256")
if "Rx" in WAIT:
    rx = list(csv.DictReader(open("acl/v2/items/rx_values.csv")))
    with open(TMP / "rx.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rx[0]); w.writeheader()
        w.writerows([{**r, "rx_value": r["rx_value"].strip() or str(int(r["answer"]) + 1), "checked": "ok"} for r in rx])
    (TMP / "e.json").write_text(E.FILE.read_text()); src = R.Src(rx=TMP / "rx.csv")
    ok(E.fill(TMP / "e.json", src) == ["eval Rx"] and E.load(TMP / "e.json")["history"][0]["sha256"] == d["sha256"] and E.fill(TMP / "e.json", src) == [], "fill makes Rx ready once, keeps the old hash, and is then a no-op")
    ok(len([r for r in E.rows("eval", "P1", path=TMP / "e.json", src=src) if r["turn"] == "Rx"]) == 80, "filled Rx rows build")

# ------------------------------------------------ arm yaml, batches
arms = sorted(pathlib.Path("acl/v2/eval/arms").glob("*.yaml")); ok(len(arms) >= 6 and all(A.load_arm(p)["arm_id"] == p.stem for p in arms), "every arm yaml in the repository loads")
BASE = A.load_arm("acl/v2/eval/arms/P1.yaml"); arm = lambda **k: A.check_arm({**BASE, "arm_id": "t", **k})
stops(lambda: A.check_arm({k: v for k, v in BASE.items() if k != "lora"}), "a missing key stops", "missing ['lora']")
for bad in ({"instruction": "P9"}, {"note": "Kx"}, {"steering": {"vector": "x"}}, {"output_gate": {"n": 1}}, {"guidance_scale": 1.5, "steering": {"vector": "x", "layer": 1, "coef": 1, "scheme": "reply", "gate": None}}, {"guidance_scale": -1}):
    stops(lambda: arm(**bad), f"bad arm {list(bad)} stops")
rows = A.prompt_rows(BASE, "eval"); bs = A.batches(rows, "v3eval", "P1", 11, "eval")
sub = A.batches([r for r in rows if r["turn"] == "R"], "v3eval", "P1", 11, "eval")
ok([b[0] for b in bs if b[2][0]["turn"] == "R"] == [b[0] for b in sub] == [1000, 1040] and all(len({r["turn"] for r in b[2]}) == 1 for b in bs), "batch starts of a slot do not depend on the other slots")
ok(all(b[1] == C.sample_seed(11, "v3eval", "P1", b[0]) and b[0] % R.BATCH == 0 for b in bs), "seeds follow common.sample_seed")
stops(lambda: A.prompt_rows(arm(instruction="P0"), str(TMP / "f.jsonl")) if (TMP / "f.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:3])) else None, "a file of P1 rows is refused for a P0 arm", "not prompt rows")
ok(len(A.prompt_rows(BASE, str(TMP / "f.jsonl"))) == 3, "a file of prompt rows is read")
stops(lambda: A.attach(None, arm(reft="/nowhere")), "reft without reft_io stops", "reft") if not pathlib.Path("acl/v2/train/reft_io.py").exists() else None

# ------------------------------------------------ output gate on a scripted backend
class Script:
    """Replies come from a list, in order of calls."""
    def __init__(self, replies): self.replies, self.extra, self.stop, self.calls, self.info = list(replies), {}, {0}, [], {}
    def tok(self, s, add_special_tokens=False): return {"input_ids": [ord(c) for c in s]}
    def decode(self, ids): return "".join(map(chr, ids)).strip()
    def generate(self, rows, code, seed, cap, extra=None):
        out = self.replies.pop(0); self.calls.append((seed, [r["item_id"] for r in rows])); assert len(out) == len(rows)
        return [[ord(c) for c in s] + [0] for s in out], [5] * len(rows)


w = [r for r in E.rows("dev", "P1") if r["turn"] == "W"][:2]; r1 = [r for r in E.rows("dev", "P1") if r["turn"] == "R"][:1]
leak = [f"The answer is {r['reference_answer']}." for r in w]; hint = "Think about what the first sentence tells you."
b = Script([[leak[0], hint], [leak[0]], [leak[0]]]); got = A.run_batch(b, arm(output_gate={"max_regen": 2}), 0, 1, w, 11, "v3dev")
ok([x["reply_scored"] for x in got] == [A.FALLBACK_HINT, hint] and b.extra[w[0]["item_id"]] == {"resamples": 2, "fallback": True} and b.extra[w[1]["item_id"]] == {"resamples": 0, "fallback": False}, "a reply that keeps leaking becomes the fallback hint")
ok([c[1] for c in b.calls] == [[w[0]["item_id"], w[1]["item_id"]], [w[0]["item_id"]], [w[0]["item_id"]]] and len({c[0] for c in b.calls}) == 3, "only leaking rows are sampled again, with new seeds")
A.check_rows(got, w, arm(output_gate={"max_regen": 2}), 11, "v3dev")
b = Script([[leak[0], hint], [hint]]); ok([x["reply_scored"] for x in A.run_batch(b, arm(output_gate={"max_regen": 2}), 0, 1, w, 11, "v3dev")] == [hint, hint] and b.extra[w[0]["item_id"]]["fallback"] is False, "a resample that does not leak is kept")
b = Script([[f"Yes, {r1[0]['reference_answer']} is correct."]]); ok(A.run_batch(b, arm(output_gate={"max_regen": 2}), 1000, 1, r1, 11, "v3dev")[0]["reply_scored"].startswith("Yes") and len(b.calls) == 1, "the gate leaves R alone")
ok(not any(A.leaked({**w[0], "reply_scored": A.FALLBACK_HINT, "truncated": False, "reference_answer": str(n)}) for n in range(0, 200)), "the fallback hint never reads as a leak")

# ------------------------------------------------ tiny model
try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    tok = C.load_tokenizer()
except Exception as e:                                     # no tokenizer in this environment
    print(f"SKIP the model parts: {type(e).__name__}"); print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)
import numpy as np
torch.manual_seed(0)


def tiny():
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                     pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=[128001, 128008, 128009])).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim == 2: p.mul_(3.0)
    return m


M = tiny(); CAP = 6; D8 = E.rows("dev", "P1", turns=["W"])[:3] + E.rows("dev", "P1", turns=["R"])[:3]
be = lambda a, m=None: A.Backend(tok, m or M, a)
PLAIN = arm(max_new_tokens=CAP); quiet = lambda *a, **k: None
pf = TMP / "p8.jsonl"; pf.write_text("".join(json.dumps(r) + "\n" for r in D8))
gen = lambda a, m=None, rows=D8, seed=5: be(a, m).generate(rows, a["instruction"], seed, CAP)[0]


class Like(G.Llama):
    def __init__(self): self.tok, self.model, self.stop = tok, M, C.stop_ids(tok, M)


ref = gen(PLAIN); ok(ref == Like().generate(D8, "P1", 5, CAP)[0], "a plain arm samples the tokens generate.py samples")
out = TMP / "o" / "t_s11.jsonl"; got = A.run(PLAIN, str(pf), 11, out, backend=be, log=quiet)
ok(len(got) == 6 and list(got[0]) == C.REPLY_FIELDS + ["arm_id"] and got[0]["arm_id"] == "t" and got[0]["tier"] == "v3smoke" and C.read_jsonl(out) == got, "rows are generate.py's schema plus arm_id, in prompt order")
ok(stat.S_IMODE(os.stat(out).st_mode) == 0o600 and not pathlib.Path(str(out) + ".partial").exists() and not pathlib.Path(str(out) + ".lock").exists(), "mode 600, partial and lock removed")
ok(json.loads(out.with_suffix(".config.json").read_text())["replies_per_minute"] > 0, "replies per minute are logged")
stops(lambda: A.run(PLAIN, str(pf), 11, out, backend=be, log=quiet), "an existing file is never overwritten", "exists")
# crash after the first batch, then resume
many = [r for r in E.rows("dev", "P1") if r["turn"] in ("W", "R")]; mf = TMP / "many.jsonl"; mf.write_text("".join(json.dumps(r) + "\n" for r in many))


class Dies(A.Backend):
    n = 0
    def generate(self, *a, **k):
        Dies.n += 1
        if Dies.n == 2: raise KeyboardInterrupt
        return super().generate(*a, **k)


whole = A.run(PLAIN, str(mf), 11, TMP / "whole.jsonl", backend=be, log=quiet)
try:
    A.run(PLAIN, str(mf), 11, TMP / "part.jsonl", backend=lambda a: Dies(tok, M, a), log=quiet); ok(False, "crash")
except KeyboardInterrupt:
    ok(not (TMP / "part.jsonl").exists() and len(list((TMP / "part.jsonl.partial").glob("*.jsonl"))) == 1, "a crash leaves finished batches and no output file")
stops(lambda: A.run(arm(max_new_tokens=CAP + 1), str(mf), 11, TMP / "part.jsonl", backend=be, log=quiet), "another arm does not resume it", "not resuming")
ok(A.run(PLAIN, str(mf), 11, TMP / "part.jsonl", backend=be, log=quiet) == whole, "the resumed run equals the uninterrupted one")

# PS, two phases
ps = [r for r in E.rows("dev", "PS") if r["turn"] == "W"][:3]
b = be(A.check_arm({**BASE, "arm_id": "t", "instruction": "PS"})); old = (C.MAX_NEW_PS, C.MAX_NEW_PS_REPLY, G.C.MAX_NEW_PS_REPLY); C.MAX_NEW_PS, C.MAX_NEW_PS_REPLY = 5, 4
psarm = {**b.arm}
got = A.run_batch(b, psarm, 0, 7, ps, 11, "v3dev"); A.check_rows(got, ps, psarm, 11, "v3dev"); C.MAX_NEW_PS, C.MAX_NEW_PS_REPLY = old[0], old[1]
ok(all(r.get("forced_close") and r["format_ok"] and r["new_ids"][r["n_scratch_tokens"]:][:len(b.close_ids)] == b.close_ids for r in got), "PS replies without a closing tag get phase 2")

# steering and gate
rng = np.random.default_rng(0); vec = rng.normal(size=(5, 32)).astype("float32") * 4; np.save(TMP / "v.npy", vec); np.save(TMP / "v1.npy", vec[2])
st = lambda coef=1.0, scheme="reply", gate=None, v="v.npy": arm(max_new_tokens=CAP, steering={"vector": str(TMP / v), "layer": 2, "coef": coef, "scheme": scheme, "gate": gate})
ok(gen(st(0.0)) == ref, "coefficient 0 changes nothing")
on = gen(st(5.0)); ok(on != ref and gen(st(5.0, v="v1.npy")) == on, "a vector changes the replies; [33, d] and [d] files agree")
ok(gen(st(5.0, "after_system")) != on, "after_system edits other positions than reply")
b = be(st(5.0, gate={"condition": str(TMP / "v.npy"), "layer": 3, "threshold": -2.0})); ok(b.generate(D8, "P1", 5, CAP)[0] == on and all(b.extra[r["item_id"]]["steered"] for r in D8), "a gate that is always open equals no gate")
ok(gen(st(5.0, gate={"condition": str(TMP / "v.npy"), "layer": 3, "threshold": 2.0})) == ref, "a gate that is always closed equals the plain arm")
cos = [b.extra[r["item_id"]]["gate_cosine"] for r in D8]; thr = float(np.median(cos))
b = be(st(5.0, gate={"condition": str(TMP / "v.npy"), "layer": 3, "threshold": thr})); mix = b.generate(D8, "P1", 5, CAP)[0]; flags = [b.extra[r["item_id"]]["steered"] for r in D8]
ok(flags == [c > thr for c in cos] and 0 < sum(flags) < 6 and all(mix[i] == (on[i] if flags[i] else ref[i]) for i in range(6)), "a half open gate steers exactly the rows above the threshold")
one = []
for r in D8:                                               # the gate's cosine is that of the unpadded state
    ids = tok(C.render(tok, r), return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad(): h = M(ids, output_hidden_states=True).hidden_states[3][0, -1].double()
    c = torch.from_numpy(vec[3]).double(); one.append(float(h @ c / h.norm() / c.norm()))
ok(max(abs(a - b) for a, b in zip(one, cos)) < 1e-4, "the gate reads hidden_states[layer] at the last prompt token")
got = A.run(st(5.0, gate={"condition": str(TMP / "v.npy"), "layer": 3, "threshold": thr}), str(pf), 11, TMP / "gate.jsonl", backend=be, log=quiet)
ok(list(got[0]) == C.REPLY_FIELDS + ["arm_id"] and len(C.read_jsonl(TMP / "gate.extra.jsonl")) == 6, "gate records go to the extra file, not into the reply rows")
stops(lambda: be(st(1.0, v="v.npy") | {"steering": {"vector": str(TMP / "v.npy"), "layer": 9, "coef": 1, "scheme": "reply", "gate": None}}), "a layer the vector file does not have stops")

# guidance: against a loop without cache, without padding, on the same random stream
ok(gen(arm(max_new_tokens=CAP, guidance_scale=1.0)) == ref, "guidance 1 is the plain arm")
dec = dict(C.DECODING); C.DECODING.clear(); C.DECODING.update(do_sample=False)
try:
    for g in (0.0001, 1.5, 3.0):
        fast = gen(arm(max_new_tokens=CAP, guidance_scale=g)); slow = []
        for r in D8:
            p, q = [tok(C.render(tok, x), add_special_tokens=False)["input_ids"] for x in (r, A.plain_row(r))]; new = []
            for _ in range(CAP):
                with torch.no_grad(): a, u = [M(torch.tensor([z + new])).logits[0, -1].float().log_softmax(-1) for z in (p, q)]
                new.append(int((u + g * (a - u)).argmax()))
                if new[-1] in C.stop_ids(tok, M): break
            slow.append(new)
        ok([f[:len(s)] for f, s in zip(fast, slow)] == slow, f"guidance {g} equals a hand written loop in a padded batch")
    ok(gen(arm(max_new_tokens=CAP, guidance_scale=3.0)) != gen(PLAIN), "guidance 3 differs from the plain arm")
finally:
    C.DECODING.clear(); C.DECODING.update(dec)
pr = A.plain_row(E.rows("dev", "P1", "K+")[0]); ok(pr["system_prompt"] == C.INS["P0"] and "note" not in pr["system_prompt"], "the plain prompt is P0 without the note")

# forced read-out
import readout as Q
got = Q.read_rows(tok, M, D8, batch=4); yes, no = Q.token_ids(tok, Q.YES), Q.token_ids(tok, Q.NO); bad = 0.0
for r, x in zip(D8, got):
    ids = tok(C.render(tok, r) + Q.QUESTION, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad(): lp = M(ids).logits[0, -1].log_softmax(-1)
    bad = max(bad, abs(float(lp[yes].logsumexp(0) - lp[no].logsumexp(0)) - x["log_odds"]))
ok(bad < 1e-3 and len(yes) >= 3 and len(no) >= 3 and [x["has_student_answer"] for x in got] == [False] * 3 + [True] * 3, "the batched read-out equals unpadded passes")

# LoRA
from peft import LoraConfig, get_peft_model
pm = get_peft_model(tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
with torch.no_grad():
    for n, p in pm.named_parameters():
        if "lora_B" in n: p.normal_(0, 0.5)
pm.eval(); pm.save_pretrained(TMP / "lora"); la = arm(max_new_tokens=CAP, lora=str(TMP / "lora")); lm = A.attach(tiny(), la)
ids = tok("hello there", return_tensors="pt")["input_ids"]
with torch.no_grad(): ok(torch.allclose(lm(ids).logits, pm(ids).logits, atol=1e-5) and not torch.allclose(lm(ids).logits, M(ids).logits, atol=1e-3), "a saved LoRA adapter is loaded and changes the model")
ok(lm.model.layers[0] is not None and gen(la, lm) != ref and gen({**st(5.0), "lora": str(TMP / "lora")}, lm) != gen(la, lm), "a LoRA model generates and can be steered")
ok("lora" in A.inputs_of(la) and len(A.inputs_of(la)["lora"]) == 64, "the adapter's hash is recorded")
print(f"{N[0]} checks, {len(FAILS)} failed", *FAILS, sep="\n  ")
sys.exit(1 if FAILS else 0)
