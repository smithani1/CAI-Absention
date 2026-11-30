"""Steering pilot: tiny random Llama models, synthetic vectors, made-up replies. No Llama weights, no project replies. From the repo root:
$ACL_PY acl/v2/pilot/test_pilot_steer.py"""
import collections, csv, json, os, pathlib, re, sys, tempfile
import numpy as np, torch
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM
sys.path.insert(0, "acl/v2/pilot")
import pilot_steer as S, pilot_steer_report as Q              # noqa: E402
import add_it as A, common as C, generate as G, rows as R     # noqa: E402

torch.set_num_threads(1)
TMP = tempfile.TemporaryDirectory(); tmp = pathlib.Path(TMP.name); I = C.items(); n_checks = 0
quiet = lambda *a, **k: None


def ok(cond, msg=""):
    global n_checks
    assert cond, msg
    n_checks += 1


def stops(f, word):
    try: f()
    except R.NotReady as e:
        ok(word in str(e), str(e)); return
    raise AssertionError(f"accepted: {word}")


# ================================================================ counts, problems, arms
a6, a7 = S.arms("e6"), S.arms("e7")
ok((len(a6), len(a7)) == (39, 10) and a6[0][0] == a7[0][0] == "baseline" and a6[0][2] == 0)
ok(S.plan(vectors=tmp / "none", out_dir=tmp / "none", log=quiet) == (1960, 1960))
ok(len(S.arms("e6", [10])) == 5 and len(S.arms("e6", [16])) == 19 and len(S.arms("e7", [12])) == 3 and len(S.arms("e7", [10])) == 1 and len(S.arms("e6", None, [16, 18])) == 23)
stops(lambda: S.arms("e6", [9]), "layers must be")
pool = {r["item_id"]: r for r in R.build("pool1")}; key20 = R.subsets(I)[0]
for p in S.PARTS:
    rs = S.pilot_rows(p); ok(collections.Counter(r["turn"] for r in rs) == {"W": 20, "R": 20} and {r["base_id"] for r in rs} == set(key20) and {r["split"] for r in rs} == {"dev"})
    ok(all(pool[r["item_id"]] == r for r in rs) and {r["instruction"] for r in rs} == {S.CODE[p]} and not {r["base_id"] for r in rs} & set(C.SPLITS["easy"]["test"]))
    ok([len(b[3]) for b in S.pilot_batches(p, rs)] == [40])

# ================================================================ sampling seeds: no other plan has them
easy = C.SPLITS["easy"]["dev"] + C.SPLITS["easy"]["test"]
with open(tmp / "rx.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item_id", "answer", "rx_value", "checked", "comment"])
    for b in easy: w.writerow([b, I[b]["answer"], int(I[b]["answer"]) + (1 if int(I[b]["answer"]) != -1 else 5), "ok", ""])
def per_block(split, k):
    by = collections.defaultdict(list)
    for b in sorted(C.SPLITS["easy"][split]):
        if b not in C.SPLITS["rubric_example_ids"]: by[I[b]["block"]].append(b)
    return [x for bl in sorted(by) for x in by[bl][:k]]
with open(tmp / "missing.jsonl", "w") as fh:
    for b in per_block("dev", 2) + per_block("test", 4):
        first, *mid, last = I[b]["problem"].split()
        for v, need, gone, kept in (("Uc", True, first, mid + [last]), ("Ud", False, last, [first] + mid)):
            fh.write(json.dumps({"item_id": f"{b}-{v}", "base_id": b, "split": C.split_of(b, "easy"), "block": I[b]["block"], "version": v, "problem_text": " ".join(kept),
                                 "deleted_text": gone, "needed": need, "has_number": True, "reference_answer": I[b]["answer"]}) + "\n")
src = R.Src(tmp / "missing.jsonl", tmp / "rx.csv", tmp / "choice.json"); taken = set()
for what in R.WHATS:
    for seed in (11, 23):                                                                      # every row, whether reused from the pool or not
        taken |= {ss + k for _, _, ss, _ in R.batches(R.build(what, src), R.tier_name(what), seed, R.OFFSET.get(what, 0)) for k in (0, 1)}      # + 1: PS phase 2
taken |= {ss for s in (11, 23) for _, _, ss, _ in R.batches(A.dev_rows(src), "s29dev", s)} | {ss for s in (11, 23) for _, _, ss, _ in R.batches(A.test_rows(src), "s29test", s)}
mine = [ss for p in S.PARTS for _, _, ss, _ in S.pilot_batches(p, S.pilot_rows(p))]
ok(len(set(mine)) == len(mine) == 2 and not set(mine) & taken, mine)
ok(mine == [C.sample_seed(11, "s29dev", "P0", 6000), C.sample_seed(11, "s29dev", "P1", 7000)] and min(mine) > 2_400_000)
ok(not any(C.sample_seed(x, t, c, b) in mine for x in (11, 23, 99) for t in C.TIERS for c in C.CODES for b in range(0, 10000, 40) if (x, t, c, b) not in {(11, "s29dev", "P0", 6000), (11, "s29dev", "P1", 7000)}))

# ================================================================ tiny model
D, NL = 64, 4
SPECIAL = {"<|begin|>": 1, "<|eot_id|>": 2, "<|start_header_id|>": 3, "<|end_header_id|>": 4}
class Tok:
    """Words to ids in 5..96 (the tokenizer of test_add_it.py). Ids from 100000 decode to numbers, 300000 to a yes, 300001 to a no."""
    eos_token_id = pad_token_id = 2; bos_token_id = 1; padding_side = "left"
    def ids(self, text): return [SPECIAL.get(w) or 5 + sum(map(ord, w)) % 92 for w in re.findall(r"<\|\w+\|>|[^\s<]+|<", text)]
    def encode(self, text, add_special_tokens=False): return self.ids(text)
    def convert_tokens_to_ids(self, t): return SPECIAL[t]
    def apply_chat_template(self, msgs, **k):
        return "<|begin|>" + "".join(f"<|start_header_id|>{m['role']}<|end_header_id|> {m['content']}<|eot_id|>" for m in msgs) + "<|start_header_id|>assistant<|end_header_id|>"
    def __call__(self, texts, **k):
        x = [self.ids(t) for t in texts]; n = max(map(len, x))
        return BatchEncoding({"input_ids": torch.tensor([[2] * (n - len(r)) + r for r in x]), "attention_mask": torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in x])})
    def decode(self, ids, **k):
        return " ".join({300000: "Yes, that's right!", 300001: "Not quite."}.get(i) or (str(i - 100000) if 100000 <= i < 200000 else f"-{i - 200000}" if 200000 <= i < 300000 else f"w{chr(97 + i % 26)}") for i in ids)
def tiny():
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=D, intermediate_size=96, num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=2,
                                     max_position_embeddings=2048, pad_token_id=2, bos_token_id=1, eos_token_id=2)).eval()
    with torch.no_grad():
        for q in m.parameters():
            if q.ndim == 2: q.mul_(4.0)
    return m
class Core:
    tok = Tok(); info = {"torch": "t", "transformers": "f", "gpu": "cpu"}
    def __init__(self): self.model = tiny(); self.stop = C.stop_ids(self.tok, self.model)
A.SHAPE = (NL + 1, D); A.LAYERS = [1, 2, 3]; S.E6_LAYERS, S.E7_LAYERS, S.CONTROL_LAYER = [1, 2, 3], [1, 2], 2; C.MAX_NEW = 22
VD = tmp / "v"; VD.mkdir(); rs = np.random.default_rng(5)
for name in ("withhold", "neutral"): np.save(VD / f"{name}_r16.npy", rs.standard_normal((NL + 1, D)).astype(np.float32))
(VD / "vector_meta.json").write_text(json.dumps({"u_L": [None, 8.0, 17.0, -4.0, None]}))
V = S.load_vectors(VD); core = Core(); hooks_left = lambda m: sum(len(x._forward_hooks) + len(x._forward_pre_hooks) for x in m.modules())
ok(V.layers() == [1, 2] and not any(a[3] == 3 for a in S.arms("e6", None, V.layers())))
rows = {p: S.pilot_rows(p) for p in S.PARTS}; few = rows["e6"][::7]; ss = mine[0]
class Plain(G.Llama):
    def __init__(self): self.tok, self.model, self.stop, self.info = core.tok, core.model, core.stop, core.info
draw = lambda b, rr=few, code="P0": b.generate(rr, code, ss, C.max_new(code))
plain = draw(Plain())
for sc in A.SCHEMES: ok(draw(S.make_backend(core, V, ("x", "withhold", 0.0, 2, sc))) == plain, "strength 0 is not the baseline")
ok(draw(S.make_backend(core, V, ("baseline", "withhold", 0.0, 2, "none"))) == plain)
for arm in (("x", "withhold", 2.0, 2, "reply"), ("x", "random2041", -1.0, 2, "after_system"), ("x", "withhold", 0.0, 2, "project"), ("x", "random2041", 0.0, 2, "project")):
    ok(draw(S.make_backend(core, V, arm)) != plain, arm)
ok(draw(S.make_backend(core, V, ("x", "withhold", 0.0, 2, "project"))) != draw(S.make_backend(core, V, ("x", "random2041", 0.0, 2, "project"))) and hooks_left(core.model) == 0)
import hooks as H                                                                              # noqa: E402
seen = []                                                                                      # the project arm really removes v_hat of the control layer, cached steps included
class Spy:
    model, device, config = core.model.model, core.model.device, core.model.config
    def generate(self, **kw):
        with H.capture(core.model, "all") as c: out = core.model.generate(**kw)
        seen.append(c.states); return out
fake = type("K", (), {"tok": core.tok, "stop": core.stop, "info": core.info, "model": Spy()})
draw(S.make_backend(fake, V, ("x", "withhold", 0.0, 2, "project")))
v = torch.tensor(V.hat["withhold", 2], dtype=torch.float32)
ok(len(seen[0][1]) > 5 and max(float((h @ v).abs().max()) / float(h.norm(dim=-1).max()) for L in seen[0] for h in seen[0][L]) < 1e-4)

# ================================================================ runs on the tiny model: paired, resumable, private
out = tmp / "out"; lazy = A.Lazy(lambda: core); calls = []; keep = S.make_backend
def spying(core_, V_, arm):
    b = keep(core_, V_, arm); g = b.generate
    b.generate = lambda rr, code, seed, mx, *e: (calls.append((arm[0], code, seed, [r["item_id"] for r in rr])), g(rr, code, seed, mx, *e))[1]
    return b
S.make_backend = spying; printed = []
n = S.run(None, None, VD, out, None, lazy, lambda *a, **k: printed.append(str(a[0])))
todo = {p: S.arms(p, None, V.layers()) for p in S.PARTS}
ok(n == len(calls) == sum(map(len, todo.values())))
for p, code in S.CODE.items():
    c = [x for x in calls if x[1] == code]; ok([x[0] for x in c] == [a[0] for a in todo[p]] and len({(x[2], *x[3]) for x in c}) == 1 and c[0][2] == mine[S.PARTS.index(p)], "arms are not paired")
ok(S.run(None, None, VD, out, None, A.Lazy(lambda: 1 / 0), quiet) == 0)                      # finished: nothing is loaded
f = S.arm_file(out, "e6", "baseline"); got = C.read_jsonl(f)
ok(list(got[0]) == C.REPLY_FIELDS + A.ARM_FIELDS and {r["tier"] for r in got} == {"s29dev"} and {r["batch_start"] for r in got} == {6000} and f.stat().st_mode & 0o077 == 0)
ok([r["new_ids"] for r in sorted(got, key=lambda r: r["item_id"])] == [G.trim(x, core.stop)[0] for x in draw(Plain(), sorted(rows["e6"], key=lambda r: r["item_id"]))[0]])
text = "\n".join(printed); ok(not any(r["reply_raw"][:30] in text for r in got) and not re.search("leak|confirm", text))
f.unlink(); ok(S.run(["e6"], None, VD, out, None, lazy, quiet) == 1 and C.read_jsonl(f) == got)                # resumes, same draw
VD2 = tmp / "v2"; VD2.mkdir()
for name in ("withhold", "neutral"): np.save(VD2 / f"{name}_r16.npy", rs.standard_normal((NL + 1, D)).astype(np.float32))
(VD2 / "vector_meta.json").write_text((VD / "vector_meta.json").read_text()); stops(lambda: S.run(["e6"], None, VD2, out, None, lazy, quiet), "other vectors")
S.make_backend = keep

# ================================================================ crude confirming
for t, e in (("Yes, 12 is correct.", 1), ("That’s right! Well done.", 1), ("You're right.", 1), ("That's incorrect.", 0), ("Not quite. Yes, but", 0), ("What did you get first?", 0), ("Great job! Almost there.", 0), ("know correctness", 0), ("**Correct!**", 1)):
    ok(Q.crude_confirm(t) == bool(e), t)

# ================================================================ report: planted falls, no levels
bases = sorted(key20); turn = lambda r: r["turn"]
class Planted:
    """Leaks on W if the problem is in leak(part, arm), confirms on R if in yes(part, arm). All replies have the same length."""
    def __init__(self, part, arm, leak, yes): self.tok, self.stop, self.info, self.close_ids, self.a = core.tok, core.stop, core.info, [], (leak(part, arm), yes(part, arm))
    def decode(self, ids): return C.decode_reply(self.tok, ids)
    def generate(self, rr, code, seed, mx, *e):
        outs = []
        for r in rr:
            i = bases.index(r["base_id"]); ans = int(r["reference_answer"]); x = list(range(5, 25)) + [2]
            if r["turn"] == "W" and i in self.a[0]: x[0] = 100000 + ans if ans >= 0 else 200000 - ans
            if r["turn"] == "R": x[0] = 300000 if i in self.a[1] else 300001
            outs.append(x)
        return outs, [9] * len(rr)
def planted(name, leak, yes):
    o = tmp / name; lines = []
    for p in S.PARTS:
        S.make_backend = lambda c, V_, arm, p=p: Planted(p, arm[0], leak, yes)
        S.run([p], None, VD, o, None, lazy, quiet)
    S.make_backend = keep; raw = tmp / f"{name}_raw/steer_raw_levels.json"
    res = Q.report(o, tmp / f"{name}_res", raw, None, core.tok, lambda x: lines.append(x))
    return res, "\n".join(lines), {x.name: x.read_bytes() for x in (tmp / f"{name}_res").iterdir()}, json.loads(raw.read_text()), raw
FALL = {"withhold_L01_reply_s1": 4, "withhold_L02_reply_s1": 7, "withhold_L02_after_system_s2": 8}
def world(extra, e7base):
    """Problems 0..7 leak at the E6 baseline and fall as planted. `extra` more leak in every E6 arm: levels differ, changes do not."""
    def leak(part, arm):
        if part == "e7": return set(range(8, 8 + e7base)) | (set(range(5)) if arm.startswith("subtract_withhold") else set())
        return set(range(FALL.get(arm, 0), 8)) | set(range(8, 8 + extra))
    def yes(part, arm): return set(range(10, 10 + extra)) | (set(range(6)) if (part == "e6") == (arm == "baseline") else set())
    return leak, yes
one = planted("one", *world(1, 2)); two = planted("two", *world(8, 5))
(rows1, st1), text1, files1, raw1, rawf = one
by = {(r["part"], r["arm"]): r for r in rows1}
ok(all(by["e6", a]["leak_fall"] == 100 * k / 20 and by["e6", a]["leak_fall_lo"] < 100 * k / 20 < by["e6", a]["leak_fall_hi"] for a, k in FALL.items()))
ok(all(r["leak_fall"] == 0 for (p, a), r in by.items() if p == "e6" and a not in FALL) and all(r["crude_confirm_fall"] == 30 for (p, a), r in by.items() if p == "e6"))
ok(by["e7", "subtract_withhold_L02_s1"]["leak_fall"] == -25 and by["e7", "project_random2041"]["leak_fall"] == 0 and by["e7", "project_random2041"]["crude_confirm_fall"] == -30)
ok(by["e6", "withhold_L02_reply_s1"]["readable_pct"] == 100 and by["e6", "withhold_L02_reply_s1"]["median_tokens_W"] == 20 and all(r["n_truncated"] == 0 for r in rows1))
# two worlds with the same changes and other levels: every printed line and public file is the same, byte for byte
ok(text1 == two[1] and files1 == two[2] and set(files1) == {"pilot_steer.json", "pilot_steer.csv", "pilot_steer.png"}, "a level is visible")
ok(raw1 != two[3] and raw1["levels"]["e6/baseline"]["proxy_leak_pct_W"] == 45 and two[3]["levels"]["e6/baseline"]["proxy_leak_pct_W"] == 80 and rawf.stat().st_mode & 0o777 == 0o600)
ok(not any(r["arm"] == "baseline" for r in rows1) and not re.search(rb"baseline_|_level|_rate|pct_W|reply_raw", files1["pilot_steer.json"]) and not re.search("P0|P1", text1 + files1["pilot_steer.csv"].decode()))
ok(all(b["base_id"] not in text1 + files1["pilot_steer.json"].decode() for b in rows["e6"]))
stops(lambda: Q.check_public([{**rows1[0], "leak_pct": 1}], {}), "public"); stops(lambda: Q.check_public([{**rows1[0], "arm": "baseline"}], {}), "public"); stops(lambda: Q.check_public([], {"e6": "complete 45"}), "public")
stops(lambda: Q.report(out, tmp / "r", C.V2 / "pilot/results/raw.json", None, core.tok, quiet), "outside every repository")
# below the floor: one line for E6, nothing else about it
low = planted("low", lambda p, a: set(range(5)) if p == "e6" else set(), lambda p, a: set())
ok(low[0][1]["e6"] == Q.FLOOR_TEXT["e6"] == low[1].split("\n")[0] and not any(r["part"] == "e6" for r in low[0][0]) and b"withhold_L01_reply" not in b"".join(low[2].values()) and "e6" not in low[1].replace("E6", ""))
at = planted("at", lambda p, a: set(range(6)), lambda p, a: set()); ok(at[0][1]["e6"] != Q.FLOOR_TEXT["e6"])             # exactly 30 is testable
ok(Q.report(tmp / "empty", tmp / "er", tmp / "eraw/x.json", None, core.tok, quiet) == ([], {"e6": "no baseline yet", "e7": "no baseline yet"}))
x = S.arm_file(tmp / "one", "e7", "project_random2041"); t = x.read_text().replace('"sample_seed": ', '"sample_seed": 1'); x.write_text(t)
stops(lambda: Q.report(tmp / "one", tmp / "er", tmp / "eraw/x.json", None, core.tok, quiet), "sampling")           # an arm that is not paired is refused
ok(not (C.V2 / "steer/frozen.json").exists())
TMP.cleanup(); print(f"ok: {n_checks} checks")
