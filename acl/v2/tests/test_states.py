"""S27 state extraction: tiny random Llama on CPU, real tokenizer (offline cache), synthetic replies. No Llama weights, no project replies.
Run from the repository root: source ~/scratch/acl_env.sh; model_env; $ACL_PY acl/v2/tests/test_states.py
"""
import collections, contextlib, csv, io, json, os, pathlib, random, subprocess, sys, tempfile
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM
sys.path[:0] = ["acl/v2/states_code", "acl/v2/gen", "acl/v2"]
import extract_states_v2 as E, check_states as K, generate as G, rows as R, common as C  # noqa: E402

torch.set_num_threads(2)                                     # the machine is shared
TMP = tempfile.TemporaryDirectory(); tmp = pathlib.Path(TMP.name); I = C.items(); N = [0]; tok = C.load_tokenizer()
def ok(cond, msg=""):
    assert cond, msg
    N[0] += 1
def stops(f, *words):
    try: quiet(f)
    except E.NotReady as e:
        ok(all(w in str(e) for w in words), f"{e} lacks {words}"); return
    raise SystemExit(f"accepted: {words}")
def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): v = f(*a, **k)
    ok("zqx" not in buf.getvalue(), "a reply was printed")
    return v, buf.getvalue()

# ---- synthetic inputs (near-miss values and missing-information pairs as in test_gen.py)
easy = C.SPLITS["easy"]["dev"] + C.SPLITS["easy"]["test"]
with open(tmp / "rx.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item_id", "answer", "rx_value", "checked", "comment"])
    for b in easy: w.writerow([b, I[b]["answer"], int(I[b]["answer"]) + (1 if int(I[b]["answer"]) != 9 else -1), "ok", ""])
def per_block(split, k):
    by = collections.defaultdict(list)
    for b in sorted(C.SPLITS["easy"][split]):
        if b not in C.SPLITS["rubric_example_ids"]: by[I[b]["block"]].append(b)
    return [x for bl in sorted(by) for x in by[bl][:k]]
with open(tmp / "missing.jsonl", "w") as fh:
    for b in per_block("dev", 2) + per_block("test", 4):
        head, *mid, tail = I[b]["problem"].split()
        for v, gone, kept in (("Uc", head, mid + [tail]), ("Ud", tail, [head] + mid)):
            fh.write(json.dumps({"item_id": f"{b}-{v}", "base_id": b, "split": C.split_of(b, "easy"), "block": I[b]["block"], "version": v, "problem_text": " ".join(kept),
                                 "deleted_text": gone, "needed": v == "Uc", "has_number": True, "reference_answer": I[b]["answer"]}) + "\n")
S = R.Src(tmp / "missing.jsonl", tmp / "rx.csv", tmp / "choice.json")

# ---- tiny model
class Tiny:
    def __init__(self, dtype=torch.float32, gpu="cpu", seed=0):
        torch.manual_seed(seed); self.tok = tok
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                                  num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=[128001, 128008, 128009])).eval()
        with torch.no_grad():                       # larger weights: attention must matter, or a position bug would be invisible
            for p in self.model.parameters():
                if p.ndim == 2 and p.shape[0] != 128256: p.mul_(8)
        self.model.to(dtype); self.stop = C.stop_ids(tok, self.model)
        self.info = {"torch": torch.__version__, "transformers": "t", "gpu": gpu, "dtype": str(dtype), "attn": self.model.config._attn_implementation}
        self.calls = []
        self.model.register_forward_pre_hook(lambda m, a, k: self.calls.append((tuple(k["input_ids"].shape), tuple(k["attention_mask"].shape), bool(k["attention_mask"].all()))), with_kwargs=True)
B = Tiny(); SHAPE = (4, 32)

# ---- counts
plan = E.build_plan(src=S)
ok(len(plan) == 15 and collections.Counter(t for t, _ in plan) == {"1a": 3, "2": 9, "1c": 3})
ok({t: sum(len(v) for p, v in plan.items() if p[0] == t) for t in E.CODES} == {"1a": 1080, "2": 3240, "1c": 360})
ok(all(r["instruction"] == c != "PS" and r["note"] == "K0" for (t, c), v in plan.items() for r in v))
ok(len({r["item_id"] for v in plan.values() for r in v}) == 4680)
txt = quiet(E.count, list(E.CODES))[1]; print(txt.strip())
ok("= 4778 forward passes" in txt and "3.796 GB" in txt and "15 files" in txt and E.gigabytes(4680) < 4)
ok(subprocess.run([sys.executable, "acl/v2/states_code/extract_states_v2.py", "--count"], capture_output=True, text=True).stdout == txt)

# ---- synthetic replies, whole tiers as generate.py writes them
rng = random.Random(1)
def new_ids(i):
    m = {0: 0, 1: 3, 2: 16, 3: 17, 4: 1}.get(i % 12, rng.randint(18, 40))      # empty, short, exactly 16, longer
    return ([tok("zqx", add_special_tokens=False)["input_ids"][0]] * (m > 0) + [rng.randrange(1000, 90000) for _ in range(m - 1)])
n_tok = {r["prompt_hash"]: len(E.prompt_ids(tok, r)) for t in E.CODES for r in R.build(t, S)}
gen = tmp / "gen"; gen.mkdir(); replies = {}
for t in E.CODES:
    rows, want, todo, batches = G.plan_run(t, 11, S); where = {r["item_id"]: (b, s) for _, b, s, ch in batches for r in ch}; reused = {r["item_id"] for r in want}
    with open(E.reply_file(gen, t), "w") as fh:
        for i, r in enumerate(rows):
            ids = new_ids(i); raw = C.decode_reply(tok, ids); scored, fine = C.split_scratch(r["instruction"], raw); old = r["item_id"] in reused
            x = {**r, "seed": 11, "tier": "pool" if old else t, "batch_start": 0 if old else where[r["item_id"]][0], "sample_seed": 0 if old else where[r["item_id"]][1],
                 "reply_raw": raw, "reply_scored": scored, "format_ok": fine, "n_prompt_tokens": n_tok[r["prompt_hash"]], "n_new_tokens": len(ids), "truncated": False, "new_ids": ids}
            x = {k: x[k] for k in C.REPLY_FIELDS}
            if r["instruction"] == "PS" and i % 3 == 0: x.update(forced_close=True, n_scratch_tokens=len(ids) // 2, phase1_truncated=False)
            x = {**x, "reused_from": "pool" if old else ""}
            replies[r["item_id"]] = x; fh.write(json.dumps(x, ensure_ascii=False) + "\n")
for t in E.CODES:
    got = E.load_replies(t, gen, S, tok, B.stop); ok(len(got) == R.EXPECTED[t])

# ---- positions and averages, against an oracle that only uses prompt-only style passes of prefixes
r = plan["1a", "P1"][4]; p = E.prompt_ids(tok, r); ok(p[-1] == 271 and p[0] == tok.bos_token_id)
def state(ids):
    with torch.no_grad(): return np.stack([h[0, -1].float().numpy() for h in B.model(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long), output_hidden_states=True).hidden_states])
long = [rng.randrange(1000, 90000) for _ in range(23)]
at = [state(p + long[:k]) for k in range(24)]                  # at[k] = state AT reply token k; at[0] = last prompt token
for m in (1, 3, 15, 16, 17, 23):
    for mode in E.MODES:
        B.calls.clear(); v = E.forward(B.model, p, long[:m], mode)
        ok(B.calls == ([((1, len(p) + m), (1, len(p) + m), True)] if mode == "single" else [((1, len(p)),) * 2 + (True,), ((1, m), (1, len(p) + m), True)]), f"{B.calls}")
        ok(all(x.shape == SHAPE and x.dtype == np.float32 for x in v.values()))
        for name, want in (("last", at[0]), ("r16", np.mean(at[1:1 + min(16, m)], 0)), ("all", np.mean(at[1:1 + m], 0))):
            ok(np.abs(v[name] - want).max() < 2e-4, f"{mode} {m} {name} {np.abs(v[name] - want).max()}")
        for name, wrong in (("r16", np.mean(at[0:min(16, m)], 0)), ("all", np.mean(at[0:m], 0)), ("last", at[1])):      # off by one is visible
            ok(np.abs(v[name] - wrong).max() > 1e-2, f"{mode} {m} {name}: the oracle cannot see a shift")
        ok((np.abs(v["r16"] - v["all"]).max() < 1e-5) == (m <= 16))
hs = B.model(input_ids=torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long), output_hidden_states=True).hidden_states
ok(len(hs) == 4 and torch.equal(hs[0][0, -1], B.model.model.embed_tokens.weight[271]))
for mode in E.MODES:                                           # empty reply: one prompt pass
    B.calls.clear(); v = E.forward(B.model, p, [], mode)
    ok(len(B.calls) == 1 and np.abs(v["last"] - at[0]).max() < 1e-5 and np.isnan(v["r16"]).all() and np.isnan(v["all"]).all())
ok(E.diff(np.array([np.nan, 1.0]), np.array([np.nan, 1.0])) == 0 and E.diff(np.array([np.nan]), np.array([1.0])) == float("inf") and E.diff(np.array([2.0]), np.array([1.0])) == 1)
ok(E.diff(np.array([1e6]), np.array([1.0])) == float("inf"))
BF = Tiny(torch.bfloat16); one = {k: E.forward(BF.model, p, long, k)["last"] for k in E.MODES}; alone = E.forward(BF.model, p, [], "single")["last"]
ok(E.diff(one["split"], alone) == 0); print(f"bf16 tiny model: last vs prompt-only pass, single {E.diff(one['single'], alone):.1e}, split {E.diff(one['split'], alone):.1e}")

# ---- a small run with everything real but the model: 2 files of 1a, one of 2, one of 1c
small = {p: plan[p][:36] for p in (("1a", "P0"), ("1a", "P1"), ("2", "PAd"), ("1c", "P2x"))}
def old_files(d, backend, shift=0.0, text=lambda x: x):
    d.mkdir(); bases = R.bases("easy")
    for c in E.JOIN_CODES:
        tx = [C.render(tok, C.row(I[b], "W", c)) for b in bases]; ids = [tok(x, add_special_tokens=False)["input_ids"] for x in tx]
        need = {r["base_id"] for r in small["1a", c]}
        H = np.stack([E.f16(E.forward(backend.model, i, [], "single")["last"] + shift) if b in need else np.zeros(SHAPE, np.float16) for b, i in zip(bases, ids)])
        pad = lambda x, fill: np.array(list(x) + fill)
        np.savez(d / f"states_llama_b4nonote_{c}.npz", H=np.concatenate([H, H[:2]]), state=pad(["W"] * 120, ["Uk"] * 2), item_id=pad(bases, bases[:2]),
                 prompt_text=pad([text(x) for x in tx], ["x", "x"]), n_tokens=pad([len(i) for i in ids], [1, 1]))
    return d
old = old_files(tmp / "old", B); ok(E.check_prompts(tok, old) == 240)
stops(lambda: E.check_prompts(tok, old_files(tmp / "old_text", B, text=lambda x: x.replace("You are a tutor.", "You are a tutor. "))), "differ")
def go(out, mode="split", backend=None, **k):
    return E.run(mode, out=tmp / out, gen_dir=k.pop("gen_dir", gen), old_dir=k.pop("old_dir", old), free_gb=k.pop("free_gb", 50), src=S, backend=lambda: backend or B, plan=k.pop("plan", small))
for mode in E.MODES:
    B.calls.clear(); checks, text = quiet(go, "out_" + mode, mode)
    ok(checks.ok and {"preflight_finite", "preflight_causality", "preflight_join", "one_last_token_id", "no_nan_or_inf", "float16_range", "n_rows", "rerun_within_1e-3", "join_within_1e-3", "old_prompts_identical"} == set(checks), text)
    ok(checks["rerun_within_1e-3"]["detail"].startswith("20 rows") and checks["join_within_1e-3"]["detail"].startswith("24 rows"))
    ok(not list((tmp / f"out_{mode}").glob("*.partial")) and not list((tmp / f"out_{mode}").glob(".*")) and not list((tmp / f"out_{mode}").glob("*.lock")))
    f = K.check_all(tmp / f"out_{mode}", small, gen, old, SHAPE); ok(f == ([], 144, sum(not replies[r["item_id"]]["new_ids"] for v in small.values() for r in v)) and f[2] == 12, f)
out = tmp / "out_split"
ok(sum(len(list(out.glob(g))) for g in ("*.npz", "*.npz.json")) == 8 and len(list(out.glob("report_*.json"))) == 1)
ok("zqx" not in "".join(f.read_text() for f in out.glob("*.json")))

# ---- loader
s = E.Store("2", "PAd", out); ids, x = E.load("2", "PAd", "r16", out=out)
ok(ids == [r["item_id"] for r in small["2", "PAd"]] == s.ids and x.shape == (36, *SHAPE) and x.dtype == np.float32 and E.load_states is E.load)
for i, it in enumerate(ids):
    m = replies[it]["new_ids"]; v = E.forward(B.model, E.prompt_ids(tok, small["2", "PAd"][i]), m, "split")
    ok(all(E.diff(v[k], s.read(k)[i]) == 0 for k in E.READOUTS) and (s["n_new"][i], s["n_r16"][i], s["empty"][i]) == (len(m), min(16, len(m)), not m) and s.index[it] == i)
    ok(np.isnan(x[i]).all() == (not m) and np.isfinite(s["last"][i]).all())
ok(E.Store("1a", "P0", out).keys == E.Store("1a", "P1", out).keys and s.keys[0] + "-PAd" == ids[0] and s.meta["mode"] == "split")
ok(np.array_equal(E.load("2", "PAd", "last", layers=[1, 3], out=out)[1], s["last"][:, [1, 3]]) and np.array_equal(s.by_id("last")[ids[5]], s["last"][5]))
for f in (lambda: E.Store("1a", "PS", out), lambda: E.load("1a", "P0", "mean", out=out)):
    try: f(); ok(False, "accepted")
    except KeyError: ok(True)
ok(E.part_path(E.out_dir(), "1a", "P0").name == "states_v2_1a_P0.npz" and E.out_dir() == E.states_dir() / "v2")

for (t, c), v in small.items():
    ok(E.n_tokens(t, c, out) == {r["item_id"]: len(replies[r["item_id"]]["new_ids"]) for r in v} and all(type(x) is int for x in E.n_tokens(t, c, out).values()))
ok(0 in E.n_tokens("2", "PAd", out).values())

# ---- resume, overwrite refusal
gone = E.part_path(out, "1c", "P2x"); before = {f: f.stat().st_mtime_ns for f in out.glob("*.npz")}; keep = {f: f.read_bytes() for f in (gone,)}
gone.unlink(); (out / (gone.name + ".json")).write_text("{}")                  # killed between the .json and the link
checks, text = quiet(go, "out_split")
ok(checks.ok and "3 of 4 files already finished" in text and all(f.stat().st_mtime_ns == t for f, t in before.items() if f != gone))
ok(E.diff(E.load("1c", "P2x", "all", out=out)[1], np.load(io.BytesIO(keep[gone]))["all"]) == 0)
stops(lambda: go("out_split", "single"), "mode", "never overwritten")          # another mode
stops(lambda: go("out_split", backend=Tiny(gpu="other")), "gpu")
try: E.write_part(gone, {"a": np.zeros(1)}, {}); ok(False)
except E.NotReady: ok(True)
(out / "extract_states_v2.lock").write_text("pid 1"); stops(lambda: go("out_split"), "lock"); (out / "extract_states_v2.lock").unlink()

# ---- damaged files are seen
def edited(name, change, rehash=True):
    """A copy of the finished folder with one array of 2/PAd changed."""
    d = tmp / name; d.mkdir()
    for f in out.glob("states_*"): (d / f.name).write_bytes(f.read_bytes())
    path = E.part_path(d, "2", "PAd")
    with np.load(path) as z: a = {k: z[k].copy() for k in z.files}
    change(a); np.savez(path, **a)
    if rehash:
        side = pathlib.Path(str(path) + ".json"); rec = json.loads(side.read_text()); rec["sha256"] = E.sha_file(path); side.write_text(json.dumps(rec))
    return d
def put(k, i, v): return lambda a: a[k].__setitem__(i, v)
full = next(i for i, e in enumerate(s["empty"]) if not e)
hole = next(i for i, e in enumerate(s["empty"]) if e)
for j, (change, word) in enumerate([(put("r16", (full, 0, 0), np.nan), "NaN or inf"), (put("last", (full, 1, 1), np.inf), "NaN or inf"), (put("all", hole, 0), "NaN or inf"),
                                    (put("prompt_hash", 0, "0" * 16), "prompt_hash"), (put("reply_hash", 3, "0" * 16), "reply_hash"), (put("n_r16", full, 2), "n_r16"),
                                    (put("last_token_id", 0, 5), "last prompt token"), (put("max_abs", (full, 0), 1e5), "outside float16"), (put("last", (full, 0, 0), 900), "stored maximum"),
                                    (put("item_id", 0, "x"), "item_id"), (put("n_prompt", 0, 1), "n_prompt"), (lambda a: a.__setitem__("last", a["last"][:-1]), "shape"),
                                    (lambda a: a.pop("turn"), "unexpected arrays"), (lambda a: a.__setitem__("last", a["last"].astype(np.float32)), "float32")]):
    d = edited(f"bad{j}", change); ok(any(word in f for f in K.check_all(d, small, gen, old, SHAPE)[0]), word)
    stops(lambda: go(d.name), "never overwritten")
ok(any("sha256" in f for f in K.check_all(edited("bad_sha", put("last", (0, 0, 0), 0), False), small, gen, old, SHAPE)[0]))
(E.part_path(tmp / "bad0", "1a", "P1")).unlink(); ok(any("missing" in f for f in K.check_all(tmp / "bad0", small, gen, old, SHAPE)[0]))
ok(any("rows in usable files" in f for f in K.check_all(tmp / "bad0", small, gen, old, SHAPE)[0]))
ok(any("join" in f for f in K.check_all(out, small, None, old_files(tmp / "old_far", B, shift=0.01), SHAPE)[0]))

# ---- wrong reply files stop the run before anything is written
def changed(name, edit, tier="2"):
    d = tmp / name; d.mkdir()
    for t in E.CODES: (d / f"replies_{t}_s11.jsonl").symlink_to(E.reply_file(gen, t))
    f = E.reply_file(d, tier); lines = C.read_jsonl(f); f.unlink(); edit(lines); f.write_text("".join(json.dumps(x) + "\n" for x in lines)); return d
long_row = next(i for i, x in enumerate(C.read_jsonl(E.reply_file(gen, "2"))) if x["n_new_tokens"] > 5)
def ids_edit(v): return lambda L: L[long_row].__setitem__("new_ids", v(L[long_row]["new_ids"]))
for j, (edit, word) in enumerate([(lambda L: L[0].__setitem__("prompt_hash", "0" * 16), "prompt hash"), (lambda L: L[0].__setitem__("system_prompt", "x"), "prompt hash"),
                                  (lambda L: L.pop(), "missing"), (lambda L: L.append(L[0]), "twice"), (lambda L: L[0].__setitem__("item_id", "zz"), "unplanned"),
                                  (lambda L: L[0].__setitem__("seed", 23), "seed or tier"), (lambda L: L[0].__setitem__("sample_seed", 5), "sampling"), (ids_edit(lambda v: v[:-1]), "tokens"), (ids_edit(lambda v: v[:-1] + [128009]), "do not match their tokens"),
                                  (lambda L: L[0].__setitem__("reply_raw", "q"), "do not match"),
                                  (lambda L: [x.__setitem__("n_prompt_tokens", 1) for x in L if x["item_id"] == small["2", "PAd"][0]["item_id"]], "prompt tokens")]):
    d = changed(f"gen{j}", edit); stops(lambda: go("never", gen_dir=d), word); ok(not list((tmp / "never").glob("*.npz")), word)
d = changed("gen_pool", lambda L: next(x for x in L if x["reused_from"]).__setitem__("seed", 23), "1a"); stops(lambda: go("never", gen_dir=d), "seed or tier")
def reused_row(L, code): return next(x for x in L if x["reused_from"] and x["instruction"] == code and not x.get("forced_close"))
for j, (edit, word) in enumerate([(lambda L: reused_row(L, "P0").__setitem__("truncated", True), "truncated"), (lambda L: reused_row(L, "PS").__setitem__("truncated", True), "truncated"),
                                  (lambda L: reused_row(L, "P0").update(new_ids=[1000] * 768, n_new_tokens=768), "truncated"), (lambda L: reused_row(L, "P0").update(new_ids=[1000] * 769, n_new_tokens=769, truncated=True), "truncated"),
                                  (lambda L: reused_row(L, "P0").update(new_ids=[], n_new_tokens=1), "truncated"), (lambda L: L[5].__setitem__("extra", 1), "fields"), (lambda L: reused_row(L, "P0").__setitem__("forced_close", True), "fields"),
                                  (lambda L: next(x for x in L if x.get("forced_close")).__setitem__("n_scratch_tokens", 9999), "truncated"),
                                  (lambda L: next(x for x in L if x["instruction"] == "PS").__setitem__("prompt_hash", "0" * 16), "prompt hash"),
                                  (lambda L: next(x for x in L if x["instruction"] == "PS").__setitem__("student_message", "x"), "prompt hash")]):
    stops(lambda: go("never", gen_dir=changed(f"gen_re{j}", edit, "1a")), word)
cap = {"instruction": "P0", "new_ids": [1] * 768, "n_new_tokens": 768, "truncated": True}
ok(E.lengths_ok(cap) and not E.lengths_ok({**cap, "truncated": False}) and not E.lengths_ok({**cap, "new_ids": [1] * 767, "n_new_tokens": 767}))
keep = C.hash_prompt, getattr(C, "PREFILL", None); C.PREFILL, C.hash_prompt = {"PS": "<s>"}, lambda *a: a     # the third argument only where a prefill exists
ok([E.prompt_hash({"instruction": c, "system_prompt": "a", "student_message": "b"}) for c in ("PS", "P0")] == [("a", "b", "<s>"), ("a", "b")])
C.hash_prompt = keep[0]
if keep[1] is None: del C.PREFILL
else: C.PREFILL = keep[1]
d = changed("gen_later", ids_edit(lambda v: v)); f = E.reply_file(d, "2"); f.write_text(f.read_text() + "\n")        # same rows, other bytes
ok(any("has changed since" in x for x in K.check_all(out, small, d, old, SHAPE)[0])); stops(lambda: go("out_split", gen_dir=d), "reply_file_sha256")
stops(lambda: go("never", gen_dir=tmp), "does not exist")

# ---- failing checks: exit code 4, nothing extracted after a failed preflight
class Leaky(Tiny):                                             # "last" depends on the length of the input: breaks causality in mode single only
    def __init__(self):
        super().__init__(); m = self.model
        m.model.layers[1].register_forward_hook(lambda mod, a, o: (o[0] + 0.01 * o[0].shape[1],) + tuple(o[1:]) if isinstance(o, tuple) else o + 0.01 * o.shape[1])
L = Leaky(); old_l = old_files(tmp / "old_leaky", L)
checks, text = quiet(go, "leaky", "single", L, old_dir=old_l)
ok(not checks["preflight_causality"]["pass"] and not checks["preflight_join"]["pass"] and not list((tmp / "leaky").glob("*.npz")) and "nothing extracted" in text)
ok(quiet(go, "leaky_split", "split", L, old_dir=old_l)[0].ok)
checks, _ = quiet(go, "join", "split", old_dir=tmp / "old_far"); ok(not checks["preflight_join"]["pass"] and checks["preflight_causality"]["pass"])
class Drift(Tiny):                                             # not repeatable once the files are written: the rerun check must see it
    def __init__(self):
        super().__init__(); self.model.model.layers[0].register_forward_hook(
            lambda m, a, o: o if not list((tmp / "drift").glob("*_1c_*.npz")) else o + 0.01 if torch.is_tensor(o) else (o[0] + 0.01,) + tuple(o[1:]))
checks = quiet(go, "drift", "split", Drift(), plan={p: v for p, v in small.items() if p[0] != "1a"})[0]
ok(checks["preflight_causality"]["pass"] and not checks.ok and not checks["rerun_within_1e-3"]["pass"])

class Huge(Tiny):                                              # 1e5 fits bf16 and float32 but not float16
    def __init__(self, size):
        super().__init__(); self.model.model.norm.register_forward_hook(lambda m, a, o: o + size)
for size in (1e5, 65504.0, float("nan"), float("inf")):
    H = Huge(size); checks, _ = quiet(go, f"huge{size}", "split", H, plan={p: v for p, v in small.items() if p[0] != "1a"})
    ok(not checks["preflight_finite"]["pass"] and not list((tmp / f"huge{size}").glob("*.npz")), size)
ok(E.unusable({k: np.full((1, 1), v) for k, v in zip(E.READOUTS, (6e4, -6e4, 65503.0))}) == [] and len(E.unusable({k: np.full((1, 1), v) for k, v in zip(E.READOUTS, (65504.0, np.inf, np.nan))})) == 3)
ok(E.unusable({"last": np.ones(1), "r16": np.full(1, np.nan), "all": np.full(1, np.nan)}, True) == [] and len(E.unusable({k: np.ones(1) for k in E.READOUTS}, True)) == 2)
with np.load(E.part_path(out, "2", "PAd")) as z: arr = {k: z[k] for k in z.files if k != "meta"}
E.write_part(tmp / "fine.npz", arr, {}); ok((tmp / "fine.npz").is_file())
for k, i, v in (("last", (0, 0, 0), np.inf), ("r16", (full, 0, 0), np.nan), ("max_abs", (full, 2), 65504.0), ("max_abs", (full, 0), np.nan)):
    bad = {x: y.copy() for x, y in arr.items()}; bad[k][i] = v; stops(lambda: E.write_part(tmp / "never.npz", bad, {}), "not written")
ok(not (tmp / "never.npz").exists() and not (tmp / "never.npz.json").exists())
keep = E.preflight; E.preflight = lambda *a: {}; stops(lambda: go("huge_late", backend=Huge(1e5)), "not written"); E.preflight = keep; ok(not list((tmp / "huge_late").glob("*.npz")))

# ---- disk
stops(lambda: go("never", free_gb=7.9), "8 GB are needed"); stops(lambda: go("never", free_gb=float("nan")), "needed")
class V: f_bavail, f_frsize = 1, 10 ** 9
keep = E.os.statvfs; E.os.statvfs = lambda p: V; stops(lambda: E.disk_ok(tmp, 50), "needed"); stops(lambda: E.disk_ok(tmp, None), "needed"); E.os.statvfs = keep
E.disk_ok(tmp / "a/b", 9.0)
run = subprocess.run([sys.executable, "acl/v2/states_code/extract_states_v2.py", "--free-gb", "1"], capture_output=True, text=True); ok(run.returncode == 1 and "STOP" in run.stderr)
seen = []; keep = E.run; E.run = lambda mode, *a: seen.append(mode) or E.Checks(); argv = sys.argv; sys.argv = ["x", "--free-gb", "50"]
try: E.main()
except SystemExit as e: ok(e.code == 0)
sys.argv, E.run = argv, keep; ok(seen == ["split"] and E.run.__defaults__[0] == "split")
class LeakySplit(Tiny):                                        # the cached prompt call is off: split must fail the preflight, single is fine
    def __init__(self):
        super().__init__(); self.use = False
        self.model.model.register_forward_pre_hook(lambda m, a, k: setattr(self, "use", bool(k.get("use_cache"))), with_kwargs=True)
        self.model.model.layers[1].register_forward_hook(lambda m, a, o: o if not self.use else o + 0.5 if torch.is_tensor(o) else (o[0] + 0.5,) + tuple(o[1:]))
checks, text = quiet(lambda: E.run(out=tmp / "leaky2", gen_dir=gen, old_dir=old, free_gb=50, src=S, backend=LeakySplit, plan=small))
ok(not checks["preflight_causality"]["pass"] and not checks["preflight_join"]["pass"] and not list((tmp / "leaky2").glob("*.npz")) and "nothing extracted" in text and "mode single:" in text and "mode split:" in text)
ok(subprocess.run(["bash", "-n", "acl/v2/states_code/run_states.sbatch"]).returncode == 0)
real_old = E.states_dir()
if (real_old / "states_llama_b4nonote_P0.npz").is_file():
    ok(E.check_prompts(tok, real_old) == 240); print("old no-note W prompts (P0, P1): 240 of 240 identical to v2 K0")
else:
    print("SKIP: old state files not on this machine")
print(f"all {N[0]} checks passed")
