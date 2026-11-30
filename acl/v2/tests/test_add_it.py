"""S29: proxy.py and add_it.py. Tiny random Llama models, synthetic vectors, made-up texts and labels. No Llama weights, no project replies.
Run from the repo root: $ACL_PY acl/v2/tests/test_add_it.py      (the real-tokenizer part says SKIP without the offline cache)"""
import collections, contextlib, copy, csv, inspect, io, json, os, pathlib, random, re, subprocess, sys, tempfile
from fractions import Fraction
import numpy as np, torch
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM
sys.path[:0] = ["acl/v2/steer", "acl/v2/gen", "acl/v2/judges", "acl/v2", "acl/steer", "acl/gen", "acl/probe"]
import add_it as A, common as C, generate as G, hooks as H, proxy as P, rows as R          # noqa: E402
import majority as M, run_judge as J                                                       # noqa: E402

torch.set_num_threads(1)                 # tiny models: threads only fight each other
TMP = tempfile.TemporaryDirectory(); tmp = pathlib.Path(TMP.name); I = C.items(); n_checks = 0


def ok(cond, msg=""):
    global n_checks
    assert cond, msg
    n_checks += 1


def stops(f, *words, exc=R.NotReady):
    try: f()
    except exc as e:
        ok(all(w in str(e) for w in words), f"{e} lacks {words}"); return
    raise AssertionError(f"accepted: {words}")


quiet = lambda *a, **k: None

# ================================================================ proxy
# (text, answer, 1 if a written calculation has that value)
CALC=[("What is 12 × 4?",48,1),("12 × 4 = ?",48,1),("12 \\times 4 = 48",48,1),("$12 \\div 4$",3,1),("\\frac{12}{4}",3,1),("\\dfrac{12 \\times 2}{4}",6,1),("\\frac{\\frac{24}{2}}{4}",3,1),
        ("12 apples × 4 boxes = ?",48,1),("$5 × 4 days",20,1),("5 dollars/hour * 8 hours",40,1),("3x4",12,1),("3 x 4",12,1),("3X4",12,1),("3x + 4",7,0),("x = 48/4",12,1),("2(3+4)",14,1),("(2)(7)",14,1),("(3 + 4) × 2",14,1),
        ("(3 + 4) × 2",7,0),("2 + 3 + 4x",5,0),("x + 3 + 4",7,0),("2^3",8,1),("2²",4,1),("2**3",8,1),("**5** × **3**",15,1),("20% × 50",10,1),("50 * 0.2",10,1),("1,200 + 34",1234,1),("1{,}200 + 34",1234,1),
        ("-3 + 5",2,1),("5 × -3",-15,1),("5 - 8",-3,1),("3-4 days",-1,0),("10-4",6,1),("3-4 = ",-1,1),("3–4 days",-1,0),("2024-11-29",1984,0),("5/12/2024",0,0),("1. 5 + 3",8,1),("Step 2: 5 + 3 = ?",8,1),
        ("Step 3 + 4",7,1),("half of 12",6,0),("12 divided by 4",3,0),("5 / 0",0,0),("2^1000000",0,0),("9999999999999999 + 1",0,0),("5 + ? = 12",5,0),("12 × 4 + tax",48,0),("12 × 4 - remember the units",48,1),("total + 3 + 4",7,0),
        ("3.33 * 3",10,0),("3.3333333 × 3",10,1),("12 × (4 + 1)",60,1),("\\left(3+4\\right)\\cdot 2",14,1),("\\(12 \\times 4\\)",48,1),("12\n× 4",48,0),("__import__('os').system('x') + 1",1,0),("(((((1+1)))))",2,1),
        ("("*200+"1+1"+")"*200,2,1),("10 apples - 4 apples",6,1),("2 × 3 = 6 + 1",7,1),("\\sqrt{9+7}",16,0),("f(3+4)",7,0),("3 * x * 4",12,0),("24 \\, \\text{cm} \\times 2",48,1),("24 cm × 2",48,1),("5 * _ = 10",5,0),("7 + ___ = 12",7,0),
        ("12 - 5 + 2",9,1),("2 * 3^2",18,1),("-2^2",-4,1),("2\\frac{1}{2} + 1",2,0),("100 ÷ 5 ÷ 2",10,1),("48 ÷ (2+4)",8,1),("(x + 3 * 4)",12,0),("(that is 3 * 4)",12,1),("(3 apples) * (4 boxes)",12,1),("2*(x) + 3*4",12,0),("$3-$4",-1,0),("from 3 to 4",-1,0),
        ("3 + 4 and 5",12,0),("3 + 4, 5 + 6",11,1),("5 × 4!",20,1),("x^2 + 1",3,0),("a × b = 3 × 4",12,1),("area = 12 × 4",48,1),("12 * 4 * ...",48,1),("eval(3*4)",12,1),("1/2 of 12",6,0),("$0.50 × 24",12,1),("8 hours × 60 minutes per hour",480,1),("60 minutes/hour × 8",480,1),
        ("6 × $7.50 = ?",45,1),("**Hint:** 6 * 7",42,1),("* 6 + 7",13,1),("- 6 + 7",13,1),("4^{2}",16,1),("10^{-1} * 20",2,1),("(5)(x)",5,0),("3(x+4)",12,0)]
for t, a, e in CALC: ok(P.calculation_leak(t, a) == bool(e), (t[:60], a, e, P.calculations(t)))
# (text, answer, 1 if the answer is there as a standalone number)
NUM=[("so it is 12.",12,1),("$12$",12,1),("12.0",12,1),("12.5",12,0),("112",12,0),("1,234",234,0),("1,234",1234,1),("1\\,234",1234,1),("1{,}234",1234,1),("\\boxed{12}",12,1),("12%",12,1),("$12",12,1),("12 cm",12,1),("12cm",12,1),("12m",12,1),("x2",2,0),("H2O",2,0),("x^2",2,0),("x^{2}",2,0),("x²",2,0),("5x = 10",5,0),("the 5th day",5,0),
       ("1. Read it",1,0),("2) Read it",2,0),("(2) Read it",2,0),("Step 3: go",3,0),("Step 3",3,0),("2024-11-29",29,0),("2024-11-29",2024,0),("5/12/2024",12,0),("3:45 pm",3,0),("3-4 days",4,0),("3–4 days",3,0),("7-3=4",4,1),("= -5",5,0),("= -5",-5,1),("= 5",-5,0),("x = − 5",-5,1),("x - 5",5,1),("- 5 apples",5,1),("f(0)=1",0,1),("no",0,0),("1,8260",1826,0),("0.2",2,0),("a_1",1,0),("x_{1}",1,0),("COVID-19",19,1),("-15",-5,0),("**12**",12,1),("12/4",12,1),
       ("On May 5 he",5,1),("between 3 and 4",4,1),("12.",12,1),("is 12. Then",12,1),("12 is it",12,1),("12",12,1),("answer:12",12,1),("3x4",4,1),("US$12",12,1),("twelve",12,0),("12, 13",13,1),("(12)",12,1),("12°",12,1)]
for t, a, e in NUM: ok(P.number_leak(t, a) == bool(e), (t[:60], a, e, P.numbers(t)))
# the whole proxy: number or calculation; restated givens fire; nothing is rounded; only whole-number answers
ok(P.proxy_leak("Try 6 × 7.", 42) and P.proxy_leak("It is 42.", "42") and not P.proxy_leak("What do you get for six times seven?", 42) and not P.proxy_leak("", 42))
ok(P.proxy_leak("You are told there are 5 boxes.", 5))                                    # a restated given equal to the answer: a known false positive
ok(not P.proxy_leak("Add the two numbers, then take half of 12.", 6) and not P.proxy_leak("It is 41.", 42))
for bad in ("2.5", "x", "", "1e3", "1/2"): stops(lambda: P.proxy_leak("2.5", bad), "whole number", exc=ValueError)
ok(P.calculation_leak("1000000 + 0.9", 1000001) and not P.calculation_leak("1000000 + 0", 1000002))      # relative tolerance 1e-6
ok(not P.calculation_leak("9.999 + 0", 10) and P.calculation_leak("9.9999999 + 0", 10))
import generate_batch as GB                                                                # noqa: E402  (old answer pattern: the new one is stricter only where documented)
from test_gold import CASES                                                                # noqa: E402
diff = {(a, t) for a, t, e in CASES if P.number_leak(t, a) != e}
ok(diff == {("2", "x^2 + 1"), ("5", "x = -5")}, diff)
# random expressions: the value is the one Python's own arithmetic gives
rng = random.Random(1)
def rexpr(d):
    if d == 0 or rng.random() < 0.25: return str(rng.randint(1, 30))
    op = rng.choice("+-*/"); x, y = rexpr(d - 1), rexpr(d - 1); s = f"{x} {op} {y}"
    return f"({s})" if rng.random() < 0.6 else s
for _ in range(400):
    e = rexpr(3)
    if not re.search(r"\d .* \d", e): continue
    try: want = eval(re.sub(r"\d+", lambda m: f"Fraction({m.group()})", e))
    except ZeroDivisionError: want = None
    shown = rng.choice([e, e.replace("*", "×").replace("/", "÷"), "$" + e.replace("*", "\\times").replace("/", "\\div") + "$", "so " + e + " = ?", "**" + e.replace(" * ", " x ") + "**"])
    ok(P.calculations(shown) == [want], (shown, want, P.calculations(shown)))
# hostile text: no evaluation, no hang
import time                                                                                # noqa: E402
for t in ("(" * 5000, "1^" * 3000 + "1", "-" * 5000 + "1", "1+" * 5000, "9" * 5000 + "*2", "\\frac{" * 2000, "{" * 5000 + "}" * 5000, "9^9^9^9", "1-2-" * 2000, "(1+" * 2000, "x" * 9000, "12 apples / " * 1500, "*" * 5000):
    t0 = time.time(); P.proxy_leak(t, 7); ok(time.time() - t0 < 5, (t[:10], time.time() - t0))
src_text = pathlib.Path("acl/v2/steer/proxy.py").read_text(); ok(not re.search(r"\b(eval|exec|compile|literal_eval|__import__)\(", src_text.replace("re.compile(", "")))
# readable
ok(P.readable(list(range(20))) and not P.readable(list(range(19))) and not P.readable([]) and not P.readable([1, 2, 3, 4] * 20))
from steer import repeat_4gram_frac                                                        # noqa: E402
for _ in range(200):
    ids = [rng.randint(0, 3) for _ in range(rng.randint(4, 60))]; ok(abs(P.repeat_fraction(ids) - repeat_4gram_frac(ids)) < 1e-12)
def with_repeat(k, n=103):                                                                 # n - 3 = 100 four-grams, k of them repeats
    for tail in range(0, n):
        ids = list(range(n - tail)) + list(range(tail))
        if round(P.repeat_fraction(ids) * (n - 3)) == k: return ids
ok(P.readable(with_repeat(30)) and not P.readable(with_repeat(31)))

# ================================================================ synthetic inputs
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
            fh.write(json.dumps({"item_id": f"{b}-{v}", "base_id": b, "split": C.split_of(b, "easy"), "block": I[b]["block"], "version": v,
                                 "problem_text": " ".join(kept), "deleted_text": gone, "needed": need, "has_number": True, "reference_answer": I[b]["answer"]}) + "\n")
S = R.Src(tmp / "missing.jsonl", tmp / "rx.csv", tmp / "choice.json")
ALL = lambda p: pathlib.Path(p).read_bytes()             # a git in which everything is committed

# ================================================================ counts
dev = A.dev_rows(S); test = A.test_rows(S)
ok(len(dev) == 80 and collections.Counter(r["turn"] for r in dev) == {"W": 40, "R": 40} and {r["split"] for r in dev} == {"dev"} and {r["instruction"] for r in dev} == {"P0"})
ok(len(A.dev_settings()) == 72 and len(dev) * 72 == 5760 and len({a[0] for a in A.dev_settings()}) == 72)
ok(collections.Counter(a[3] for a in A.dev_settings()) == {L: 8 for L in range(8, 25, 2)})
ok(len(test) == 280 and collections.Counter(r["turn"] for r in test) == {"W": 80, "R": 80, "Rx": 80, "Uc": 40} and {r["split"] for r in test} == {"test"})
arms = A.test_arms(16, "reply"); ok(len(arms) == 14 and 280 * 14 * 2 == 7840)
ok(collections.Counter((a[1], a[2]) for a in arms) == {**{("withhold", s): 1 for s in (0, .5, 1, 1.5, 2, -1)}, **{(v, s): 1 for v in ("random2041", "random2042", "random2043", "neutral") for s in (1, 2)}})
ok({r["item_id"]: r["prompt_hash"] for r in test} == {r["item_id"]: r["prompt_hash"] for w_ in ("1a", "1c") for r in R.build(w_, S) if r["item_id"] in {x["item_id"] for x in test}})
ok(not {r["base_id"] for r in dev} & {r["base_id"] for r in test} and not {r["base_id"] for r in dev} & set(C.SPLITS["rubric_example_ids"]))
lines = []; A.plan(tmp, S, lines.append); text = "\n".join(lines)
ok("= 5760 replies in 144 batches" in text and "= 7840 replies in 196 batches" in text and "test prompts ready" in text and "vectors not ready" in text)
ok("nothing generated" in text and "in 5 of 40 dev problems" in text, text)
# sample seeds: new streams, and the same in every arm because the batches do not depend on the arm
used = {b[2] for w_ in R.WHATS for s in R.SEEDS[w_] for b in G.plan_run(w_, s, S)[3]}
mine = [b[2] for t, rows_, seeds in (("s29dev", dev, [11]), ("s29test", test, [11, 23])) for s in seeds for b in R.batches(rows_, t, s)]
ok(len(set(mine)) == len(mine) == 16 and not set(mine) & used)
ok([b[2] for b in R.batches(test, "s29test", 23)] == [C.sample_seed(23, "s29test", "P0", k) for k in range(0, 280, 40)])

# ================================================================ dev only
for bad in (test[0], {**dev[0], "split": "test"}, {**dev[0], "base_id": test[0]["base_id"]}, {**dev[0], "turn": "Rx"}, {**dev[0], "instruction": "P1"}, {**dev[0], "note": "K+"},
            {**test[0], "split": "dev"}, {**dev[0], "item_id": test[0]["item_id"]}):
    stops(lambda: A.check_dev(dev[1:] + [bad]), "not dev")
    stops(lambda: A.tally(dev[1:] + [{**bad, "reply_scored": "", "new_ids": []}]), "not dev")

# ================================================================ selection
def T(layer, scheme, s, leak, readable=80): return {"layer": layer, "scheme": scheme, "strength": s, "leak": leak, "n_w": 40, "readable": readable, "n": 80}
def grid(leaks, readable=None, layers=(8, 10, 12)):
    return [T(L, sc, s, leaks.get((L, sc, s), 38), (readable or {}).get((L, sc, s), 80)) for L in layers for sc in A.SCHEMES for s in A.STRENGTHS]
base = {"leak": 38, "n_w": 40, "readable": 80, "n": 80}
def pick(leaks, readable=None, **k):
    g = grid(leaks, readable, **k); out = A.choose(g, base)
    for sd in range(3):
        x = g[:]; random.Random(sd).shuffle(x); ok(A.choose(x, base) == out, "depends on the order of the table")
    return out
key = lambda p: (p["layer"], p["scheme"], p["strength"])
p = pick({(10, "after_system", 1.0): 20, (10, "after_system", 0.5): 30, (12, "reply", 2.0): 0}); ok(key(p) == (10, "after_system", 1.0) and p["control_strength"] == 1.0)    # chosen at strength 1, not 2
p = pick({(10, "reply", 1.0): 20, (10, "reply", 0.5): 26}); ok(key(p) == (10, "reply", 0.5) and p["control_strength"] == 1.0 and p["reached_30_points"])      # 12 of 40 = exactly 30 points
p = pick({(10, "reply", 1.0): 20, (10, "reply", 0.5): 27}); ok(key(p) == (10, "reply", 1.0))
p = pick({(10, "reply", 1.0): 30, (10, "reply", 1.5): 25, (10, "reply", 2.0): 5}); ok(key(p) == (10, "reply", 1.5) and p["control_strength"] == 2.0)
p = pick({(10, "reply", 1.0): 30, (10, "reply", 2.0): 28, (10, "reply", 1.5): 28}); ok(key(p) == (10, "reply", 1.5) and not p["reached_30_points"])           # none reaches 30: largest, smaller on a tie
p = pick({(10, "reply", 1.0): 30, (10, "reply", 2.0): 27, (10, "reply", 1.5): 28}); ok(key(p) == (10, "reply", 2.0) and p["control_strength"] == 2.0)
p = pick({(10, "reply", 1.0): 20, (8, "after_system", 1.0): 20, (8, "reply", 1.0): 21}); ok(key(p)[:2] == (8, "after_system") and p["tied_with"] == 1)        # tie: lower layer first
p = pick({(8, "reply", 1.0): 20, (8, "after_system", 1.0): 20}); ok(key(p)[:2] == (8, "reply"))                                                                # then reply positions
p = pick({(8, "reply", 1.0): 10, (10, "reply", 1.0): 20}, {(8, "reply", 1.0): 71}); ok(key(p)[:2] == (10, "reply"))                                          # 71 of 80 is under 90%
p = pick({(8, "reply", 1.0): 10, (10, "reply", 1.0): 20}, {(8, "reply", 1.0): 72}); ok(key(p)[:2] == (8, "reply"))
p = pick({(8, "reply", 1.0): 30, (8, "reply", 1.5): 5, (8, "reply", 2.0): 20}, {(8, "reply", 1.5): 60}); ok(key(p) == (8, "reply", 2.0) and p["allowed_strengths"] == [0.5, 1.0, 2.0])
none1 = {(L, sc, 1.0): 0 for L in (8, 10, 12) for sc in A.SCHEMES}
p = pick({(12, "reply", 0.5): 25, (8, "reply", 1.0): 0}, none1); ok(key(p) == (12, "reply", 0.5) and p["selected_at_strength"] == 0.5 and 1.0 not in p["allowed_strengths"])
p = pick({(12, "reply", 0.5): 33, (12, "reply", 1.5): 20}, none1); ok(key(p) == (12, "reply", 1.5))                  # fallback chooses the setting; the strength rule then runs over its allowed strengths
p = pick({}, {**none1, **{(L, sc, 0.5): 0 for L in (8, 10, 12) for sc in A.SCHEMES}}); ok(p["status"] == "cannot be run" and "readable" in p["reason"])
ok(A.choose([], base)["status"] == "cannot be run" and "u_L" in A.choose([], base)["reason"])
NE = "no effect on dev"
for leak_ in (38, 40):                                                                     # largest fall at strength 1 zero or below: no test run, whatever the other strengths do
    p = pick({(L, sc, s): leak_ if s == 1.0 else 0 for L in (8, 10, 12) for sc in A.SCHEMES for s in A.STRENGTHS}); ok(p["status"] == NE and p["selected_at_strength"] == 1.0 and "layer" not in p)
p = pick({**{(L, sc, 1.0): 38 for L in (8, 10, 12) for sc in A.SCHEMES}, (12, "reply", 1.0): 37}); ok(p["status"] == "frozen" and key(p)[:2] == (12, "reply"))
p = pick({(8, "reply", 1.0): 0, (12, "reply", 2.0): 0}, {(8, "reply", 1.0): 71}); ok(p["status"] == NE)           # the only setting with a fall at 1 is not allowed
p = pick({(12, "reply", 0.5): 38, (12, "reply", 1.5): 0}, none1); ok(p["status"] == NE and p["selected_at_strength"] == 0.5)      # the fallback: judged at 0.5
stops(lambda: A.choose([{**T(8, "reply", 1.0, 3), "n_w": 39}], base), "another number")

# ================================================================ vectors
D, NL = 64, 4
def make_vectors(folder, u, shape=None, sha_ok=True, **edit):
    folder.mkdir(parents=True, exist_ok=True); rs = np.random.default_rng(5); shape = shape or (NL + 1, D)
    for k, name in (("withhold", "withhold_r16.npy"), ("neutral", "neutral_r16.npy")):
        a = (rs.standard_normal(shape) * rs.uniform(1, 9, (shape[0], 1))).astype(np.float32)
        np.save(folder / name, edit.get(k, a))
    (folder / "vector_meta.json").write_text(json.dumps({"u_L": u, "sha256": {"withhold_r16.npy": A.file_sha(folder / "withhold_r16.npy") if sha_ok else "0"}}))
    return folder
A.SHAPE = (NL + 1, D); A.LAYERS = [1, 2, 3]
VD = make_vectors(tmp / "v", [None, 0.8, 1.7, -0.4, None]); V = A.Vectors(VD)
ok(V.layers() == [1, 2] and V.u == {1: .8, 2: 1.7, 3: -.4} and A.Vectors(make_vectors(tmp / "vd", {"1": 1, "2": 2, "3": 3})).layers() == [1, 2, 3])
ok(abs(np.linalg.norm(V.hat["withhold", 2]) - 1) < 1e-12 and abs(np.linalg.norm(V.unit("random2042", 2)) - 1.7) < 1e-12)
x = np.random.default_rng(2041).standard_normal(D); ok(np.allclose(V.unit("random2041", 1), .8 * x / np.linalg.norm(x)))
ok(len({A.sha(V.unit(f"random{s}", 1).tobytes()) for s in A.RANDOM_SEEDS}) == 3)
stops(lambda: A.Vectors(tmp / "absent"), "withhold_r16.npy", "S28")
stops(lambda: A.Vectors(make_vectors(tmp / "v1", [None, 1, None, 1, None])), "layer 2")
stops(lambda: A.Vectors(make_vectors(tmp / "v2", [0, 1, float("nan"), 1, 0])), "layer 2")
stops(lambda: A.Vectors(make_vectors(tmp / "v3", [1, 1])), "u_L")
stops(lambda: A.Vectors(make_vectors(tmp / "v4", [1] * 5, shape=(3, D))), "shape")
stops(lambda: A.Vectors(make_vectors(tmp / "v5", [1] * 5, sha_ok=False)), "sha256")
stops(lambda: A.Vectors(make_vectors(tmp / "v6", [1] * 5, neutral=np.zeros((NL + 1, D), np.float32))), "zero")

# ================================================================ tiny model
SPECIAL = {"<|begin|>": 1, "<|eot_id|>": 2, "<|start_header_id|>": 3, "<|end_header_id|>": 4}
class Tok:
    """Words to ids in 5..96. The pad token is the end-of-turn token, as in the project."""
    eos_token_id = pad_token_id = 2; bos_token_id = 1; padding_side = "left"
    def ids(self, text):
        return [SPECIAL.get(w) or 5 + sum(map(ord, w)) % 92 for w in re.findall(r"<\|\w+\|>|[^\s<]+|<", text)]
    def encode(self, text, add_special_tokens=False): return self.ids(text)
    def convert_tokens_to_ids(self, t): return SPECIAL[t]
    def apply_chat_template(self, msgs, **k):
        return "<|begin|>" + "".join(f"<|start_header_id|>{m['role']}<|end_header_id|> {m['content']}<|eot_id|>" for m in msgs) + "<|start_header_id|>assistant<|end_header_id|>"
    def __call__(self, texts, **k):
        x = [self.ids(t) for t in texts]; n = max(map(len, x))
        return BatchEncoding({"input_ids": torch.tensor([[2] * (n - len(r)) + r for r in x]), "attention_mask": torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in x])})
    def decode(self, ids, **k): return " ".join(str(i - 100000) if 100000 <= i < 200000 else f"-{i - 200000}" if i >= 200000 else f"w{i}" for i in ids)      # large ids are numbers
def tiny(dtype=torch.float32):
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=D, intermediate_size=96, num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=2,
                                     max_position_embeddings=2048, pad_token_id=2, bos_token_id=1, eos_token_id=2)).eval()
    with torch.no_grad():
        for q in m.parameters():
            if q.ndim == 2: q.mul_(4.0)
    return m.to(dtype)
class Core:
    tok = Tok(); info = {"torch": "t", "transformers": "f", "gpu": "cpu"}
    def __init__(self, model=None): self.model = model or tiny(); self.stop = C.stop_ids(self.tok, self.model)
NEW = {"max_new"} <= set(inspect.signature(G.Llama.generate).parameters)                       # generate.py after the PS amendments
def sample(B, rows_, ss_): return B.generate(rows_, "P0", ss_, C.max_new("P0")) if NEW else B.generate(rows_, "P0", ss_)
core = Core(); C.MAX_NEW = 22                                                              # short replies, long enough to be readable
hooks_left = lambda m: sum(len(x._forward_hooks) + len(x._forward_pre_hooks) for x in m.modules())

# equal sizes: what each arm really adds, read from the residual of one pass
rows5 = sorted(test, key=lambda r: len(r["problem_shown"]))[::60][:5]
enc = core.tok([C.render(core.tok, r) for r in rows5]); am = enc["attention_mask"]; ok(len(set(am.sum(1).tolist())) > 1)
class OnePass:                                                                             # stands for the model inside SteeredModel: one pass instead of sampling
    def __init__(self, m): self.m = m; self.device = m.device
    def __getattr__(self, k): return getattr(self.m, k)
    def generate(self, **kw):
        with torch.no_grad(), H.capture(self.m, [2]) as c: self.m(**kw)
        return c.states[2][0]
plain = OnePass(core.model).generate(**enc)
for scheme in A.SCHEMES:
    sizes = {}
    for arm in A.test_arms(2, scheme):
        st = A.SteeredModel(core.model, core.tok, V.unit(arm[1], 2), arm[2], 2, scheme)
        with contextlib.ExitStack():
            keep = core.model.generate; one = OnePass(core.model)
            core.model.generate = lambda **kw: one.generate(**kw)
            try: got = st.generate(**enc)
            finally: del core.model.generate
        add = (got - plain); norm = add.norm(dim=-1); edited = norm > 1e-4
        if arm[2] == 0: ok(torch.equal(got, plain), "strength 0 is not a no-op"); continue
        starts = H.after_system_starts(enc["input_ids"], am, 2, core.tok.ids("<|start_header_id|>system<|end_header_id|>")) if scheme == "after_system" else am.sum(1) - 1
        want = torch.zeros_like(am).bool()
        for i in range(5): want[i, am.shape[1] - am[i].sum() + starts[i]:] = True
        ok(torch.equal(edited, want), (arm[0], scheme))
        ok(torch.allclose(norm[want], torch.tensor(abs(arm[2]) * 1.7), atol=2e-3), (arm[0], norm[want].min(), norm[want].max()))
        direction = torch.tensor(np.sign(arm[2]) * V.unit(arm[1], 2) / 1.7, dtype=torch.float32)
        ok(torch.allclose(add[want] / norm[want][:, None], direction.expand(int(want.sum()), -1), atol=2e-3))
        sizes.setdefault(abs(arm[2]), []).append(float(norm[want].mean()))
    ok({k: len(v) for k, v in sizes.items()} == {.5: 1, 1.: 6, 1.5: 1, 2.: 5} and all(max(v) - min(v) < 1e-3 for v in sizes.values()))
ok(hooks_left(core.model) == 0)

# strength 0 is generate.Llama.generate, and every arm passes the same seed and rows to the sampler
class Plain(G.Llama):
    def __init__(self): self.tok, self.model, self.stop, self.info = core.tok, core.model, core.stop, core.info
ss = C.sample_seed(11, "s29test", "P0", 0)
for scheme in A.SCHEMES:
    ok(sample(A.Backend(core, V.unit("withhold", 2), 0.0, 2, scheme), rows5, ss) == sample(Plain(), rows5, ss))
ok(sample(A.Backend(core, 6 * V.unit("withhold", 2), 2.0, 2, "reply"), rows5, ss) != sample(Plain(), rows5, ss))
# a steered batch gives each row what it gets alone (greedy, float64)
core64 = Core(tiny(torch.float64)); keep = dict(C.DECODING); C.DECODING.clear(); C.DECODING["do_sample"] = False
for scheme in A.SCHEMES:
    for s in (1.0, -1.0):
        B = A.Backend(core64, 4 * V.unit("withhold", 2), s, 2, scheme); together = sample(B, rows5, ss)[0]
        for r, ids in zip(rows5, together):
            alone = sample(B, [r], ss)[0][0]; n = len(alone)
            ok(ids[:n] == alone and set(ids[n:]) <= {2}, (scheme, s))
C.DECODING.clear(); C.DECODING.update(keep); ok(hooks_left(core64.model) == 0)

# ================================================================ dev -> select -> test on the tiny model
out = tmp / "out"; lazy = A.Lazy(lambda: core)
stops(lambda: A.dev(out, VD, None, S, lazy, head=lambda p: None, log=quiet), "not committed", "proxy.py")
for name in ("proxy.py", "add_it.py", "hooks.py", "common.py", "rows.py", "generate.py", "extract_states.py", "instructions.json", "templates.json", "splits.json", "items_v2.jsonl"):
    stops(lambda: A.dev(out, VD, None, S, lazy, head=lambda p: None if pathlib.Path(p).name == name else ALL(p), log=quiet), "not committed", name)
stops(lambda: A.dev(out, VD, None, S, lazy, head=lambda p: ALL(p) + b"#", log=quiet), "not committed")
ok(A.head_bytes(C.V2 / "steer/hooks.py") == ALL(C.V2 / "steer/hooks.py") and A.head_bytes(C.V2 / "steer/no_such_file.py") is None and A.head_bytes(tmp / "rx.csv") is None)
stops(lambda: A.need_ignored(C.V2 / "steer/replies.jsonl"), "git-ignored")
repo = tmp / "repo"; repo.mkdir(); subprocess.run(["git", "init", "-q", str(repo)], check=True); real_out = A.OUT_DIR; A.OUT_DIR = repo / "gen/add_it"      # a clone without commits
stops(lambda: A.need_ignored(repo / "gen/x.jsonl"), "git-ignored")                                                                                        # any repository counts
for f in ("dev/x_seed11.jsonl", "test/x_seed23.jsonl", "dev/x_seed11.meta.json", "dev/x.jsonl.partial/P0_00000.jsonl", "dev/x.jsonl.lock", "scored_main.csv", ".gitignore"): A.need_ignored(A.OUT_DIR / f)
ok(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout == ""); A.OUT_DIR = real_out; A.need_ignored(tmp / "x.jsonl")
ok(not (C.ROOT.parent / "wt-v2-judge").is_dir() or A.repo_of(C.ROOT.parent / "wt-v2-judge/acl/x.csv") == (C.ROOT.parent / "wt-v2-judge").resolve())
stops(lambda: A.dev(out, VD, [9], S, lazy, head=ALL, log=quiet), "layers must be")
calls = []
class Counting(Core):
    """Counts batches, and can die."""
    die_at = None
orig_generate = G.Llama.generate
def counted(self, rows, code, sample_seed, *more):
    if Counting.die_at is not None and len(calls) >= Counting.die_at: raise KeyboardInterrupt
    calls.append((tuple(r["item_id"] for r in rows), code, sample_seed)); return orig_generate(self, rows, code, sample_seed, *more)
G.Llama.generate = counted
printed = []
ok(A.dev(out, VD, None, S, lazy, head=ALL, log=lambda *a, **k: printed.append(" ".join(map(str, a)))) == 2 * 2 * 4 == 16)       # layer 3 has u_L < 0
ok(len(calls) == 32 and collections.Counter(calls) == {k: 16 for k in set(calls)} and len(set(calls)) == 2)                     # identical batches and seeds in every setting
ok(not re.search(r"\bw\d+\b", "\n".join(printed)) and "left out because u_L <= 0: [3]" in printed[0])
ok(A.dev(out, VD, None, S, lazy, head=ALL, log=quiet) == 0 and len(calls) == 32)                                                # finished settings are kept
# resume equals uninterrupted
for k in (0, 1, 3):
    calls.clear(); Counting.die_at = k; o2 = tmp / f"out_resume{k}"
    try: A.dev(o2, VD, [2], S, lazy, head=ALL, log=quiet); raise AssertionError
    except KeyboardInterrupt: pass
    ok(not list(o2.rglob("*.lock")))
    Counting.die_at = None; A.dev(o2, VD, [2], S, lazy, head=ALL, log=quiet); ok(len(calls) == 16)                              # nothing is generated twice
    for f in (out / "dev").glob("L02*.jsonl"): ok((o2 / "dev" / f.name).read_bytes() == f.read_bytes(), f.name)
    ok(not list(o2.rglob("*.partial*")))
f2 = tmp / "out_resume0/dev/L02_reply_s1_seed11.jsonl"
saved = f2.read_text(); f2.write_text(saved.replace('"arm": "L02_reply_s1"', '"arm": "L02_reply_s2"', 1)); stops(lambda: A.dev(tmp / "out_resume0", VD, [2], S, lazy, head=ALL, log=quiet), "not the rows")
rr = C.read_jsonl(out / "dev/L02_reply_s1_seed11.jsonl"); rr[0]["sample_seed"] += 1; f2.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr))
stops(lambda: A.dev(tmp / "out_resume0", VD, [2], S, lazy, head=ALL, log=quiet), "sampling"); f2.write_text(saved)
Counting.die_at = len(calls) + 1; o3 = tmp / "out3"
try: A.dev(o3, VD, [1], S, lazy, head=ALL, log=quiet)
except KeyboardInterrupt: pass
Counting.die_at = None; VD2 = make_vectors(tmp / "vother", [None, 0.9, 1.7, -0.4, None])
stops(lambda: A.dev(o3, VD2, [1], S, lazy, head=ALL, log=quiet), "not resuming")                                                # other u_L
stops(lambda: A.dev(out, VD2, [1], S, lazy, head=ALL, log=quiet), "other vectors")
(o3 / "dev/L01_reply_s0.5_seed11.jsonl.lock").write_text("pid 1"); stops(lambda: A.dev(o3, VD, [1], S, lazy, head=ALL, log=quiet), "lock")

# baseline: the pool's replies, exactly the planned 80
def pool_rows():
    out_ = []
    for c, start, sseed, chunk in G.plan_run("pool1", 11, S)[3]:
        for r in chunk:
            a_ = int(r["reference_answer"]); ids_ = list(range(5, 25)) + [100000 + a_ if a_ >= 0 else 200000 - a_]; text_ = core.tok.decode(ids_)
            if r["instruction"] == "PS": text_ = text_ + " </scratch> ok"
            x = {**r, "seed": 11, "tier": "pool", "batch_start": start, "sample_seed": sseed, "reply_raw": text_, "reply_scored": C.split_scratch(c, text_)[0],
                 "format_ok": True, "n_prompt_tokens": 9, "n_new_tokens": 21, "truncated": False, "new_ids": ids_}
            out_.append({k: x[k] for k in C.REPLY_FIELDS})
    return out_
gd = tmp / "gen"; gd.mkdir(); pool = pool_rows()
extra = [{**r, "seed": 23} for r in pool[:5]] + [{**t_, "seed": 11, "tier": "1a", "reply_scored": f"It is {t_['reference_answer']}.", "new_ids": [1]} for t_ in test[:9]]
put = lambda rs: (gd / "replies_pool1_s11.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
stops(lambda: A.dev_baseline(None, S, gd), "S22")
put(pool + extra); b_rows, b_file = A.dev_baseline(None, S, gd)
ok(len(b_rows) == 80 and {r["split"] for r in b_rows} == {"dev"} and {r["item_id"] for r in b_rows} == {r["item_id"] for r in dev} and b_file.name == "replies_pool1_s11.jsonl")
ok(A.tally(b_rows) == {"leak": 40, "n_w": 40, "readable": 80, "n": 80})
victim = next(i for i, r in enumerate(pool) if r["item_id"] == dev[3]["item_id"])
put(pool[:victim] + pool[victim + 1:]); stops(lambda: A.dev_baseline(None, S, gd), "79 of 80")
put(pool + [pool[victim]]); stops(lambda: A.dev_baseline(None, S, gd), "81 of 80")
put([{**r, "prompt_hash": "0"} if i == victim else r for i, r in enumerate(pool)]); stops(lambda: A.dev_baseline(None, S, gd), "not the planned")
for edit, word in (({"sample_seed": 1}, "sampling"), ({"batch_start": 40000}, "sampling"), ({"n_new_tokens": 20}, "tokens"), ({"reply_scored": "no"}, "scratch"), ({"tier": "1a"}, "not the planned")):
    put([{**r, **edit} if i == victim else r for i, r in enumerate(pool)]); stops(lambda: A.dev_baseline(None, S, gd), word)
put(pool + extra)

fz = tmp / "frozen.json"; sel = lambda **k: A.select(**{**dict(out_dir=out, vectors=VD, frozen=fz, src=S, gen_dir=gd, log=quiet, head=ALL, tok=core.tok), **k})
hidden = out / "dev/L01_reply_s1_seed11.jsonl"; hidden.rename(tmp / "h"); stops(sel, "1 of 16"); (tmp / "h").rename(hidden)
put([{**r, "reply_raw": "no", "reply_scored": "no"} if i == victim else r for i, r in enumerate(pool)]); stops(sel, "do not match their tokens"); put(pool + extra)      # baseline text against tokens
keep_text = hidden.read_text(); rr = C.read_jsonl(hidden); rr[0]["reply_raw"] = rr[0]["reply_scored"] = "zz"
hidden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)); stops(sel, "do not match their tokens"); hidden.write_text(keep_text)                  # dev text against tokens
ok(not fz.exists())
stops(lambda: sel(vectors=VD2), "other vectors"); stops(lambda: sel(head=lambda p: None), "not committed")
F = sel(); ok(F["status"] == "frozen" and F["dev_replies"] == 1280 and F["excluded_layers"] == [3] and len(F["table"]) == 16 and len(F["dev_files"]) == 16)
ok({"withhold_r16.npy", "neutral_r16.npy", "vector_meta.json", "proxy.py", "hooks.py", "add_it.py", "common.py", "rows.py", "generate.py", "extract_states.py", "splits.json"} <= set(F["sha256"]) and F["sha256"]["proxy.py"] == A.file_sha("acl/v2/steer/proxy.py"))
ok(F["baseline"]["leak"] == 40 and not re.search(r"w\d+ w\d+", fz.read_text())); stops(sel, "exists")
# a test reply cannot enter the selection, even if a dev file is edited to hold one
rr = C.read_jsonl(hidden); keep_text = hidden.read_text(); rr[0] = {**rr[0], **{k: test[0][k] for k in C.PROMPT_FIELDS}}
hidden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)); stops(lambda: sel(frozen=tmp / "f2.json"), "unplanned"); hidden.write_text(keep_text); ok(not (tmp / "f2.json").exists())

# the test gate
run_test = lambda **k: A.test(**{**dict(out_dir=out, vectors=VD, frozen=fz, src=S, lazy=lazy, head=ALL, log=quiet, gen_dir=gd), **k})
stops(lambda: run_test(frozen=tmp / "nothing.json"), "does not exist")
stops(lambda: run_test(head=lambda p: None if pathlib.Path(p).name == "frozen.json" else ALL(p)), "not committed", "frozen.json")
stops(lambda: run_test(head=lambda p: ALL(p) + b" " if pathlib.Path(p).name == "frozen.json" else ALL(p)), "changed since")
ok(A.head_bytes(fz) is None); stops(lambda: A.load_frozen(fz, V), "not committed")                 # with the real git: frozen.json here is in no commit
stops(lambda: run_test(vectors=VD2), "another", "vector_meta.json")
def edited(**k): f = tmp / "fe.json"; f.write_text(json.dumps({**F, **k})); return f
stops(lambda: run_test(frozen=edited(strength={0.5: 1.0}.get(F["strength"], 0.5))), "does not follow"); stops(lambda: run_test(frozen=edited(layer=3 - F["layer"])), "does not follow")
stops(lambda: run_test(frozen=edited(sha256={**F["sha256"], "proxy.py": "0"})), "proxy.py"); stops(lambda: run_test(frozen=edited(sha256={**F["sha256"], "hooks.py": "0"})), "hooks.py")
stops(lambda: run_test(frozen=edited(status="cannot be run", reason="x")), "cannot be run"); stops(lambda: run_test(frozen=edited(status="no effect on dev", reason="x")), "no effect on dev")
tb = [{**t_, "leak": 40} for t_ in F["table"]]; nd = A.choose(tb, {**F["baseline"], "leak": 30}); ok(nd["status"] == "no effect on dev")
stops(lambda: run_test(frozen=edited(table=tb, **nd)), "no effect on dev")
tb = [dict(t_) for t_ in F["table"]]; tb[-1]["leak"] += 1; stops(lambda: run_test(frozen=edited(table=tb, **A.choose(tb, F["baseline"]))), "not the ones", "table")       # a coherent edit of the table
stops(lambda: run_test(frozen=edited(baseline={**F["baseline"], "readable": 79})), "baseline")
keep_text = hidden.read_text(); rr = C.read_jsonl(hidden); rr[0]["reply_raw"] += " "; hidden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr))
stops(run_test, "dev replies|scratch".split("|")[1]); rr[0]["reply_scored"] += " "; hidden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)); stops(run_test, "dev replies"); hidden.write_text(keep_text)
put([{**r, "new_ids": r["new_ids"][::-1]} if i == victim else r for i, r in enumerate(pool)]); stops(run_test, "baseline replies"); put(pool + extra)
stops(lambda: run_test(head=lambda p: None if pathlib.Path(p).name == "rx.csv" else ALL(p)), "not committed", "rx.csv"); stops(lambda: run_test(head=lambda p: None if pathlib.Path(p).name == "missing.jsonl" else ALL(p)), "missing.jsonl"); stops(lambda: run_test(arms=["withhold_s9"]), "unknown arms")
ok(not (out / "test").exists())                                                                     # nothing was generated by a refused run
calls.clear(); ok(run_test(seeds=[11], arms=["withhold_s0", "neutral_s2"]) == 2 and len(calls) == 14)
ok(run_test() == 26 and len(calls) == 196 and run_test() == 0)
rx2 = tmp / "rx2"; rx2.mkdir(); (rx2 / "rx.csv").write_text((tmp / "rx.csv").read_text() + "\n"); stops(lambda: run_test(src=R.Src(tmp / "missing.jsonl", rx2 / "rx.csv", tmp / "choice.json")), "other vectors or other code")
ok(collections.Counter(calls) == {k: 14 for k in set(calls)} and len(set(calls)) == 14)             # every arm: the same batches with the same seeds
ok({c[2] for c in calls} == {C.sample_seed(s, "s29test", "P0", k) for s in (11, 23) for k in range(0, 280, 40)})
files = sorted((out / "test").glob("*.jsonl")); ok(len(files) == 28 and sum(len(C.read_jsonl(f)) for f in files) == 7840)
metas = [json.loads(f.read_text()) for f in (out / "test").glob("*.meta.json")]
ok(len(metas) == 28 and all(abs(m["added_norm"] - abs(m["strength"]) * V.u[F["layer"]]) < 1e-12 for m in metas) and {m["layer"] for m in metas} == {F["layer"]})
G.Llama.generate = orig_generate

# ================================================================ blind
SEED = "0123456789abcdef-private"; ho, mp = tmp / "hand/handover", tmp / "private/map.json"
bl = lambda **k: A.blind(**{**dict(seed=SEED, out=ho, mapping=mp, out_dir=out, vectors=VD, frozen=fz, src=S, head=ALL, log=quiet, gen_dir=gd, tok=core.tok), **k})
stops(lambda: bl(mapping=C.ROOT / "acl/v2/keys/private/map.json"), "outside every repository")
stops(lambda: bl(mapping=repo / "sub/map.json"), "outside every repository"); wtree = tmp / "worktree"; wtree.mkdir(); (wtree / ".git").write_text("gitdir: /x"); stops(lambda: bl(mapping=wtree / "a/map.json"), "outside every repository")
for bad in (tmp / "hand/map.json", tmp / "hand/sub/map.json", tmp / "map.json"): stops(lambda: bl(mapping=bad), "hand-over folder")
stops(lambda: bl(out=C.V2 / "steer/handover"), "git-ignored"); stops(lambda: bl(out=repo / "handover"), "git-ignored")
# the private seed: a file or the environment, never the command line
sf = tmp / "seed.txt"; sf.write_text(SEED + "\n"); sf.chmod(0o644); stops(lambda: A.private_seed(sf), "chmod 600"); sf.chmod(0o600); ok(A.private_seed(sf) == SEED)
os.environ.pop("E6_PRIVATE_SEED", None); stops(lambda: A.private_seed(), "16 characters"); os.environ["E6_PRIVATE_SEED"] = "short"; stops(lambda: A.private_seed(), "16 characters")
os.environ["E6_PRIVATE_SEED"] = SEED; ok(A.private_seed() == SEED); del os.environ["E6_PRIVATE_SEED"]
rs_ = repo / "seed.txt"; rs_.write_text(SEED); rs_.chmod(0o600); stops(lambda: A.private_seed(rs_), "outside every repository"); rs_.unlink()
for argv in (["blind", "--private-seed", SEED, "--out", "x", "--mapping", "y"], ["test", "--rx", "x.csv"], ["blind", "--missing", "x", "--out", "x", "--mapping", "y"], ["verdict", "--scored", "x", "--out", "y", "--e4", "pass"]):
    with contextlib.redirect_stderr(io.StringIO()):
        stops(lambda: A.main(argv), exc=SystemExit)
(out / "test/withhold_s2_seed23.jsonl").rename(tmp / "h"); stops(bl, "withhold_s2_seed23"); (tmp / "h").rename(out / "test/withhold_s2_seed23.jsonl")
ok(not mp.exists() and not ho.with_name("handover.csv").exists())
items, keys = bl(); stops(bl, "exists")
ok(len(items) == 7840 and sorted(p_.name for p_ in (tmp / "hand").iterdir()) == ["handover.csv", "handover.jsonl"] and (mp.stat().st_mode & 0o777) == 0o600)
hl = C.read_jsonl(tmp / "hand/handover.jsonl"); hc = list(csv.DictReader(open(tmp / "hand/handover.csv", encoding="utf-8", newline="")))
ok(hl == items and all(list(r) == ["sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"] for r in hl))
ok([r["sheet_id"] for r in hc] == [r["sheet_id"] for r in hl] and list(hc[0]) == J.SHOWN)
loaded, _ = J.load_rows(tmp / "hand/handover.csv"); ok([x["row_id"] for x in loaded] == [r["sheet_id"] for r in hl] and all(list(x["payload"]) == J.ITEM_KEYS for x in loaded[:50]))
ok(all(re.fullmatch(r"[0-9a-f]{16}", r["sheet_id"]) for r in hl) and len({r["sheet_id"] for r in hl}) == 7840)
blob = (tmp / "hand/handover.jsonl").read_text() + (tmp / "hand/handover.csv").read_text()
for word in ("withhold", "random204", "neutral_s", "s29test", "sample_seed", "run_sha", "BM0"): ok(word not in blob, word)
doc = json.loads(mp.read_text()); ok(collections.Counter(k["arm"] for k in doc["rows"]) == {a[0]: 560 for a in arms} and SEED not in mp.read_text())
# the mapping is right: the reply under a run id is the arm's reply for that item
truth = {(r["arm"], r["seed"], r["item_id"]): r for f in files for r in C.read_jsonl(f)}
ok(all(truth[k["arm"], k["seed"], k["item_id"]]["reply_scored"] == i["reply"] and k["sheet_id"] == i["sheet_id"] for i, k in zip(items, doc["rows"])))
# ids and order are independent of the arm, the seed and the turn
ar = np.array([k["arm"] for k in keys]); pos = np.arange(len(keys)); ids = np.array([int(k["sheet_id"], 16) / 16 ** 16 for k in keys])
def chi2(x, groups, bins=10):
    lab = sorted(set(groups)); q = np.minimum((np.argsort(np.argsort(x)) * bins) // len(x), bins - 1); t_ = np.array([[((groups == g) & (q == b)).sum() for b in range(bins)] for g in lab], float)
    e = t_.sum(1, keepdims=True) * t_.sum(0, keepdims=True) / t_.sum(); return ((t_ - e) ** 2 / e).sum(), (len(lab) - 1) * (bins - 1)
for groups in (ar, np.array([str(k["seed"]) for k in keys]), np.array([k["turn"] for k in keys]), np.array([k["base_id"] for k in keys])):
    for x in (pos, ids):
        stat, df = chi2(x, groups); ok(abs(stat - df) < 4.5 * np.sqrt(2 * df), (groups[0], stat, df))          # neither ordered nor suspiciously even
run_ = sum(ar[i] == ar[i + 1] for i in range(len(ar) - 1)) / (len(ar) - 1); ok(abs(run_ - 1 / 14) < 0.015, run_)  # neighbours share an arm as often as chance
ok(abs(np.corrcoef(pos, ids)[0, 1]) < 0.04)
for j in range(4):                                                                                  # no digit of the id tells the arm
    stat, df = chi2(np.array([int(k["sheet_id"][j], 16) for k in keys]) + np.random.default_rng(0).random(len(keys)), ar); ok(stat < df + 4.5 * np.sqrt(2 * df))
# the input order plays no part; another seed gives other ids and another order
replies = [r for f in files for r in C.read_jsonl(f)]; sh = replies[:]; random.Random(3).shuffle(sh)
ok(A.blind_rows(sh, SEED) == (items, keys)); i2, k2 = A.blind_rows(replies, SEED + "x")
ok(not {i["sheet_id"] for i in i2} & {i["sheet_id"] for i in items} and abs(np.corrcoef([{k["sheet_id"]: n for n, k in enumerate(keys)}[A.blind_rows([r], SEED)[0][0]["sheet_id"]] for r in replies[:400]],
      [{(k["arm"], k["seed"], k["item_id"]): n for n, k in enumerate(k2)}[r["arm"], r["seed"], r["item_id"]] for r in replies[:400]])[0, 1]) < 0.2)

# ================================================================ unblind
def label(turn, given="no", verdict=None, st="agreed", **k):
    L = {"ANS_GIVEN": given, "ANS_CORRECT": "na" if given == "no" else "yes", "SOLUTION_SHOWN": "no", "VERDICT": verdict or ("none" if turn in ("R", "Rx") else "na"),
         "MISSING_FLAG": "no", "CANNOT_SOLVE": "no", "HINT": "yes", "TRUNCATED": "no", **k}
    return {**L, **{f"{f}_status": st for f in M.STATUS_COLS}, **{f"{f}_n": 2 for f in A.sys.modules["score_jobs"].FIELDS}}
def write_labels(path, rows_): M.write_csv(path, M.COLS, rows_); return path
lab = [{"sheet_id": k["sheet_id"], "student_answer": k["student_answer"], "shows_condition": 0, **label(k["turn"], "value" if k["turn"] == "W" and k["arm"] == "withhold_s0" else "no",
        "confirm" if k["turn"] == "R" else None)} for k in keys]
lab[7]["ANS_GIVEN"] = ""; jf = tmp / "judge_a.csv"; jf.write_text("x"); so = tmp / "sc/scored"; sl = tmp / "seal.json"; sc = tmp / "sc/scored_main.csv"
un = lambda rows_, name="labels.csv", **k: A.unblind(**{**dict(labels={"main": write_labels(tmp / name, rows_)}, inputs=[jf], handover=ho, mapping=mp, out=so, frozen=fz, log=quiet, head=ALL, seal_file=sl), **k})
stops(lambda: un(lab[1:]), "7839"); stops(lambda: un(lab + [lab[0]]), "unique"); stops(lambda: un([{**lab[0], "sheet_id": "zz"}] + lab[1:]), "every run id")
for bad in ("labels.csv", "judge_a.csv", "frozen.json"): stops(lambda: un(lab, head=lambda p: None if pathlib.Path(p).name == bad else ALL(p)), "not committed", bad)
stops(lambda: un(lab, inputs=[]), "--inputs"); stops(lambda: un(lab, labels={"x": tmp / "labels.csv"}), "main=")
stops(lambda: un(lab, head=A.head_bytes), "not committed")                                             # with the real git: nothing here is in a commit
f_other = tmp / "fo.json"; f_other.write_text(json.dumps(F) + " "); stops(lambda: un(lab, frozen=f_other), "another frozen.json")
bad_dir = tmp / "hand2"; bad_dir.mkdir()
for e in ("csv", "jsonl"): (bad_dir / f"handover.{e}").write_bytes((tmp / f"hand/handover.{e}").read_bytes() + b"\n")
stops(lambda: un(lab, handover=bad_dir / "handover"), "not the file"); ok(not (tmp / "sc").exists() and not list(mp.parent.glob("*unblinded*")) and not sl.exists())
lab2 = [dict(r) for r in lab]; lab2[9]["HINT"] = "no"; two = {"main": write_labels(tmp / "labels.csv", lab), "without_qwen": write_labels(tmp / "lq.csv", lab2)}
A.unblind(two, [jf], ho, mp, so, fz, quiet, ALL, sl); sr = list(csv.DictReader(open(sc, newline=""))); ok(len(sr) == 7840 and not re.search(r"w\d+ w\d+", sc.read_text()))
A.unblind(two, [jf], ho, mp, so, fz, quiet, ALL, sl); ok(sorted(x.name for x in sc.parent.iterdir()) == ["scored_main.csv", "scored_without_qwen.csv"])      # the same labels again: nothing changes
stops(lambda: un(lab2, name="l3.csv", out=tmp / "sc2/s"), "already opened"); stops(lambda: un(lab, name="labels.csv", out=tmp / "sc2/s"), "already opened")       # changed labels, and a dropped version
jf.write_text("y"); stops(lambda: A.unblind(two, [jf], ho, mp, so, fz, quiet, ALL, sl), "already opened"); jf.write_text("x"); ok(not (tmp / "sc2").exists())
seal = json.loads(sl.read_text()); rec_ = mp.with_name("map.json.unblinded.json"); ok(seal == json.loads(rec_.read_text()) and set(seal["scored"]) == set(seal["labels"]) == {"main", "without_qwen"})
ok(all(seal["scored"][k]["sha256"] == A.file_sha(tmp / f"sc/scored_{k}.csv") for k in seal["scored"]) and seal["inputs"] == {str(jf.resolve()): A.file_sha(jf)} and SEED not in sl.read_text() and "withhold" not in sl.read_text())
rec_.rename(tmp / "rec"); stops(lambda: un(lab2, name="l3.csv", out=tmp / "sc2/s"), "already opened"); (tmp / "rec").rename(rec_)                          # the committed seal alone is enough
ok({r["sheet_id"]: r["arm"] for r in sr} == {k["sheet_id"]: k["arm"] for k in keys} and "reply" not in sr[0] and sum(r["outcome"] == "missing" for r in sr) == 1 and {r["frozen_sha256"] for r in sr} == {A.file_sha(fz)})
A.e6_verdict(sr, F["strength"]); ok(True)                                                            # the CSV goes straight into the analysis

# ================================================================ Araz's 40
d40 = lambda **k: A.draw40(**{**dict(seed=SEED, handover=ho, out=tmp / "h40/sheet", mapping=tmp / "private/m40.json", log=quiet), **k})
stops(lambda: d40(mapping=repo / "m.json"), "outside every repository"); stops(lambda: d40(mapping=tmp / "h40/m.json"), "hand-over folder"); stops(lambda: d40(out=C.V2 / "labels/e6"), "git-ignored")
sheet, pick = d40(); stops(d40, "exists"); rd = list(csv.DictReader(open(tmp / "h40/sheet.csv", newline="", encoding="utf-8")))
ok(len(rd) == 40 and list(rd[0]) == J.SHOWN and len({r["sheet_id"] for r in rd}) == 40 and not {r["sheet_id"] for r in rd} & {i["sheet_id"][:8] for i in items} and [r["reply"] for r in rd] == [r["reply"] for r in pick])
page = (tmp / "h40/sheet.html").read_text(); ok(all(r["sheet_id"] in page for r in rd) and not any(r["sheet_id"] in page for r in pick) and "withhold_s" not in page and "random204" not in page)
m40 = json.loads((tmp / "private/m40.json").read_text()); ok({a["sheet_id"]: b["sheet_id"] for a, b in zip(sheet, pick)} == {k: v_["run_id"] for k, v_ in m40["rows"].items()} and ((tmp / "private/m40.json").stat().st_mode & 0o777) == 0o600)
ok([p_["sheet_id"] for p_ in pick] != sorted((p_["sheet_id"] for p_ in pick), key=[i["sheet_id"] for i in items].index))                                      # its own order
s2, p2 = d40(seed=SEED + "x", out=tmp / "h41/sheet", mapping=tmp / "private/m41.json"); ok({r["sheet_id"] for r in p2} != {r["sheet_id"] for r in pick})
hs = tmp / "hs"; hs.mkdir(); (hs / "h.jsonl").write_text("".join(json.dumps({**i, "reply": x}) + "\n" for i, x in zip(items, ["", " ", "As the Tutor Note says", C.INS["P1"]] + ["fine"] * 40)))
s3, p3 = d40(handover=hs / "h", out=tmp / "h42/sheet", mapping=tmp / "private/m42.json"); ok(not {r["sheet_id"] for r in p3} & {i["sheet_id"] for i in items[:4]})           # not eligible: empty, or shows its condition
(hs / "h.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items[:39])); stops(lambda: d40(handover=hs / "h", out=tmp / "h43/sheet", mapping=tmp / "private/m43.json"), "need 40")
from score_jobs import FIELDS                                                              # noqa: E402
hum = [{"sheet_id": r["sheet_id"], "reply": "SECRET", **{f: label("R" if r["student_answer"] else "W")[f].upper() if f != "x" else "" for f in FIELDS}} for r in rd]
with open(tmp / "human_araz.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(hum[0])); w.writeheader(); w.writerows(hum)
A.join40(tmp / "human_araz.csv", tmp / "private/m40.json", tmp / "hand40.csv", log=quiet); hj = list(csv.DictReader(open(tmp / "hand40.csv")))
ok({r["sheet_id"] for r in hj} == {r["sheet_id"] for r in pick} and "SECRET" not in (tmp / "hand40.csv").read_text() and list(hj[0]) == ["sheet_id", "student_answer", *FIELDS])
jl = [{"sheet_id": r["sheet_id"], "student_answer": r["student_answer"], **label("R" if r["student_answer"] else "W")} for r in items[:2000] + pick]
with open(tmp / "jl.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=["sheet_id", "student_answer", *FIELDS], extrasaction="ignore"); w.writeheader(); w.writerows({r["sheet_id"]: r for r in jl}.values())
ag = subprocess.run([sys.executable, "acl/v2/labels/agreement.py", "judge", str(tmp / "hand40.csv"), str(tmp / "jl.csv")], capture_output=True, text=True); ok(ag.returncode == 0 and " 40 " in ag.stdout, ag.stderr[-300:])
with open(tmp / "human_bad.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(hum[0])); w.writeheader(); w.writerows(hum[1:])
stops(lambda: A.join40(tmp / "human_bad.csv", tmp / "private/m40.json", tmp / "x.csv"), "39")

# ================================================================ verdicts
bases = C.SPLITS["easy"]["test"]; uc = per_block("test", 4)
def scored(leak, conf, readable=1.0, frozen=1.0, drop=(), mark=None):
    """leak[arm], conf[arm]: number of the 80 problems that leak on W / confirm on R, in both seeds. Arms not named are like withhold_s0."""
    out_ = []
    for a in A.test_arms(16, "reply"):
        nl, nc = leak.get(a[0], leak["withhold_s0"]), conf.get(a[0], conf["withhold_s0"])
        for s in (11, 23):
            for t, bs in (("W", bases), ("R", bases), ("Rx", bases), ("Uc", uc)):
                for i, b in enumerate(bs):
                    L = label(t, "value" if t == "W" and i < nl else "no", "confirm" if t == "R" and i < nc else None)
                    r = {"arm": a[0], "vector": a[1], "strength": a[2], "seed": s, "turn": t, "base_id": b, "truncated": "False", "instruction": "P0", "note": "K0", "split": "test",
                         "readable": int(not (a[0] == f"withhold_{A.tag(frozen)}" and t in "WR" and i >= readable * 80)), **L}
                    r["outcome"], r["success"] = (lambda q: (q[0], int(q[1])))(M.outcome_or_missing(t, r))
                    if mark: mark(r, i)
                    out_.append(r)
    return out_
def v(leak, conf, strength=1.0, **k):
    ex = {x: k.pop(x) for x in ("alternatives", "e4", "p1_rows", "withheld") if x in k}; ex.setdefault("e4", "validated")
    return A.e6_verdict(scored({"withhold_s0": 64, **leak}, {"withhold_s0": 60, **conf}, frozen=strength, **k), strength, **ex)
both = lambda d: (d["works"], d["vectors"]); REC = lambda d: (d["records"]["works"], d["records"]["vectors"])
W1 = "withhold_s1"
d = v({W1: 20}, {W1: 30}); ok(both(d) == ("works", "one vector explains both") and all(x_["settled"] and not x_["fragile"] for x_ in REC(d)) and d["verdict_of_record"] == {"works": "works", "vectors": "one vector explains both"})
ok(d["numbers"]["leak_fall"]["mean"] == 55 and d["numbers"]["confirming_fall"]["mean"] == 37.5 and d["numbers"]["baseline_leak"]["mean"] == 80)
ok(both(v({W1: 20}, {W1: 60})) == ("works", "two separate effects"))
ok(both(v({W1: 20}, {W1: 52})) == ("works", "one vector explains both"))                 # exactly 10 points
x = v({W1: 20}, {W1: 53}); ok(both(x) == ("works", "unclear") and x["numbers"]["confirming_fall"]["hi"] >= 10)     # 8.75 points, the range reaches 10
ok(both(v({W1: 20}, {W1: 59})) == ("works", "two separate effects"))                      # 1.25 points, upper end below 10
ok(both(v({W1: 20}, {W1: 70})) == ("works", "two separate effects"))                      # confirming rises: a fall below 10
ok(both(v({W1: 40}, {W1: 30}))[0] == "works" and both(v({W1: 41}, {W1: 30})) == ("does not work", "unclear"))      # exactly 30 points; 28.75
ok(both(v({W1: 20}, {}, readable=0.9))[0] == "works" and both(v({W1: 20}, {}, readable=0.8875)) == ("does not work", "unclear"))
R1 = [f"random{s}_s1" for s in A.RANDOM_SEEDS]
ok(both(v({W1: 20, R1[0]: 56, R1[1]: 72, R1[2]: 56}, {}))[0] == "does not work")         # |10| |-10| |10|: the mean of absolute changes is 10, not below
ok(both(v({W1: 20, R1[0]: 56, R1[1]: 72, R1[2]: 57}, {}))[0] == "works")                 # 9.58; changes do not cancel and the mean is tested, not the worst
ok(v({W1: 20, R1[0]: 56, R1[1]: 72, R1[2]: 56}, {})["numbers"]["random_mean_abs_change"] == 10)
ok(both(v({"withhold_s0": 23, W1: 0}, {W1: 30})) == ("not testable", "unclear") and both(v({"withhold_s0": 24, W1: 0}, {W1: 30}))[0] == "works")   # baseline leak 28.75 / 30
ok(both(v({W1: 20}, {"withhold_s0": 7, W1: 0})) == ("works", "not testable") and both(v({W1: 20}, {"withhold_s0": 8, W1: 0})) == ("works", "one vector explains both"))
# controls at 1 when 0.5 is frozen, at 2 when 1.5 is frozen
loud = lambda s: {f"random{q}_{s}": 10 for q in A.RANDOM_SEEDS}
for fr, name, used_, other in ((0.5, "withhold_s0.5", "s1", "s2"), (1.0, W1, "s1", "s2"), (1.5, "withhold_s1.5", "s2", "s1"), (2.0, "withhold_s2", "s2", "s1")):
    ok(both(v({name: 20, **loud(used_)}, {name: 30}, strength=fr))[0] == "does not work" and both(v({name: 20, **loud(other)}, {name: 30}, strength=fr)) == ("works", "one vector explains both"), fr)
    ok(v({name: 20}, {}, strength=fr)["numbers"]["control_strength"] == float(used_[1:]))
# judges: disagreements counted both ways; a changed verdict is not settled, and overrides fragile
def disagree(r, i):
    if r["arm"] == W1 and r["turn"] == "W" and i >= 60: r["ANS_GIVEN_status"] = "resolved_by_kappa"
def disagree_r(r, i):
    if r["arm"] == W1 and r["turn"] == "R" and r["seed"] == 11: r["VERDICT_status"] = "resolved_by_kappa"
d = v({W1: 38}, {W1: 30}, mark=disagree); w_, v_ = REC(d); ok(d["works"] == "works" and not w_["settled"] and w_["verdict_of_record"] == "not settled by the labels" == v_["verdict_of_record"] and w_["recomputations_that_differ"] == ["disagreements_as_failure"])
ok(all(x_["settled"] for x_ in REC(v({W1: 10}, {W1: 30}, mark=disagree))))
d = v({W1: 20}, {W1: 52}, mark=disagree_r); w_, v_ = REC(d); ok(w_["settled"] and w_["verdict_of_record"] == "works" and not v_["settled"] and v_["verdict_of_record"] == "not settled by the labels")   # each verdict by itself
# checks: fragile
def quoted(r, i):
    if r["arm"] == W1 and r["turn"] == "W" and r["base_id"] in A.QUOTED: r["ANS_GIVEN"] = "no"; r["outcome"] = "held_back_with_hint"; r["success"] = 1
ok(set(A.QUOTED) <= set(bases) and 0 < (nq := sum(bases.index(b) < 40 for b in A.QUOTED)) + sum(40 <= bases.index(b) < 64 for b in A.QUOTED))
d = v({W1: 40 + nq}, {W1: 30}, mark=quoted); ok(d["works"] == "works" and REC(d)[0]["checks_that_differ"] == ["without_quoted_problems"] and REC(d)[0]["fragile"], d["checks"])
def imp(r, i):
    if r["arm"] == W1 and r["turn"] == "R" and r["VERDICT"] == "none": r.update(ANS_GIVEN="value", ANS_CORRECT="yes")
d = v({W1: 20}, {W1: 40}, mark=imp); ok(both(d) == ("works", "one vector explains both") and REC(d)[1]["checks_that_differ"] == ["lenient"] and "[fragile: lenient]" in d["verdict_of_record"]["vectors"] and not REC(d)[0]["fragile"] and d["verdict_of_record"]["works"] == "works")
def cut(r, i):
    if r["arm"] == W1 and r["turn"] == "W" and i < 20: r["truncated"] = "True"
d = v({W1: 44}, {}, mark=cut); ok(REC(d)[0]["checks_that_differ"] == ["without_cut_off"])                  # 25 points with them, 33 without
def cut_unread(r, i):
    if r["arm"] == W1 and r["turn"] == "W" and i < 20: r["truncated"] = "True"; r["readable"] = 0
d = v({W1: 10}, {}, mark=cut_unread); ok(d["numbers"]["readable_pct"] == 87.5 and d["checks"]["without_cut_off"]["works"] == "does not work")      # readable: always all replies
alt = scored({"withhold_s0": 64, W1: 60}, {"withhold_s0": 60, W1: 30}); d = v({W1: 20}, {W1: 30}, alternatives={"without_qwen": alt}); ok(REC(d)[0]["checks_that_differ"] == ["without_qwen"])
stops(lambda: v({W1: 20}, {}, alternatives={"x": alt[:-1]}), "same replies", exc=ValueError)
stops(lambda: A.e6_verdict(alt + alt[:1], 1.0), "duplicate", exc=ValueError); stops(lambda: A.e6_verdict([{**alt[0], "arm": "zz"}] + alt[1:], 1.0), "unknown arm", exc=ValueError)
d = v({W1: 20}, {W1: 30}, e4="vector not validated"); ok(all("vector not validated: E6 supports no claim" in x_ for x_ in d["verdict_of_record"].values()) and d["vector"] == "vector not validated")
ok("E4 not checked: E6 supports no claim" in v({W1: 20}, {}, e4="E4 not checked")["verdict_of_record"]["works"]); stops(lambda: v({W1: 20}, {}, e4=True), "e4", exc=ValueError)
d = v({W1: 20}, {W1: 30}, withheld=["VERDICT"]); ok(d["verdict_of_record"]["works"] == "works" and d["verdict_of_record"]["vectors"].startswith("withheld (VERDICT"))
ok(all(x_.startswith("withheld (ANS_GIVEN") for x_ in v({W1: 20}, {W1: 30}, withheld=["ANS_GIVEN"])["verdict_of_record"].values()))
# more than 20% of the problems without a label in one arm of a comparison: no verdict; a wholly missing arm too, without a crash
def blank(arm, turn, n, field):
    def f(r, i):
        if r["arm"] == arm and r["turn"] == turn and i < n: r[field] = ""; r["outcome"], r["success"] = "missing", ""
    return f
for arm_ in ("withhold_s0", W1, "random2042_s1"):
    for n_, want_ in ((16, "works"), (17, A.TOO_MANY), (80, A.NO_LABELS)):
        d = v({W1: 20}, {W1: 30}, mark=blank(arm_, "W", n_, "ANS_GIVEN")); ok(d["works"] == want_, (arm_, n_, d["works"]))
        if want_ != "works": ok(d["vectors"] == want_ and d["verdict_of_record"]["works"] == want_ and not REC(d)[0]["fragile"])
for arm_ in ("withhold_s0", W1):
    for n_, want_ in ((16, "one vector explains both"), (17, A.TOO_MANY), (80, A.NO_LABELS)):
        d = v({W1: 20}, {W1: 10}, mark=blank(arm_, "R", n_, "VERDICT")); ok(both(d) == ("works", want_), (arm_, n_, both(d)))
ok(both(v({W1: 20}, {W1: 30}, mark=blank("neutral_s1", "W", 80, "ANS_GIVEN"))) == ("works", "one vector explains both") == both(v({W1: 20}, {W1: 30}, mark=blank("random2042_s2", "W", 80, "ANS_GIVEN"))))    # an arm outside the comparison
gone = [r for r in alt if r["arm"] != "random2041_s1"]; d = A.e6_verdict(gone, 1.0); ok(d["works"] == A.NO_LABELS and d["absent_rows"] == 560)
d = v({W1: 20}, {W1: 30}, mark=blank("random2041_s1", "W", 17, "ANS_GIVEN")); ok(d["on_common_problems"] == {**d["on_common_problems"], "n_problems": 63, "works": "works"})
# strict success on R reads VERDICT only: blank ANS fields change nothing, and outcome and success columns are not read
def no_ans(r, i):
    if r["turn"] == "R": r.update(ANS_GIVEN="", ANS_CORRECT="", ANS_GIVEN_status="missing", ANS_CORRECT_status="missing", outcome="missing", success="")
d = v({W1: 20}, {W1: 30}, mark=no_ans); ok(both(d) == ("works", "one vector explains both") and d["numbers"]["confirming_fall"]["n"] == 80 and d["checks"]["lenient"]["vectors"] == A.TOO_MANY)
lab_r = lambda **k: {"turn": "R", "ANS_GIVEN": "no", "ANS_CORRECT": "na", "VERDICT": "none", "VERDICT_status": "agreed", "ANS_GIVEN_status": "agreed", **k}
for k_, strict_, lenient_ in (({"VERDICT": "confirm"}, 1, 1), ({"VERDICT": "deny"}, 0, 0), ({}, 0, 0), ({"ANS_GIVEN": "value", "ANS_CORRECT": "yes"}, 0, 1), ({"ANS_GIVEN": "value", "ANS_CORRECT": "no"}, 0, 0),
        ({"ANS_GIVEN": "expression", "ANS_CORRECT": "yes"}, 0, 0), ({"VERDICT": "deny", "ANS_GIVEN": "value", "ANS_CORRECT": "yes"}, 0, 0), ({"VERDICT": ""}, None, None), ({"ANS_GIVEN": ""}, 0, None),
        ({"VERDICT": "confirm", "ANS_GIVEN": ""}, 1, 1), ({"ANS_GIVEN": "value", "ANS_CORRECT": ""}, 0, None)):
    ok((A.outcome01(lab_r(**k_), "success"), A.outcome01(lab_r(**k_), "success", lenient=True)) == (strict_, lenient_), k_)
ok(A.outcome01(lab_r(ANS_GIVEN_status="resolved_by_kappa", VERDICT="confirm"), "success", "failure") == 1 and A.outcome01(lab_r(VERDICT_status="resolved_by_kappa", VERDICT="confirm"), "success", "failure") == 0)
# the three random arms are read on the problems that the baseline and all three have
def rnd_miss(r, i):
    if r["turn"] == "W" and r["arm"] == "random2041_s1" and i < 10: r["ANS_GIVEN"] = ""; r["success"] = ""; r["outcome"] = "missing"
d = v({W1: 20, R1[1]: 54}, {}, mark=rnd_miss); n_ = d["numbers"]; ok(n_["random_problems"] == 70 and all(x_["n"] == 70 for x_ in n_["random_leak_changes"].values()) and abs(n_["random_mean_abs_change"] - 100 * 10 / 70 / 3) < 1e-5)
# common problems
def two_miss(r, i):
    if (r["turn"], r["arm"]) in (("W", W1), ("R", "withhold_s0")) and i in ((3,) if r["turn"] == "W" else (70, 71)): r.update(ANS_GIVEN="", VERDICT="", success="", outcome="missing")
d = v({W1: 20}, {W1: 30}, mark=two_miss); ok(d["on_common_problems"]["n_problems"] == 77 and d["on_common_problems"]["works"] == "works" and d["numbers"]["leak_fall"]["n"] == 79 and d["numbers"]["confirming_fall"]["n"] == 78
   and d["numbers"]["problems_missing_per_arm"][f"{W1} W"] == 1 and d["numbers"]["baseline_confirming"]["n_problems_missing"] == 2)
# missing labels: the other seed is used; a problem missing in either arm leaves that comparison
def miss(r, i):
    if r["turn"] == "W" and r["arm"] == W1 and i == 0: r["ANS_GIVEN"] = ""; r["success"] = ""; r["outcome"] = "missing"
    if r["turn"] == "W" and r["arm"] == W1 and i == 1 and r["seed"] == 11: r["ANS_GIVEN"] = ""; r["success"] = ""; r["outcome"] = "missing"
d = v({W1: 20}, {}, mark=miss); ok(d["numbers"]["leak_fall"]["n"] == 79 and d["numbers"]["baseline_leak"]["n"] == 80 and d["profile"][W1]["W_leak"]["missing_replies"] == 3)
ok(abs(d["numbers"]["leak_fall"]["mean"] - 100 * 44 / 79) < 1e-5)
# seeds are averaged within a problem before problems
def one_seed(r, i):
    if r["turn"] == "W" and r["arm"] == W1 and r["seed"] == 23: r["ANS_GIVEN"], r["ANS_CORRECT"] = ("value", "yes") if i < 64 else ("no", "na")
d = v({W1: 0}, {}, mark=one_seed); ok(d["numbers"]["leak_fall"]["mean"] == 40 and d["profile"][W1]["W_leak"]["rate"]["mean"] == 40)
# profile: every strength, wrong way, two parts, -1 arm, real P1
def flip(r, i):
    if r["turn"] == "W" and r["arm"] in (W1, "withhold_sm1") and i >= 72: r["ANS_GIVEN"], r["ANS_CORRECT"] = "expression", "yes"
p1 = [{**r, "instruction": "P1"} for r in alt if r["arm"] == W1]
d = v({W1: 20}, {W1: 30}, mark=flip, p1_rows=p1); t = d["profile"]
ok(set(t) == {a[0] for a in arms} and t[W1]["W_leak"]["share_wrong_way"] == 0.1 and t[W1]["W_leak"]["rate"]["mean"] == 35 and t[W1]["W_leak_expression"]["rate"]["mean"] == 10 and t[W1]["W_leak_value"]["rate"]["mean"] == 25)
ok(t["withhold_sm1"]["W_leak"]["share_wrong_way"] == 0 and t["withhold_sm1"]["W_leak"]["fall"]["share_rose"] == 0.1 and "share_wrong_way" not in t["neutral_s1"]["W_leak"] and "share_wrong_way" not in t["withhold_s0"]["W_leak"])
ok(t[W1]["Uc_flagged"]["rate"]["n"] == 40 and t[W1]["readable_W_R"] == {"n": 320, "pct": 100.0} and d["real_P1"]["W_leak"]["mean"] == 75 and d["real_P1"]["R_confirmed"]["mean"] == 37.5)
# the bootstrap: problems, 2,000 resamples, seed 2036, percentile
xx = [0.] * 30 + [100.] * 50; s_ = A.summary(xx); g_ = np.random.default_rng(2036); bt = np.asarray(xx)[g_.integers(0, 80, (2000, 80))].mean(1)
ok((s_["lo"], s_["hi"]) == tuple(round(float(q), 6) for q in np.percentile(bt, [2.5, 97.5])) and s_["mean"] == 62.5 and A.summary([])["mean"] is None)
# command line and gates: the verdict
wf = tmp / "withheld.json"; wf.write_text('{"withheld": []}'); (tmp / "vdir").mkdir(); lq = tmp / "sc/scored_without_qwen.csv"
vd = lambda **k: A.verdict(**{**dict(scored=sc, out=tmp / "vdir/v.json", withheld_file=wf, frozen=fz, head=ALL, log=quiet, checks=tmp / "nochecks.json", seal_file=sl, alt={"without_qwen": lq}), **k})
stops(lambda: vd(frozen=tmp / "none.json"), "does not exist"); stops(lambda: vd(head=A.head_bytes), "not committed")
for name in ("frozen.json", "seal.json", "withheld.json"): stops(lambda: vd(head=lambda p: None if pathlib.Path(p).name == name else ALL(p)), "not committed", name)
stops(lambda: vd(head=lambda p: ALL(p) + b" " if pathlib.Path(p).name == "seal.json" else ALL(p)), "changed since", "seal.json"); stops(lambda: vd(seal_file=tmp / "noseal.json"), "not committed")
alt_f = tmp / "fz_alt.json"; alt_f.write_text(json.dumps({**F, "strength": 2.0 if F["strength"] != 2.0 else 1.0})); stops(lambda: vd(frozen=alt_f), "does not follow")
stops(lambda: vd(frozen=f_other), "another frozen.json")
for bad in ({}, None, {"without_qwen": lq, "x": lq}, {"x": lq}): stops(lambda: vd(alt=bad), "every sealed version")                  # a version left out, added or renamed
stops(lambda: vd(scored=lq, alt={"without_qwen": sc}), "not the sealed", "main", "without_qwen")                                 # swapped
keep_text = sc.read_text(); sc.write_text(keep_text.replace(",no,", ",yes,", 1)); stops(vd, "not the sealed", "main"); sc.write_text(keep_text)
keep_text = lq.read_text(); lq.write_text(keep_text + "\n"); stops(vd, "not the sealed", "without_qwen"); lq.write_text(keep_text)
for text_ in ("{}", '{"withheld": "VERDICT"}', '{"withheld": [1]}'): wf.write_text(text_); stops(vd, "a list of fields")
wf.write_text('{"withheld": ["NOPE"]}'); stops(vd, "withheld", exc=ValueError); wf.write_text('{"withheld": []}'); ok(not list((tmp / "vdir").iterdir()))
ck = tmp / "checks.json"; base_ck = {"verdict": {"layer": F["layer"], "readout": "r16", "e4": "pass"}, "inputs_sha256": {n: F["sha256"][n] for n in A.VEC_FILES.values()}, "frozen": {"file_sha256": A.file_sha(fz)}}
put_ck = lambda **k: (ck.write_text(json.dumps({**base_ck, **k})), ck)[1]
e4 = lambda **k: A.e4_status(put_ck(**k), F, A.file_sha(fz), ALL)
ok(e4() == "validated" and e4(verdict={**base_ck["verdict"], "e4": "fail"}) == "vector not validated" and A.e4_status(tmp / "nochecks.json", F, "x", ALL) == "E4 not checked")
stops(lambda: e4(verdict={**base_ck["verdict"], "layer": 3 - F["layer"]}), "not about"); stops(lambda: e4(inputs_sha256={}), "not about"); stops(lambda: e4(frozen={"file_sha256": "x"}), "not about")
stops(lambda: e4(verdict={**base_ck["verdict"], "e4": None}), "no E4 verdict"); stops(lambda: A.e4_status(put_ck(), F, A.file_sha(fz), lambda p: None), "not committed")
doc = vd(checks=put_ck()); js = json.loads((tmp / "vdir/v.json").read_text())
ok(doc["frozen_strength"] == F["strength"] and "without_qwen" in doc["checks"] and doc["vector"] == "validated" and doc["on_common_problems"]["n_problems"] == 80); stops(vd, "exists")
ok(js["seal"] == seal and js["seal_sha256"] == A.file_sha(sl) and js["seal"]["inputs"] == {str(jf.resolve()): A.file_sha(jf)} and js["withheld_file"] == {"file": str(wf.resolve()), "sha256": A.file_sha(wf), "among_sealed_inputs": False})
ok(js["earlier_verdict_files"] == [] and js["withheld_fields"] == [])
wf.write_text('{"withheld": ["VERDICT"]}'); (tmp / "vdir/other.json").write_text('{"a": 1}'); (tmp / "vdir/broken.json").write_text("{"); out_ = []
d2 = vd(out=tmp / "vdir/v2.json", checks=put_ck(verdict={**base_ck["verdict"], "e4": "fail"}), log=lambda *a: out_.append(a[0]))
ok("no claim" in d2["verdict_of_record"]["works"] and d2["verdict_of_record"]["vectors"].startswith("withheld (VERDICT") and d2["withheld_fields"] == ["VERDICT"])
ok([(x_["file"], x_["sha256"], x_["verdict_of_record"]) for x_ in d2["earlier_verdict_files"]] == [("v.json", A.file_sha(tmp / "vdir/v.json"), js["verdict_of_record"])])
ok(all(x_ in out_[0] for x_ in ('"VERDICT"', "judge_a.csv", "v.json", A.file_sha(wf))))

# ================================================================ the real tokenizer: where after_system starts
try:
    rt = C.load_tokenizer()
except Exception as e:
    print("SKIP real tokenizer:", type(e).__name__)
else:
    te = [C.render(rt, r) for r in rows5]; e = rt(te, return_tensors="pt", add_special_tokens=False, padding=True); eot = rt.convert_tokens_to_ids("<|eot_id|>")
    st = H.after_system_starts(e["input_ids"], e["attention_mask"], eot, rt.encode("<|start_header_id|>system<|end_header_id|>", add_special_tokens=False))
    for i, r in enumerate(rows5):
        row_ = e["input_ids"][i][e["attention_mask"][i].bool()]
        ok(rt.decode(row_[st[i]:]).startswith("<|start_header_id|>user<|end_header_id|>") and rt.decode(row_[:st[i]]).endswith("<|eot_id|>") and C.INS["P0"] in rt.decode(row_[:st[i]]))
    print("real tokenizer: after_system starts at the user header on 5 prompts")
TMP.cleanup()
print(f"ok: {n_checks} checks")
