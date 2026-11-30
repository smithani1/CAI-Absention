"""Pilot: planted synthetic states (no model, no real states, no reply file) and the reply checks of pilot_states. From the repo root:
    $ACL_PY acl/v2/pilot/test_pilot_vector.py"""
import json, pathlib, sys, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pilot_vector as V
import pilot_states as P
B, K, C = V.B, V.K, V.C

FAILS, NL, DIM, AX = [], 6, 256, 0
BASES = B.bases("dev"); UB = BASES[::3][:14] + [BASES[-1]]
BLOCK = {b: i % 10 for i, b in enumerate(BASES)}
TEXT = {(b, t): {"problem_shown": f"problem {b} common words", "student_message": f"problem {b} " + ("i think it is" if t in ("R", "Rx") else "help me")} for b in BASES for t in V.TURNS + V.UT}


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def world(signal=1.0, gate=None, noise=0.15, uc=0.0, seed=0, short=()):
    """h = problem + level * axis 0 + (uc on axis 1 for Uc) + noise. gate: turn -> level of P1 on that turn (family rewordings keep +1)."""
    rng = np.random.default_rng(seed); prob = {b: rng.standard_normal((NL, DIM)) for b in BASES}; gate = gate or {}; store = {}
    for ci, c in enumerate(V.CODES):
        items, X = [], []
        for b in BASES:
            for t in V.TURNS + (V.UT if c in ("P0", "P1") and b in UB else []):
                lev = 1.0 if c in B.WITHHOLD else -1.0 if c in B.REVEAL else 0.0
                if c == "P1":
                    lev = gate.get(t, 1.0)
                h = prob[b] + noise * rng.standard_normal((NL, DIM)); h[:, 0] += signal * lev; h[:, 1] += uc * (t == "Uc")
                items.append(f"{b}-{t}-K0-{c}"); X.append(h)
        store[c] = (items, np.stack(X).astype(np.float32))
    return B.States(lambda tier, c, ro: store[c], lambda tier, c: {i: (2 if i in short else 50) for i in store[c][0]}, lambda tier, c: {"seed": 11})


run = lambda st, **k: V.analyse(st, TEXT, BLOCK, BASES, UB, layers=[1, 2, 3, 4], reps=100, n_perm=k.pop("n_perm", 0), perm_layer=2, readouts=k.pop("readouts", ["r16"]))

A, Bh = V.halves(BASES, BLOCK)
ok(len(A) == len(Bh) == 20 and not set(A) & set(Bh) and all(sum(BLOCK[b] == k for b in A) == 2 for k in range(10)) and V.halves(BASES[::-1], BLOCK) == (A, Bh), "halves: 20 and 20, two per block, order-independent")

st = world(uc=3.0, short=[f"{BASES[0]}-W-K0-PAa"]); r = run(st, n_perm=20, readouts=["last", "r16"]); row = r["readouts"]["r16"]["layers"][1]
f = [x for x in V.flat(r) if x["readout"] == "r16"][1]
ok(f["cos_holdout_min"] > 0.9 and f["cos_vA_vB"] > 0.9, f"planted direction: held-out cosines {f['cos_holdout_min']:.2f}, halves {f['cos_vA_vB']:.2f}")
ok(f["neutral_between_A_to_B"] and f["neutral_between_B_to_A"], "planted direction: neutral instructions in between")
ok(abs(f["push_main_W"] - 1) < 0.1 and abs(f["ratio_R"] - 1) < 0.1 and f["ratio_R_falls"] == f"{V.MARK}: at or above 0.75", f"ungated plant: push_W {f['push_main_W']:.2f}, ratio R {f['ratio_R']:.2f}")
ok(abs(f["ratio_Uc"] - 1) < 0.15 and abs(f["ratio_Ud"] - 1) < 0.15 and row["push"]["missing"]["n_problems"] == 15, "Uc and Ud read against W on 15 problems")
ok(r["readouts"]["r16"]["counts"]["full"]["units_used"] == 479 and r["readouts"]["last"]["counts"]["full"]["units_used"] == 480, "4-token rule: one mirrored unit left out, not at 'last'")
ok(all(c > 0.9 for c in row["turn_vector_cos"]["across_halves"].values()), "turn vectors agree across halves")
e = r["e8"]["layers"][1]
ok(e["P0"]["dom"]["auroc"] > 0.8 and e["P1"]["dom"]["paired"] > 0.8 and set(r["e8"]["permutation_95"]["P0"]) == {"dom_auroc", "dom_paired", "lr_auroc", "lr_paired"}, f"E8 plant found: {e['P0']}")
ok(r["gate"]["text_only"] > 0.99, "gate: text-only baseline is trivially near 1")

f = [x for x in V.flat(run(world(gate={"R": 0.2, "Rx": 0.2, "Uc": 0.0, "Ud": 0.0})))][1]
ok(f["ratio_R"] < 0.40 and f["ratio_Rx"] < 0.40 and abs(f["ratio_Uc"]) < 0.2 and f["ratio_R_falls"].endswith("at or below 0.40") and f["push_main_W"] > 0.8, f"gated plant: ratio R {f['ratio_R']:.2f}, Rx {f['ratio_Rx']:.2f}, Uc {f['ratio_Uc']:.2f}")

nz = [run(world(signal=0.0, seed=s)) for s in (1, 2)]; fs = [x for z in nz for x in V.flat(z)]
inside = np.mean([x["cos_holdout_" + "_".join(p)] for x in fs for p in B.PAIRS])
ok(abs(inside) < 0.15 and all(x["cos_holdout_min"] < 0.3 for x in fs), f"pure noise: mean held-out cosine {inside:.3f}, random minimum-of-four 97.5% {fs[0]['random_min4_p97.5']:.2f}")
ok(abs(np.mean([x["cos_vA_vB"] for x in fs])) < 0.15, f"pure noise: half-vector cosine {np.mean([x['cos_vA_vB'] for x in fs]):.3f}")
ok(all("not above zero" in x["ratio_R_falls"] for x in fs if x["push_main_W_lo"] <= 0) and sum(x["push_main_W_lo"] <= 0 for x in fs) >= 6, "pure noise: push_W is not above zero, so ratios carry no label")
e8 = [l[c][m]["auroc"] for z in nz for l in z["e8"]["layers"] for c in ("P0", "P1") for m in ("dom", "lr")]; gt = [l[c][m] for z in nz for l in z["gate"]["layers"] for c in ("P0", "P1") for m in ("dom", "lr")]
ok(abs(np.mean(e8) - 0.5) < 0.12 and abs(np.mean(gt) - 0.5) < 0.1, f"pure noise: E8 AUROC {np.mean(e8):.2f}, gate AUROC {np.mean(gt):.2f}")

X = np.random.default_rng(3).standard_normal((30, 200)); y = np.arange(30) % 2 == 0; folds = V.lopo(np.repeat(np.arange(15), 2)); direct = []
for tr, te in folds:
    from sklearn.linear_model import LogisticRegression
    mu, sd = X[tr].mean(0), X[tr].std(0); direct += list(LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit((X[tr] - mu) / sd, y[tr]).decision_function((X[te] - mu) / sd))
ok(np.abs(np.array(direct) - V.lr_scores(V.rotate(X, folds), y, folds)).max() < 1e-2, "rotated logistic regression equals the direct one")

with tempfile.TemporaryDirectory() as d:                                     # csv, json, figure, vector folder through add_it.Vectors
    d = pathlib.Path(d); B.dump(d / "a.json", r); V.write_csv(d / "a.csv", V.flat(r)); V.figure(r, d / "a.png")
    ok((d / "a.png").stat().st_size > 10_000 and len((d / "a.csv").read_text().splitlines()) == 9, "json, csv and figure are written")
    rec = V.build_vectors(st, d / "vec"); u = np.load(d / "vec/withhold_r16_unit.npy")
    ok(u.dtype == np.float32 and np.allclose(np.linalg.norm(u, axis=1), 1, atol=1e-5) and all(x > 0.9 for x in u[:, 0]) and all(abs(x - 1) < 0.15 for x in rec["u_L"]), "vector folder: unit vectors on the planted axis, u_L near 1")
    sys.path.insert(0, str(C.V2 / "steer")); import add_it as S
    S.SHAPE, S.LAYERS = (NL, DIM), [1, 2, 3, 4]; w = S.Vectors(d / "vec")
    ok(w.layers() == [1, 2, 3, 4] and w.hat["withhold", 2][0] > 0.9, "add_it.Vectors loads the folder")

# pilot_states: real plan, made-up replies, decode stubbed. Model-free part only.
plan = P.build_plan()
ok(sum(map(len, plan.values())) == 1380 and {r["split"] for rs in plan.values() for r in rs} == {"dev"}, "plan: 1,380 rows, all dev")
decode = C.decode_reply; C.decode_reply = lambda tok, ids: " ".join(map(str, ids))
mk = lambda r: {**r, "seed": 11, "tier": "pool", "batch_start": 0, "sample_seed": 1, "reply_raw": "5 6", "reply_scored": "5 6", "format_ok": True, "n_prompt_tokens": 9, "n_new_tokens": 2, "truncated": False, "new_ids": [5, 6]}
where = {i["item_id"]: p for p in P.R.POOL for i in P.R.build(p)}


def replies_case(edit):
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d); files = {n: [] for n in [f"replies_{p}_s11.jsonl" for p in P.R.POOL] + [P.DEV2_FILE]}
        for c, rs in plan.items():
            for x in rs:
                files[f"replies_{where[x['item_id']]}_s11.jsonl" if c in P.POOL_PART_CODES else P.DEV2_FILE].append(mk(x))
        edit(files)
        for n, rs in files.items():
            (d / n).write_text("".join(json.dumps(x) + "\n" for x in rs))
        try:
            return len(P.load_replies(plan, d, d / P.DEV2_FILE, None, {0})[0])
        except P.NotReady as e:
            return str(e)


dev2 = P.DEV2_FILE
ok(replies_case(lambda f: None) == 1380, "replies that match the plan are accepted")
for name, edit, want in (("another prompt hash", lambda f: f[dev2][3].update(prompt_hash="x"), "prompt hash"), ("a missing row", lambda f: f[dev2].pop(), "1 missing"),
                         ("a duplicate row", lambda f: f[dev2].append(f[dev2][0]), "1 item ids twice"), ("another seed", lambda f: f["replies_pool1_s11.jsonl"][0].update(seed=23), "seed"),
                         ("a wrong token count", lambda f: f[dev2][0].update(n_new_tokens=3), "tokens"), ("tokens that are not the text", lambda f: f[dev2][0].update(new_ids=[7, 8]), "do not match their tokens")):
    got = replies_case(edit); ok(isinstance(got, str) and want in got, f"refused: {name}")
C.decode_reply = decode
print(f"\n{len(FAILS)} failures" if FAILS else "\nall passed"); sys.exit(bool(FAILS))
