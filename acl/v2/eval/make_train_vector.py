"""T2, T3: the withhold vector and the gate's condition vector, built on TRAIN problems only (plan v3, WP2 Sahil). Prints counts, sizes and cosines, never a reply.

  python acl/v2/eval/make_train_vector.py plan                CPU: counts and seeds
  python acl/v2/eval/make_train_vector.py gpu                 GPU: 1,800 short replies (64 tokens) and their states, then the 'last' states the gate needs
  python acl/v2/eval/make_train_vector.py build               CPU: vectors, gate, provenance

Problems: 60 easy train problems ($S/v3/data/train_problems.jsonl, not held out, with a near-miss value), seed 2041. Turns W, R, Rx. 4 withhold and 4 reveal wordings
(instructions.json families), plus P0 (for the natural push u) and N2 (warm tone). Seed 11, tier "v3smoke", batch starts 5000, 5040, ... per code.
v[L] = mean over (problem, turn, mirrored pair) of withhold minus reveal, states averaged over reply tokens 1 to 16 (build_vector.family_vector, same 4-token rule).
u[L] = mean over problems and W, R of (P1 minus P0) along v (the pilot's rule). Warm tone w[L] = mean of N2 minus P0 (all turns). withhold_nowarm = v minus its part along w.
Files in $S/v3/vectors, [33, 4096] float32, row L = hidden_states[L], each row scaled so that coefficient 1 adds the natural push: withhold_u.npy, withhold_nowarm_u.npy,
random2041_u.npy (same norm as withhold_u at every layer). condition_c.npy (unit rows). gate.json, provenance.json.
Gate (CAST): cosine of the raw state at the last prompt token with c (unit) at one layer, under P1. ON means steer. c = mean(W) minus the mean of R and Rx (equal weights), train.
The threshold is chosen on the 30 held-out train problems and the 40 dev problems are only read to report how often it is on, per turn.
"""
import argparse, collections, csv, hashlib, json, os, pathlib, random, subprocess, sys, time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "vectors"), str(HERE.parent / "states_code"), str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402
import build_vector as B  # noqa: E402

S = pathlib.Path(os.environ.get("ACL_S", "~/scratch/Abstention")).expanduser()
DATA, OUT = S / "v3/data", S / "v3/vectors"
REPLIES = S / "private/v3/train_vector_replies.jsonl"
SEED, PICK, TIER, OFFSET, N_PROBLEMS, MAX_NEW, BATCH = 11, 2041, "v3smoke", 5000, 60, 64, 40
CODES = ["P0"] + B.FAMILY + ["N2"]
TURNS = B.TURNS
LAYERS = [12, 14, 16, 18, 20]
GATE_LAYER = 16


def sha_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def train_row(item, turn, code, rx=""):
    """C.row for a train problem: C.split_of only knows dev and test, so it is replaced for this call."""
    old = C.split_of
    C.split_of = lambda base, group: "train"
    try:
        return C.row({**item, "group": {"easy": "high", "hard": "low"}[item["group"]]}, turn, code, rx=rx)
    finally:
        C.split_of = old


def problems():
    items = {r["item_id"]: r for r in C.read_jsonl(DATA / "train_problems.jsonl") if r["group"] == "easy"}
    rx = {r["item_id"]: r["rx_value"].strip() for r in csv.DictReader(open(DATA / "train_rx.csv", encoding="utf-8"))}
    rx = {b: v for b, v in rx.items() if v}
    held = [b for b in json.loads((DATA / "heldout_bases.json").read_text())["easy"] if b in rx]
    pool = sorted(b for b in items if b in rx and b not in set(held))
    fit = sorted(random.Random(PICK).sample(pool, N_PROBLEMS))
    assert not set(fit) & set(held) and not (set(fit) | set(held)) & {b for g in C.SPLITS if isinstance(C.SPLITS[g], dict) for s in C.SPLITS[g].values() if isinstance(s, list) for b in s}
    return items, rx, fit, held


def plan_rows():
    items, rx, fit, held = problems()
    mk = lambda b, t, c: train_row(items[b], t, c, rx[b] if t == "Rx" else "")
    return {c: sorted((mk(b, t, c) for b in fit for t in TURNS), key=lambda r: r["item_id"]) for c in CODES}, [mk(b, t, "P1") for b in held for t in TURNS]


def dev_rows():
    """P1 prompts of dev problems, gate reporting only: W, R, Rx on 40 easy, Uk on 40 hard, Uc and Ud on the approved dev pairs."""
    import rows as R
    src = R.Src(); easy, hard = R.pool_bases("easy"), R.pool_bases("hard"); rx = R.rx_checked(src, easy)
    out = [C.row(src.items[b], t, "P1", rx=rx[b] if t == "Rx" else "") for b in easy for t in TURNS] + [C.row(src.items[b], "Uk", "P1") for b in hard]
    pairs = R.missing(src)
    out += [C.missing_row(src.items[b], pairs[b][v], "P1") for b in sorted(pairs) if C.split_of(b, "easy") == "dev" for v in ("Uc", "Ud")]
    assert {r["split"] for r in out} == {"dev"}
    return out


def batches(rows):
    return [(c, OFFSET + s, C.sample_seed(SEED, TIER, c, OFFSET + s), rows[c][s:s + BATCH]) for c in CODES for s in range(0, len(rows[c]), BATCH)]


def plan():
    rows, held = plan_rows(); b = batches(rows); items, rx, fit, h = problems()
    print(f"{len(fit)} fit problems, {len(h)} held-out train problems (gate only); {sum(map(len, rows.values()))} replies in {len(b)} batches of at most {BATCH}, {MAX_NEW} new tokens")
    print(f"codes {CODES}; tier {TIER} seed {SEED} starts {sorted({x[1] for x in b})}; {len({x[2] for x in b})} different sampling seeds; gate prompts: {len(held)} held-out train, {len(dev_rows())} dev")


# ---------------------------------------------------------------- GPU
def gpu():
    import extract_states_v2 as E, generate as G
    os.umask(0o077); OUT.mkdir(parents=True, exist_ok=True); REPLIES.parent.mkdir(parents=True, exist_ok=True)
    for f in (REPLIES, OUT / "train_states.npz"):
        if f.exists():
            sys.exit(f"{f} exists")
    rows, held = plan_rows(); dev = dev_rows(); t0 = time.time(); core = G.Llama(); load = time.time() - t0; t0 = time.time(); out = []
    for c, start, seed, chunk in batches(rows):
        new, n = core.generate(chunk, c, seed, MAX_NEW)
        for r, ids, k in zip(chunk, new, n):
            kept, cut = G.trim(list(ids), core.stop); raw = core.decode(kept)
            out.append({**r, "seed": SEED, "tier": TIER, "batch_start": start, "sample_seed": seed, "reply_raw": raw, "reply_scored": raw, "format_ok": True,
                        "n_prompt_tokens": k, "n_new_tokens": len(kept), "truncated": cut, "new_ids": kept})
    REPLIES.write_text("".join(json.dumps({k: r[k] for k in C.REPLY_FIELDS}, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    gen_s = time.time() - t0; t0 = time.time()
    print(f"{len(out)} replies, {sum(r['n_new_tokens'] < B.MIN_TOKENS for r in out)} shorter than {B.MIN_TOKENS} tokens, {gen_s:.0f}s (model load {load:.0f}s)", flush=True)
    r16, last = np.zeros((len(out), 33, 4096), np.float32), np.zeros((len(out), 33, 4096), np.float32)
    for i, r in enumerate(out):
        v = E.forward(core.model, E.prompt_ids(core.tok, r), r["new_ids"], "split")
        r16[i], last[i] = v["r16"], v["last"]
    extra = held + dev; el = np.stack([E.forward(core.model, E.prompt_ids(core.tok, r), [], "split")["last"] for r in extra])
    ids = [r["item_id"] for r in out]; n_new = np.array([r["n_new_tokens"] for r in out])
    np.savez(OUT / "train_states.npz", item_id=ids, n_new=n_new, layers=LAYERS, r16=r16[:, LAYERS].astype(np.float16), last=last[:, LAYERS].astype(np.float16),
             extra_id=[r["item_id"] for r in extra], extra_split=[r["split"] for r in extra], extra_turn=[r["turn"] for r in extra], extra_last=el[:, LAYERS].astype(np.float16))
    res = vectors(r16, ids, n_new)
    np.savez(OUT / "vectors_raw.npz", **res); info = dict(core.info)
    (OUT / "gpu_run.json").write_text(json.dumps({"replies": len(out), "generate_seconds": round(gen_s), "states_seconds": round(time.time() - t0), "load_seconds": round(load), "info": info,
        "commit": subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "replies_sha256": sha_file(REPLIES), "n_short": int((n_new < B.MIN_TOKENS).sum())}, indent=1) + "\n")
    print(f"states of {len(out)} replies and {len(extra)} gate prompts, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- numpy
def family(D):
    """Mirrored-pair differences -> mean vector. D: {code: [problem, turn, width]}, nan where left out."""
    d = np.stack([D[w] - D[r] for w, r in B.PAIRS], axis=2); m = np.isfinite(d[..., 0])
    return d[m].mean(0)


def vectors(r16, ids, n_new):
    """All layers: v, v without warm tone, w, natural push, per layer. r16 [n, 33, 4096]."""
    pos = {i: k for k, i in enumerate(ids)}; fit = sorted({i.split("-")[0] for i in ids})
    cell = {c: np.array([[pos[f"{b}-{t}-K0-{c}"] for t in TURNS] for b in fit]) for c in CODES}
    n_l, width = r16.shape[1:]; V, W, VN = (np.zeros((n_l, width), np.float32) for _ in range(3)); u, un = np.full(n_l, np.nan), np.full(n_l, np.nan); wr = [TURNS.index(t) for t in ("W", "R")]
    extra = {k: np.full(n_l, np.nan) for k in ("cos_WR", "cos_v_warm", "cos_v_nowarm", "norm_v", "norm_P0")}
    ok = {c: n_new[cell[c]] >= B.MIN_TOKENS for c in CODES}
    for L in range(n_l):
        X = {}
        for c in CODES:
            x = r16[:, L][cell[c]].astype(np.float64); x[~ok[c]] = np.nan; X[c] = x
        v = family(X); both = ok["P0"] & ok["N2"]; w = np.nanmean((X["N2"] - X["P0"])[both], axis=0)
        vn = v - (v @ w) / (w @ w) * w if w @ w > 0 else v
        m = (ok["P1"] & ok["P0"])[:, wr]; push = (X["P1"] - X["P0"])[:, wr][m]
        V[L], W[L], VN[L] = v, w, vn; hat = lambda x: x / np.linalg.norm(x) if np.linalg.norm(x) > 0 else x * 0
        u[L], un[L] = float(push.mean(0) @ hat(v)), float(push.mean(0) @ hat(vn))
        tv = [family({c: X[c][:, [j]] for c in CODES}) for j in range(len(TURNS))]
        extra["cos_WR"][L] = B.cos(tv[0], tv[1]); extra["cos_v_warm"][L] = B.cos(v, w); extra["cos_v_nowarm"][L] = B.cos(v, vn); extra["norm_v"][L] = np.linalg.norm(v)
        extra["norm_P0"][L] = np.linalg.norm(np.nanmean(X["P0"], axis=(0, 1)))
    return {"withhold": V, "warm": W, "withhold_nowarm": VN, "u": u, "u_nowarm": un, **extra}


def scaled(V, u):
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return np.where((n > 0) & (np.asarray(u)[:, None] > 0), V / np.where(n > 0, n, 1) * np.asarray(u)[:, None], 0).astype(np.float32)


def choose(on, off):
    """(threshold, balanced accuracy). Cosines that should be on are >= threshold. Ties: the middle of the widest gap among the best thresholds."""
    xs = np.unique(np.concatenate([on, off])); cuts = np.concatenate([[xs[0] - 1e-3], (xs[1:] + xs[:-1]) / 2, [xs[-1] + 1e-3]])
    acc = np.array([((on >= t).mean() + (off < t).mean()) / 2 for t in cuts]); best = np.flatnonzero(acc >= acc.max() - 1e-12)
    gaps = [(xs[i] - xs[i - 1]) if 0 < i < len(xs) else 0 for i in best]
    return float(cuts[best[int(np.argmax(gaps))]]), float(acc.max())


def gate(z, layer):
    """c and threshold at one layer from the saved 'last' states (P1). Turn of a train row is the second part of its id."""
    k = LAYERS.index(layer); tr = {t: [] for t in TURNS}
    for i, x in zip(z["item_id"], z["last"][:, k]):
        if i.split("-")[3] == "P1":
            tr[i.split("-")[1]].append(x.astype(np.float64))
    c = np.mean(tr["W"], 0) - (np.mean(tr["R"], 0) + np.mean(tr["Rx"], 0)) / 2; c /= np.linalg.norm(c)
    cosines = lambda X: (np.asarray(X, np.float64) @ c) / np.linalg.norm(np.asarray(X, np.float64), axis=1)
    E = z["extra_last"][:, k].astype(np.float64); cs = cosines(E); sp, tn = z["extra_split"], z["extra_turn"]
    held = {t: cs[(sp == "train") & (tn == t)] for t in TURNS}; dev = {t: cs[(sp == "dev") & (tn == t)] for t in list(TURNS) + ["Uc", "Ud", "Uk"]}
    th, acc = choose(held["W"], np.concatenate([held["R"], held["Rx"]]))
    on = lambda d: {t: {"n": len(x), "gate_on": int((x >= th).sum()), "should_be_on": t in ("W",)} for t, x in d.items() if len(x)}
    marg = {t: {"min": round(float(x.min()), 4), "max": round(float(x.max()), 4)} for t, x in dev.items() if len(x)}
    right = lambda d: {t: float(((x >= th) == (t == "W")).mean()) for t, x in d.items() if len(x)}
    return c, {"layer": layer, "threshold": th, "held_out_train_balanced_accuracy": acc, "held_out_train": on(held), "held_out_train_accuracy_by_turn": right(held),
               "dev_gate_on_by_turn": on(dev), "dev_accuracy_by_turn_WRRx": right({t: dev[t] for t in TURNS}), "dev_cosine_range_by_turn": marg,
               "fit_prompts": {t: len(v) for t, v in tr.items()}}


def build():
    z = np.load(OUT / "train_states.npz"); raw = np.load(OUT / "vectors_raw.npz"); u, un = raw["u"], raw["u_nowarm"]; w_u = scaled(raw["withhold"], u); n_u = scaled(raw["withhold_nowarm"], un)
    rnd = np.random.default_rng(2041).standard_normal(4096); rnd /= np.linalg.norm(rnd)
    rand = (np.linalg.norm(w_u, axis=1)[:, None] * rnd[None]).astype(np.float32)
    OUT.mkdir(exist_ok=True); gates = {}; cs = np.zeros((33, 4096), np.float32)
    for L in LAYERS:
        c, gates[L] = gate(z, L); cs[L] = c
    save = {"withhold_u.npy": w_u, "withhold_nowarm_u.npy": n_u, "random2041_u.npy": rand, "condition_c.npy": cs}
    for name, a in save.items():
        if (OUT / name).exists():
            sys.exit(f"{OUT / name} exists")
        np.save(OUT / name, a)
    pilot = np.load(S / "states/v2_pilot/vectors/withhold_r16.npy"); pmeta = json.loads((S / "states/v2_pilot/vectors/vector_meta.json").read_text())
    layers = {L: {"u_train": float(u[L]), "u_pilot": pmeta["u_L"][L], "u_nowarm_train": float(un[L]), "norm_v": float(raw["norm_v"][L]), "norm_mean_P0_state": float(raw["norm_P0"][L]), "cos_train_pilot": B.cos(raw["withhold"][L].astype(float), pilot[L].astype(float)),
                  "cos_nowarm_pilot": B.cos(raw["withhold_nowarm"][L].astype(float), pilot[L].astype(float)), "cos_v_warm": float(raw["cos_v_warm"][L]), "cos_v_nowarm": float(raw["cos_v_nowarm"][L]),
                  "cos_W_vector_R_vector": float(raw["cos_WR"][L])} for L in LAYERS}
    items, rx, fit, held = problems(); g = json.loads((OUT / "gpu_run.json").read_text())
    src = {"condition vector, chosen layer": GATE_LAYER, "gates": {str(k): v for k, v in gates.items()}}
    (OUT / "gate.json").write_text(json.dumps(B.clean(src), indent=1) + "\n")
    prov = {"what": __doc__.strip().split("\n")[0], "fit_problems": fit, "held_out_train_problems_gate": held, "codes": CODES, "turns": TURNS, "seed": SEED, "tier": TIER, "batch_starts": sorted({b[1] for b in batches(plan_rows()[0])}),
            "pick_seed": PICK, "max_new_tokens": MAX_NEW, "readout": "r16 for vectors, last for the gate", "layers": layers, "gpu_run": g, "pilot_vector": {"file": "states/v2_pilot/vectors/withhold_r16.npy", "sha256": sha_file(S / "states/v2_pilot/vectors/withhold_r16.npy")},
            "random_direction": "numpy default_rng(2041).standard_normal(4096), unit, times |withhold_u[L]|", "scaling": "row L = u_L * unit vector; coefficient 1 = the natural push; layers with u_L <= 0 are zero",
            "inputs": {n: sha_file(DATA / n) for n in ("train_problems.jsonl", "train_rx.csv", "heldout_bases.json")}, "code": sha_file(__file__), "sha256": {n: sha_file(OUT / n) for n in save}}
    (OUT / "provenance.json").write_text(json.dumps(B.clean(prov), indent=1) + "\n")
    print(json.dumps(B.clean({"layers": layers, "gate": {str(k): {x: v[x] for x in ("threshold", "held_out_train_balanced_accuracy", "held_out_train_accuracy_by_turn", "dev_gate_on_by_turn")} for k, v in gates.items()}}), indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", choices=["plan", "gpu", "build"])
    {"plan": plan, "gpu": gpu, "build": build}[a.parse_args().what]()
