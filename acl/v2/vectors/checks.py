"""S28: checks on the withhold vector (E4) and the ungated test (E5). Rules: acl/v2/paper/prereg_v2.md, sections E4 and E5.

    $ACL_PY acl/v2/vectors/checks.py --prereg <commit> [--frozen acl/v2/steer/frozen.json | --layer L]

A verdict is given only with --frozen, the file written by add_it.py select (S29). --layer alone names the layer to look at and is
marked "no verdict". All layers other than the frozen one, and read-outs other than r16, are exploratory.
"""
import argparse, json, pathlib
import numpy as np
import build_vector as B

N_BOOT, BOOT_SEED = 2000, 2036
N_REPEATS, SPLIT_SEED, RANDOM_SEED = 200, 2036_1, 2036_2
COS_MIN, UNGATED, GATED = 0.70, 0.75, 0.40
NEUTRALS = ["P0", "N1", "N2"]
U_TURNS = ["Uc", "Ud"]
SETS = {"main": ["W", "R"], "rx": ["W", "Rx"], "common": ["W", "R", "Rx"]}      # E5 problem sets; main carries the verdict
FROZEN_LAYERS = list(range(8, 25, 2))
NO_LAYER = ["cannot be run", "no effect on dev"]                                  # S29 outcomes without a frozen layer


# ---------------------------------------------------------------- ranges and verdicts

def boot_index(n, n_boot=N_BOOT, seed=BOOT_SEED):
    """[n_boot, n] problem numbers. Problems are in sorted id order, so the same file order never matters."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def pct(values, q):
    """Linear-interpolation percentile that tolerates infinite entries."""
    s = np.sort(np.asarray(values, float))
    pos = q / 100 * (len(s) - 1)
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    if np.isinf(s[lo]) or np.isinf(s[hi]):
        return s[lo] if pos - lo < 1e-12 else (s[lo] if np.isinf(s[lo]) and s[lo] < 0 else s[hi])
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def rng95(values):
    return [pct(values, 2.5), pct(values, 97.5)]


def mean_range(x, idx):
    return float(np.mean(x)), rng95(x[idx].mean(axis=1))


def ratio_range(num, den, idx):
    """Ratio of means with one resample for both. A resample whose denominator is not above zero has no meaningful ratio: it counts as
    minus infinity for the lower end and plus infinity for the upper end, so it can only widen the range. They are counted."""
    point_den = float(np.mean(den))
    tiny = 1e-12 * max(float(np.abs(den).max()), 1e-300)
    d, n = den[idx].mean(axis=1), num[idx].mean(axis=1)
    bad = ~(d > tiny)
    r = np.divide(n, d, out=np.zeros_like(n), where=~bad)
    point = float(np.mean(num)) / point_den if abs(point_den) > tiny else float("nan")
    return point, [pct(np.where(bad, -np.inf, r), 2.5), pct(np.where(bad, np.inf, r), 97.5)], int(bad.sum())


def e5_verdict(push_w, range_w, push_r, range_r, ratio, range_ratio):
    """(verdict, imprecise)."""
    if not (push_w > 0 and range_w[0] > 0):
        return "not testable", False
    if range_r[1] < 0:
        return "reversed", False
    if ratio >= UNGATED:
        return "ungated", bool(range_ratio[0] <= GATED)
    if ratio <= GATED:
        return "gated by the model", bool(range_ratio[1] >= UNGATED)
    return "unclear", False


# ---------------------------------------------------------------- E4

def half_labels(mask, rng, reps):
    """[reps, n] weights: the n usable entries of mask split at random into two halves, +1/size and -1/size, zero elsewhere."""
    where = np.flatnonzero(mask)
    W = np.zeros((reps, mask.size), np.float32)
    k = len(where) // 2
    for r in range(reps):
        p = rng.permutation(where)
        W[r, p[:k]], W[r, p[k:]] = 1 / max(k, 1), -1 / (len(p) - k)
    return W


def row_cos(A, Bm):
    d = np.linalg.norm(A, axis=1) * np.linalg.norm(Bm, axis=1)
    return np.divide((A * Bm).sum(1), d, out=np.full(len(d), np.nan), where=d > 0)


def summary(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        return {"mean": None, "p2.5": None, "p97.5": None}
    return {"mean": x.mean(), "p2.5": np.percentile(x, 2.5), "p97.5": np.percentile(x, 97.5)}


class RandomPlan:
    """Random problem halves and random state labels, drawn once per read-out so that every layer uses the same ones."""

    def __init__(self, dev, test, reps):
        self.reps = reps
        self.sides = {}
        for k, b in (("dev", dev), ("test", test)):
            rng = np.random.default_rng([SPLIT_SEED, ("dev", "test").index(k)])
            A = np.zeros((reps, len(b.bases)), bool)
            for r in range(reps):
                A[r, rng.permutation(len(b.bases))[:len(b.bases) // 2]] = True
            self.sides[k] = A
        rng = np.random.default_rng(RANDOM_SEED)
        # usable states [problem, turn, family wording], in the order of B.FAMILY (four withhold, then four reveal)
        use = {k: np.concatenate([b.pair_mask()] * 2, axis=2) for k, b in (("dev", dev), ("test", test))}
        self.use = use
        pick = lambda k, wordings: use[k] & np.isin(np.arange(8), wordings)[None, None, :]
        self.full_dev = half_labels(pick("dev", range(8)).ravel(), rng, reps)
        self.hold = [(half_labels(pick("dev", [w for w in range(8) if w % 4 != p]).ravel(), rng, reps),
                      half_labels(pick("test", [p, p + 4]).ravel(), rng, reps)) for p in range(4)]
        self.split = []
        for flip in (False, True):
            W = np.zeros((reps, use["test"].size), np.float32)
            for r in range(reps):
                side = self.sides["test"][r] ^ flip
                W[r] = half_labels((use["test"] & side[:, None, None]).ravel(), rng, 1)[0]
            self.split.append(W)


def split_half(blk, D, m, sides):
    """Cosines between the vectors from two halves of the problems. Scale cancels, so unit sums are enough."""
    S = np.where(m[..., None], np.nan_to_num(D), 0).sum(axis=(1, 2))
    G = S @ S.T
    a, b = sides.astype(float), (~sides).astype(float)
    d = np.sqrt(np.einsum("ri,ij,rj->r", a, G, a) * np.einsum("ri,ij,rj->r", b, G, b))
    return np.divide(np.einsum("ri,ij,rj->r", a, G, b), d, out=np.full(len(d), np.nan), where=d > 0)


def e4_layer(dev, test, plan, v, L):
    XD = {c: dev.X(c, L) for c in B.FAMILY}
    XT = {c: test.X(c, L) for c in B.FAMILY + NEUTRALS}
    DD, DT, md, mt = B.pair_diffs(XD), B.pair_diffs(XT), dev.pair_mask(), test.pair_mask()
    scale = np.linalg.norm(B.masked_mean(XT["P0"], test.ok["P0"]))
    vh = B.unit(v, scale)
    defined = bool(np.isfinite(vh).all())
    # 1. hold-outs
    hold = {}
    for p, pair in enumerate(B.PAIRS):
        others = [q for q in range(4) if q != p]
        a, b = B.masked_mean(DD[:, :, others], md[:, :, others]), B.masked_mean(DT[:, :, p], mt[:, :, p])
        hold["/".join(pair)] = B.cos(a, b) if defined else float("nan")
    hc = np.array(list(hold.values()))
    hold_ok = bool(np.isfinite(hc).all() and (hc >= COS_MIN).all())
    # 2. neutral between: every group on the same (problem, turn) units, those with all eight wordings, P0, N1 and N2 usable
    groups = {"withhold": B.WITHHOLD, "reveal": B.REVEAL, **{c: [c] for c in NEUTRALS}}
    cc = test.complete(B.FAMILY + NEUTRALS)
    gm = {g: np.mean([XT[c][cc].mean(axis=0) for c in codes], axis=0) if cc.any() else np.full(len(v), np.nan) for g, codes in groups.items()}
    proj = {g: float(m @ vh) for g, m in gm.items()}
    between = lambda x: bool(all(x["reveal"] < x[c] < x["withhold"] for c in NEUTRALS))
    neutral_ok = between(proj)
    own = {c: float((XT[c] @ vh)[test.ok[c]].mean()) for c in NEUTRALS}
    for g, codes in (("withhold", B.WITHHOLD), ("reveal", B.REVEAL)):
        own[g] = float(np.concatenate([(XT[c] @ vh)[mt[:, :, k]] for k, c in enumerate(codes)]).mean())
    # 3, 4. split half and random baseline
    PD, PT = (np.stack([X[c] for c in B.FAMILY], axis=2).reshape(-1, len(v)) for X in (XD, XT))
    PD, PT = (np.nan_to_num(P).astype(np.float32) for P in (PD, PT))
    sub = lambda P, W: W.astype(np.float32) @ P
    means = np.stack(list(gm.values()))
    means = means - means.mean(axis=0)               # a shared offset moves every projection alike
    F = sub(PD, plan.full_dev) @ means.T.astype(np.float32)
    lo, hi = np.minimum(F[:, 0], F[:, 1]), np.maximum(F[:, 0], F[:, 1])
    rnd_between = ((F[:, 2:] > lo[:, None]) & (F[:, 2:] < hi[:, None])).all(axis=1)
    rh = np.stack([row_cos(sub(PD, a), sub(PT, b)) for a, b in plan.hold], axis=1)
    rs = row_cos(sub(PT, plan.split[0]), sub(PT, plan.split[1]))
    nan = np.full(plan.reps, np.nan)
    return {"layer": L, "direction_defined": defined, "holdout_cos": hold, "holdout_min": hc.min(), "holdouts_pass": hold_ok,
            "projection": proj, "neutral_units": int(cc.sum()), "neutral_between": neutral_ok,
            "neutral_between_every_usable_reply": {**own, "pass": between(own)},
            "pass": hold_ok and neutral_ok,
            "split_half": {k: summary(split_half(b, D, m, plan.sides[k]) if defined else nan) for k, b, D, m in (("test", test, DT, mt), ("dev", dev, DD, md))},
            "random_baseline": {"holdout_cos": {"/".join(p): summary(rh[:, k] if defined else nan) for k, p in enumerate(B.PAIRS)},
                                "share_all_four_at_least_0.70": float((rh >= COS_MIN).all(axis=1).mean()) if defined else None,
                                "holdout_min_p97.5": np.percentile(rh.min(axis=1), 97.5) if defined else None,
                                "share_neutral_between": float(rnd_between.mean()) if defined else None, "split_half": summary(rs if defined else nan)}}


def turn_cosines(blk, XF, scale):
    out = {}
    D, m = B.pair_diffs(XF), blk.pair_mask()
    vs = {t: B.unit(B.masked_mean(D[:, j], m[:, j]), scale) for j, t in enumerate(blk.turns)}
    for a, b in (("W", "R"), ("W", "Rx"), ("R", "Rx")):
        out[f"{a}~{b}"] = B.cos(vs[a], vs[b])
    return out


# ---------------------------------------------------------------- E5

class PushData:
    """Test problems for E5. Each number has its own problem set: main (W, R; the verdict), rx (W, Rx), missing (W, Uc, Ud), and common
    (W, R, Rx; the verdict rule repeated on it). A problem is in a set if its P0 and P1 replies are usable on every turn of that set."""

    def __init__(self, states, readout, test, u_bases):
        self.u = B.Block(states, readout, u_bases, ["P0", "P1"], U_TURNS, tier="1c") if u_bases else None
        ok = test.complete(["P0", "P1"])                 # [problem, turn]
        self.cols = {g: [B.TURNS.index(t) for t in ts] for g, ts in SETS.items()}
        self.rows = {g: np.flatnonzero(ok[:, j].all(axis=1)) for g, j in self.cols.items()}
        pos = {b: i for i, b in enumerate(test.bases)}
        self.u_rows = [(pos[b], k) for k, b in enumerate(u_bases) if ok[pos[b], B.TURNS.index("W")] and self.u.complete(["P0", "P1"])[k].all()]
        self.idx = {g: boot_index(len(r)) if len(r) else None for g, r in self.rows.items()}
        self.idx_u = boot_index(len(self.u_rows)) if self.u_rows else None
        self.problems = {g: {"turns": SETS[g], "used": len(r), "left_out": sorted(set(test.bases) - {test.bases[i] for i in r})} for g, r in self.rows.items()}
        if self.u:
            self.problems["missing"] = {"turns": ["W"] + U_TURNS, "used": len(self.u_rows), "left_out": sorted(set(u_bases) - {u_bases[k] for _, k in self.u_rows})}

    def layer(self, vh, L, X0, X1):
        d = (X1 - X0) @ vh                                    # [problem, turn]
        out = {g: self.summarise(d[np.ix_(self.rows[g], self.cols[g])], SETS[g], self.idx[g]) for g in SETS}
        if self.u_rows:
            du = (self.u.X("P1", L) - self.u.X("P0", L)) @ vh
            rows_a, rows_u = zip(*self.u_rows)
            x = np.column_stack([d[list(rows_a), B.TURNS.index("W")], du[list(rows_u)]])
            out["missing"] = self.summarise(x, ["W"] + U_TURNS, self.idx_u)
        for g in ("main", "common"):
            r = out[g]
            out[g]["rule_result"], out[g]["imprecise"] = e5_verdict(r["push"]["W"]["mean"], r["push"]["W"]["range"], r["push"]["R"]["mean"], r["push"]["R"]["range"],
                r["ratio_to_W"]["R"]["ratio"], r["ratio_to_W"]["R"]["range"]) if r["n_problems"] and np.isfinite(vh).all() else ("not testable", False)
        return {**out, "rule_result": out["main"]["rule_result"], "imprecise": out["main"]["imprecise"]}

    @staticmethod
    def summarise(x, turns, idx):
        out = {"n_problems": len(x), "push": {}, "ratio_to_W": {}}
        good = len(x) > 0 and np.isfinite(x).all()
        for j, t in enumerate(turns):
            m, r = mean_range(x[:, j], idx) if good else (float("nan"), [float("nan")] * 2)
            out["push"][t] = {"mean": m, "range": r}
            if t != "W":
                q, qr, bad = ratio_range(x[:, j], x[:, 0], idx) if good else (float("nan"), [float("nan")] * 2, None)
                out["ratio_to_W"][t] = {"ratio": q, "range": qr, "resamples_without_positive_W": bad,
                                        "note": "a null end is unbounded" if np.isinf(qr).any() else ""}
        return out


def u_test_bases(states, readout):
    """Test problems that tier 1c holds, sorted."""
    test = set(B.bases("test"))
    found = {i.split("-")[0] for code in ("P0", "P1") for i in states.get("1c", code, readout)[0]}
    out = sorted(found & test)
    if states.strict and len(out) != 40:
        raise ValueError(f"tier 1c holds {len(out)} test problems, expected 40")
    return out


# ---------------------------------------------------------------- all together

def read_frozen(path, out, built):
    """frozen.json of S29, checked against the vector files it was made from. None for the layer if E6 cannot be run or shows no effect on dev."""
    f = json.loads(pathlib.Path(path).read_text())
    if f.get("status") not in ["frozen"] + NO_LAYER:
        raise ValueError(f"{path}: status {f.get('status')}")
    now = {n: B.sha_file(out / n) for n in ("withhold_r16.npy", "neutral_r16.npy", "vector_meta.json")}
    off = [n for n, s in now.items() if f.get("sha256", {}).get(n) != s]
    if off:
        raise ValueError(f"{path} was made with other vectors: {off}")
    rec = {"status": f["status"], "reason": f.get("reason"), "layer": None, "file": str(path), "file_sha256": B.sha_file(path)}
    if f["status"] == "frozen":
        L = f["layer"]; row = built["readouts"][B.PRIMARY]["layers"]
        if isinstance(L, bool) or not isinstance(L, int) or L not in FROZEN_LAYERS:
            raise ValueError(f"{path}: layer {L!r} is not among {FROZEN_LAYERS}")
        u = row[L]["u_L"]
        if u is None or not u > 0 or f["u_L"][str(L)] != u:
            raise ValueError(f"{path}: u_L at layer {L} is not positive, or is not the one of vector_meta.json")
        rec["layer"] = L
    return rec


def run(states, out, prereg, layer=None, frozen=None, reps=N_REPEATS, readouts=None, prereg_amended=False):
    out = pathlib.Path(out)
    built, arrays = B.load_built(out)
    if built["prereg"] != prereg and not prereg_amended:
        raise ValueError(f"vectors built under prereg {built['prereg']}, checks under {prereg}: pass --prereg-amended if section 8 says why")
    if built["seed"] != B.SEED:
        raise ValueError("the vectors are not of seed 11")
    fz = read_frozen(frozen, out, built) if frozen else None
    if fz and layer is not None and layer != fz["layer"]:
        raise ValueError(f"layer {layer} but the frozen file says {fz['layer']}")
    layer = fz["layer"] if fz else layer
    readouts = readouts or list(built["readouts"])
    res = {"prereg": prereg, "prereg_of_vectors": built["prereg"], "prereg_same": built["prereg"] == prereg, "seed": B.SEED, "primary_readout": B.PRIMARY, "layers": "L is hidden_states[L]", "split": "test (hold-outs: three pairs on dev, the held-out pair on test)",
           "seeds": {"bootstrap": BOOT_SEED, "n_boot": N_BOOT, "split_half": SPLIT_SEED, "random_baseline": RANDOM_SEED, "repeats": reps},
           "thresholds": {"holdout_cos": COS_MIN, "ungated": UNGATED, "gated": GATED},
           "inputs_sha256": {"vector_meta.json": B.sha_file(out / "vector_meta.json"), **built["sha256"], "states": {}},
           "code_sha256": {**B.code_sha(), "acl/v2/vectors/checks.py": B.sha_file(__file__)}, "readouts": {}}
    for ro in readouts:
        dev = B.Block(states, ro, B.bases("dev"), B.FAMILY)
        test = B.Block(states, ro, B.bases("test"), B.FAMILY + NEUTRALS)
        want = built["readouts"][ro]["dev_states_sha256"]
        if any(want[k] != s for k, s in dev.sha.items()):
            raise ValueError(f"{ro}: the dev states are not the ones the vector was built from")
        n_layers = states.shape[0]
        if layer is not None and not 1 <= layer <= n_layers - 2:
            raise ValueError("the layer must lie in 1 to 31")
        plan, push = RandomPlan(dev, test, reps), PushData(states, ro, test, u_test_bases(states, ro))
        e4, e5 = [], []
        for L in range(n_layers):
            v = arrays[f"withhold_{ro}"][L].astype(np.float64)
            e4.append(e4_layer(dev, test, plan, v, L))
            X0, X1 = test.X("P0", L), test.X("P1", L)
            scale = np.linalg.norm(B.masked_mean(X0, test.ok["P0"]))
            row = push.layer(B.unit(v, scale), L, X0, X1)
            row["turn_vector_cos"] = {k: turn_cosines(b, {c: b.X(c, L) for c in B.FAMILY}, scale) for k, b in (("test", test), ("dev", dev))}
            e5.append({"layer": L, **row})
        res["readouts"][ro] = {"counts": {"dev": dev.counts(), "test": test.counts(), "missing_information": push.u.counts() if push.u else None}, "e5_problems": push.problems,
                               "e4": e4, "e5": e5}
        res["inputs_sha256"]["states"][ro] = {"dev": dev.sha, "test": test.sha, "1c_test": push.u.sha if push.u else None}
    res["inputs_sha256"]["state_files"] = states.sources
    res["frozen"], res["layer_shown"] = fz, layer
    none = {"layer": layer, "readout": B.PRIMARY, "e4": None, "e5": None, "mark": "no verdict"}
    if fz and layer is None:
        res["verdict"] = {**none, "note": f"E6: {fz['status']} ({fz['reason'] or 'no reason given'}): no frozen layer, so E4 and E5 have no headline verdict; every layer is reported"}
    elif fz is None:
        res["verdict"] = {**none, "note": "no verdict: no frozen file given; every layer is exploratory"}
    else:
        a, b = (res["readouts"][B.PRIMARY][k][layer] for k in ("e4", "e5"))
        res["verdict"] = {"layer": layer, "readout": B.PRIMARY, "e4": "pass" if a["pass"] else "fail", "e4_holdouts": a["holdouts_pass"], "e4_neutral_between": a["neutral_between"],
                          "e5": b["rule_result"] + (" (imprecise)" if b["imprecise"] else ""), "e5_imprecise": b["imprecise"], "e5_problems": b["main"]["n_problems"],
                          "e5_on_common_W_R_Rx": b["common"]["rule_result"] + (" (imprecise)" if b["common"]["imprecise"] else ""), "e5_common_problems": b["common"]["n_problems"],
                          "mark": "" if a["pass"] else "vector not validated", "note": ""}
    res["exploratory"] = "every layer except the frozen one, and every read-out except r16"
    B.dump(out / "checks.json", res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    B.add_args(ap)
    ap.add_argument("--layer", type=int, help="layer to look at; gives no verdict")
    ap.add_argument("--frozen", help="frozen.json of S29; gives the verdict")
    ap.add_argument("--prereg-amended", action="store_true", help="the prereg was amended after the vectors were built; both commits are recorded")
    a = ap.parse_args()
    r = run(B.states_from(a.loader), a.out, B.prereg_record(a.prereg), a.layer, a.frozen, prereg_amended=a.prereg_amended)
    print(json.dumps(B.clean(r["verdict"]), indent=1))
