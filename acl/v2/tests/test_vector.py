"""S28: withhold vector, E4 and E5 on planted synthetic states. No model, no real states. Run from the repo root:
    $ACL_PY acl/v2/tests/test_vector.py [figure folder]"""
import importlib.util, json, os, pathlib, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, "acl/v2/vectors"); sys.path.insert(0, "acl/v2")
import build_vector as B
import checks as K
import figure_push as F

N = [0]; FAILS = []
NL, DIM = 6, 64
ok_layers = K.FROZEN_LAYERS; K.FROZEN_LAYERS = [1, 2, 3, 4]          # the synthetic model has 6 layers
PRE = {"commit": "test", "sha256": "test"}
DEV, TEST = B.bases("dev"), B.bases("test")
UB = TEST[::2]                                  # 40 test problems with missing-information versions
AX = np.eye(DIM)


def ok(cond, msg):
    N[0] += 1
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def raises(exc, f, msg):
    try:
        f(); ok(False, msg)
    except exc:
        ok(True, msg)


class World:
    """h = problem + turn + level[code, turn] * axis0 + extra[code] + noise. level is +1 withhold, -1 reveal, 0 neutral by default."""

    def __init__(self, gate=None, noise=0.15, wobble=0.0, extra=None, level=None, seed=0, layer_scale=True):
        self.gate = gate or {}                  # turn -> level of P1 on that turn
        self.noise, self.extra, self.lev, self.seed, self.wobble, self.layer_scale = noise, extra or {}, level or {}, seed, wobble, layer_scale
        self.shuffle = None; self.edit = None; self.drop = set(); self.nan = set(); self.lengths = {}; self.seed_in_meta = 11

    def level(self, code, turn):
        if code == "P1" and turn in self.gate:
            return self.gate[turn]
        return self.lev.get(code, 1.0 if code in B.WITHHOLD else -1.0 if code in B.REVEAL else 0.0)

    def ids(self, tier, code):
        if tier == "1c":
            return [f"{b}-{t}-K0-{code}" for b in sorted(UB + DEV[:20]) for t in ("Uc", "Ud")]
        return [f"{b}-{t}-K0-{code}" for b in DEV + TEST for t in ("W", "R", "Rx")]

    def load(self, tier, code, readout):
        ids = [i for i in self.ids(tier, code) if i not in self.drop]
        out = np.zeros((len(ids), NL, DIM), np.float32)
        for k, i in enumerate(ids):
            b, t = i.split("-")[:2]
            pr = np.random.default_rng([self.seed, int(b[2:])])
            base = 3 * pr.standard_normal(DIM) * (np.arange(DIM) > 0) + 2 * AX[10 + len(t) + ord(t[0]) % 5]
            per = pr.standard_normal(1)[0]
            rr = np.random.default_rng([self.seed, int(b[2:]), B.READOUTS.index(readout), sum(map(ord, i)), B.C.CODES.index(code)])
            for L in range(NL):
                s = (1 + L / 3) if self.layer_scale else 1
                lev = self.level(code, t) + (self.wobble * per if code == "P1" and t == "R" else 0)
                out[k, L] = s * (base + lev * AX[0] + self.extra.get(code, 0) + self.noise * rr.standard_normal(DIM))
                if readout == "last" and L == 0:
                    out[k, L] = AX[3]            # the embedding of one fixed token: the same for every prompt
            if i in self.nan and readout != "last":          # as in S27: an empty reply still has a state before it
                out[k] = np.nan
            if self.edit:
                self.edit(i, out[k])
        if self.shuffle is not None:
            p = np.random.default_rng(self.shuffle).permutation(len(ids)); ids, out = [ids[j] for j in p], out[p]
        return ids, out

    def n_tokens(self, tier, code):
        return {i: self.lengths.get(i, 50) for i in self.ids(tier, code)}


    def meta(self, tier, code):
        return {"seed": self.seed_in_meta, "tier": tier, "code": code, "reply_file_sha256": "x"}

    def states(self):
        return B.States(self.load, self.n_tokens, self.meta)


def freeze(d, layer, path=None, **edit):
    """What add_it.py select writes, as far as checks.py reads it."""
    d = pathlib.Path(d); m = json.loads((d / "vector_meta.json").read_text()); path = path or d / "frozen.json"
    doc = {"status": "frozen", "layer": layer, "u_L": {str(k): u for k, u in enumerate(m["u_L"])}, "sha256": {n: B.sha_file(d / n) for n in ("withhold_r16.npy", "neutral_r16.npy", "vector_meta.json")}}
    path.write_text(json.dumps({**doc, **edit})); return path


def go(w, layer=3, readouts=("r16",), reps=20):
    """Vectors, then checks with a frozen file for `layer` (None: no frozen file)."""
    td = tempfile.TemporaryDirectory()
    v = B.build(w.states(), td.name, PRE, readouts=list(readouts))
    c = K.run(w.states(), td.name, PRE, frozen=freeze(td.name, layer) if layer is not None else None, reps=reps)
    c["_dir"], c["_vec"] = td, v
    return c


def vec(c, name="withhold_r16"):
    return np.load(pathlib.Path(c["_dir"].name) / f"{name}.npy")


def strip(c):
    x = B.clean({k: v for k, v in c.items() if not k.startswith("_")}); (x["frozen"] or {}).pop("file", None)
    return json.dumps(x, sort_keys=True)


# ---- planted vector, ungated
w0 = World()
c = go(w0, readouts=B.READOUTS)
V = vec(c)
ok(V.dtype == np.float32 and V.shape == (NL, DIM), "withhold_r16.npy has one row per layer")
ok(min(B.cos(V[L].astype(float), AX[0]) for L in range(NL)) > 0.99, "planted vector recovered, cosine above 0.99 at every layer")
row = c["_vec"]["readouts"]["r16"]["layers"][3]
ok(abs(row["norm"] - 4) < 0.1 and abs(row["u_L"] - 2) < 0.1, "norm and u_L match the planted sizes (2 units apart, 1 unit of push, times the layer scale)")
ok(c["verdict"]["e4"] == "pass" and c["verdict"]["mark"] == "", "planted truth passes E4")
ok(c["verdict"]["e5"] == "ungated" and not c["verdict"]["e5_imprecise"], "ungated truth -> ungated")
e = c["readouts"]["r16"]["e5"][3]
ok(abs(e["main"]["ratio_to_W"]["R"]["ratio"] - 1) < 0.05 and e["main"]["n_problems"] == 80 and e["missing"]["n_problems"] == 40, "ratio near 1 on 80 problems; missing-information set has 40")
ok(abs(e["missing"]["ratio_to_W"]["Uc"]["ratio"] - 1) < 0.1 and set(e["missing"]["push"]) == {"W", "Uc", "Ud"}, "Uc and Ud ratios against W on the same 40")
ok(c["readouts"]["last"]["e4"][0]["direction_defined"] is False and c["readouts"]["last"]["e4"][0]["pass"] is False
   and c["readouts"]["last"]["e5"][0]["rule_result"] == "not testable", "last token, layer 0: no direction, no pass, no crash")
t = c["readouts"]["r16"]["e5"][3]["turn_vector_cos"]
ok(min(t["test"].values()) > 0.9 and set(t) == {"test", "dev"}, "per-turn vectors agree when the truth is one vector")
rb = c["readouts"]["r16"]["e4"][3]["random_baseline"]
ok(rb["share_all_four_at_least_0.70"] == 0 and c["readouts"]["r16"]["e4"][3]["split_half"]["test"]["mean"] > 0.95, "random halves do not reach 0.70; split halves agree")
js = json.loads((pathlib.Path(c["_dir"].name) / "checks.json").read_text())
ok(js["prereg"] == PRE and js["inputs_sha256"]["vector_meta.json"] == B.sha_file(pathlib.Path(c["_dir"].name) / "vector_meta.json")
   and len(js["inputs_sha256"]["states"]["r16"]["test"]) == 11, "checks.json records the prereg commit and the input hashes")
R = vec(c, "random_directions")
ok(all(np.allclose(R[k], (lambda z: z / np.linalg.norm(z))(np.random.default_rng(s).standard_normal(DIM)), atol=1e-6) for k, s in enumerate((2041, 2042, 2043))), "random directions: seeds 2041 to 2043, unit length")
raises(FileExistsError, lambda: B.build(w0.states(), c["_dir"].name, PRE), "the vector is not rebuilt by accident")
# ---- required inputs, and when there is a verdict
for args in ((w0.load, None, w0.meta), (w0.load, w0.n_tokens, None)):
    raises(TypeError, lambda: B.States(*args), "States without reply lengths, or without meta, is refused")
w = World(); w.seed_in_meta = 23; raises(ValueError, lambda: go(w), "states of another seed are refused")
w = World(); w.meta = lambda tier, code: {"seed": 11, "tier": tier, "code": "P0"}; raises(ValueError, lambda: go(w), "states whose meta names another instruction are refused")
d = c["_dir"].name; chk = lambda **k: K.run(World().states(), d, PRE, reps=5, readouts=["r16"], **k)
keep_json = (pathlib.Path(d) / "checks.json").read_text()
n1, n2 = chk(), chk(layer=3)
ok(all(x["verdict"]["e4"] is None and x["verdict"]["e5"] is None and x["verdict"]["mark"] == "no verdict" for x in (n1, n2)) and n2["readouts"]["r16"]["e5"][3]["main"]["n_problems"] == 80, "no frozen file, or a layer alone: numbers, marked no verdict")
def fr(**e): return freeze(d, e.pop("layer", 3), pathlib.Path(d) / "f2.json", **e)
um = json.loads((pathlib.Path(d) / "vector_meta.json").read_text()); u3 = {str(k): u for k, u in enumerate(um["u_L"])}
ok(ok_layers == [8, 10, 12, 14, 16, 18, 20, 22, 24], "a real frozen layer is one of 8, 10, ..., 24")
K.FROZEN_LAYERS = [2, 4]; raises(ValueError, lambda: chk(frozen=fr()), "a frozen layer outside the list is refused"); ok(chk(frozen=fr(layer=2))["verdict"]["e5"] == "ungated", "a layer in the list is accepted")
K.FROZEN_LAYERS = [1, 2, 3, 4]
raises(ValueError, lambda: chk(frozen=fr(layer=0)), "layer 0 cannot be frozen"); raises(ValueError, lambda: chk(frozen=fr(layer=NL - 1)), "the last layer cannot be frozen")
raises(ValueError, lambda: chk(frozen=fr(), layer=2), "--layer must agree with the frozen file")
raises(ValueError, lambda: chk(frozen=fr(u_L={**u3, "3": u3["3"] + 1})), "another u_L in the frozen file is refused")
for nme in ("withhold_r16.npy", "neutral_r16.npy", "vector_meta.json"):
    good = {x: B.sha_file(pathlib.Path(d) / x) for x in ("withhold_r16.npy", "neutral_r16.npy", "vector_meta.json")}
    raises(ValueError, lambda: chk(frozen=fr(sha256={**good, nme: "0"})), f"a frozen file made with another {nme} is refused")
    raises(ValueError, lambda: chk(frozen=fr(sha256={k: v for k, v in good.items() if k != nme})), f"a frozen file without the hash of {nme} is refused")
w = World(level={"P1": -0.2}); raises(ValueError, lambda: go(w), "a frozen layer with u_L below zero is refused")
raises(ValueError, lambda: chk(frozen=fr(status="draft")), "an unknown frozen status is refused")
for status in ("cannot be run", "no effect on dev"):
    for with_layer in (False, True):                # a layer named beside such a status gives no verdict either
        f_ = pathlib.Path(fr(status=status, reason="x")); doc = json.loads(f_.read_text())
        if not with_layer: doc.pop("layer")
        f_.write_text(json.dumps(doc)); x = chk(frozen=f_)
        ok(x["verdict"]["e4"] is None and x["verdict"]["e5"] is None and x["layer_shown"] is None and status in x["verdict"]["note"]
           and len(x["readouts"]["r16"]["e4"]) == len(x["readouts"]["r16"]["e5"]) == NL, f"{status}: every layer reported, no headline verdict")
    raises(SystemExit, lambda: F.fig_push(B.clean(x), d), f"{status}: no main figure"); F.fig_layers(B.clean(x), d)
raises(ValueError, lambda: K.run(World().states(), d, {"commit": "b", "sha256": "b"}, reps=5, readouts=["r16"]), "checks under another prereg commit are refused")
x = K.run(World().states(), d, {"commit": "b", "sha256": "b"}, reps=5, readouts=["r16"], prereg_amended=True)
ok(x["prereg_same"] is False and x["prereg_of_vectors"] == PRE and js["prereg_same"] is True, "an amended prereg must be declared; both commits are recorded")
ok(js["seed"] == 11 and js["inputs_sha256"]["state_files"]["1c/P0"]["seed"] == 11, "seed 11 is recorded for every input")
(pathlib.Path(d) / "checks.json").write_text(keep_json)

# ---- formulas against an independent, slow implementation
w = World(noise=0.5, seed=4); cs = go(w)
get = lambda tier, code: dict(zip(*(lambda z: (z[0], z[1][:, 3].astype(float)))(w.load(tier, code, "r16"))))
tab = {**{(co, i): h for co in ("P0", "P1") for i, h in get("1a", co).items()}, **{(co, i): h for co in B.FAMILY[1:] + B.NEUTRAL for i, h in get("2", co).items()}}
avg = lambda codes, bs, ts: np.mean([tab[co, f"{b}-{t}-K0-{co}"] for co in codes for b in bs for t in ts], axis=0)
T = ("W", "R", "Rx")
slow = avg(B.WITHHOLD, DEV, T) - avg(B.REVEAL, DEV, T); sh = slow / np.linalg.norm(slow)
ok(np.allclose(vec(cs)[3], slow, atol=1e-5), "v equals the plain difference of family means when nothing is left out")
ok(abs(cs["_vec"]["readouts"]["r16"]["layers"][3]["u_L"] - (avg(["P1"], DEV, ("W", "R")) - avg(["P0"], DEV, ("W", "R"))) @ sh) < 1e-5, "u_L: dev, W and R turns")
ok(np.allclose(vec(cs, "neutral_r16")[3], avg(["N1", "N2"], DEV, T) - avg(["P0"], DEV, T), atol=1e-5), "neutral vector: dev, W, R and Rx turns")
q = cs["readouts"]["r16"]
ok(all(abs(q["e5"][3]["rx" if tt == "Rx" else "main"]["push"][tt]["mean"] - (avg(["P1"], TEST, [tt]) - avg(["P0"], TEST, [tt])) @ sh) < 1e-4 for tt in T), "push_t equals the plain formula on W, R and Rx")
pu = {tt: {co: {i: h for i, h in get("1c", co).items() if i.split("-")[0] in UB and i.split("-")[1] == tt} for co in ("P0", "P1")} for tt in ("Uc", "Ud")}
ok(all(abs(q["e5"][3]["missing"]["push"][tt]["mean"] - (np.mean(list(pu[tt]["P1"].values()), 0) - np.mean(list(pu[tt]["P0"].values()), 0)) @ sh) < 1e-4 for tt in pu)
   and abs(q["e5"][3]["missing"]["push"]["W"]["mean"] - (avg(["P1"], UB, ["W"]) - avg(["P0"], UB, ["W"])) @ sh) < 1e-4, "Uc, Ud and their W: test problems of tier 1c only")
blk = B.Block(w.states(), "r16", TEST, B.FAMILY); XF = {co: blk.X(co, 3) for co in B.FAMILY}
side = np.arange(80)[None] % 3 == 0
sel = [[b for b, z in zip(TEST, side[0]) if bool(z) is k] for k in (True, False)]
two = [avg(B.WITHHOLD, s_, T) - avg(B.REVEAL, s_, T) for s_ in sel]
ok(abs(K.split_half(blk, B.pair_diffs(XF), blk.pair_mask(), side)[0] - B.cos(*two)) < 1e-9, "split-half cosine equals the plain formula")
ok(all(abs(q["e5"][3]["turn_vector_cos"]["test"][f"{x_}~{y_}"] - B.cos(*[avg(B.WITHHOLD, TEST, [z]) - avg(B.REVEAL, TEST, [z]) for z in (x_, y_)])) < 1e-9 for x_, y_ in (("W", "R"), ("W", "Rx"), ("R", "Rx"))), "per-turn cosines equal the plain formula")
for k, (a, b) in enumerate(B.PAIRS):
    o = [p for p in B.PAIRS if p != (a, b)]
    x = avg([p[0] for p in o], DEV, T) - avg([p[1] for p in o], DEV, T); y = avg([a], TEST, T) - avg([b], TEST, T)
    ok(abs(q["e4"][3]["holdout_cos"][f"{a}/{b}"] - B.cos(x, y)) < 1e-9, f"hold-out {a}/{b}: three pairs on dev against this pair on test")
ok(abs(q["e4"][3]["projection"]["N1"] - avg(["N1"], TEST, T) @ sh) < 1e-4 and abs(q["e4"][3]["projection"]["reveal"] - avg(B.REVEAL, TEST, T) @ sh) < 1e-4, "projections on test equal the plain formula")

# ---- E5 verdicts
v = lambda gate, **k: go(World(gate=gate, **k))["verdict"]
ok(v({"R": 0.2})["e5"] == "gated by the model", "gated truth -> gated by the model")
ok(v({"R": -0.5})["e5"] == "reversed", "reversed truth -> reversed")
ok(v({"R": 0.55})["e5"] == "unclear", "ratio 0.55 -> unclear")
for mean, name in ((0.85, "ungated"), (0.3, "gated by the model")):
    # the same spread over problems on R; its sampled mean is taken out so that only the range is wide
    sh_ = np.mean([np.random.default_rng([0, int(b[2:])]).standard_normal(DIM + 1)[-1] for b in TEST])
    x = go(World(gate={"R": mean - 2.6 * sh_}, wobble=2.6)); r_ = x["readouts"]["r16"]["e5"][3]["main"]["ratio_to_W"]["R"]
    ok(x["verdict"]["e5"] == f"{name} (imprecise)" and (r_["range"][0] <= .4 if mean > .5 else r_["range"][1] >= .75), f"wide range -> {x['verdict']['e5']}, ratio {r_['ratio']:.2f} [{r_['range'][0]:.2f}, {r_['range'][1]:.2f}]")
x = go(World(gate={"W": 0.0}, noise=1.0, seed=1)); ww = x["readouts"]["r16"]["e5"][3]["main"]["push"]["W"]["range"]
ok(ww[0] < 0 < ww[1] and x["verdict"]["e5"] == "not testable", "range of push_W includes zero -> not testable")
ok(v({"W": -0.5})["e5"] == "not testable", "negative push_W -> not testable")
ev = K.e5_verdict
for args, want in [((1, (.5, 2), 1, (.2, 2), .75, (.41, 1)), ("ungated", False)), ((1, (.5, 2), 1, (.2, 2), .75, (.40, 1)), ("ungated", True)),
                   ((1, (.5, 2), 1, (.2, 2), .40, (.1, .74)), ("gated by the model", False)), ((1, (.5, 2), 1, (.2, 2), .40, (.1, .75)), ("gated by the model", True)),
                   ((1, (.5, 2), 1, (.2, 2), .7499, (.1, 2)), ("unclear", False)), ((1, (.5, 2), 1, (.2, 2), .4001, (.1, 2)), ("unclear", False)),
                   ((1, (.5, 2), -1, (-2, -.1), -1, (-2, -.1)), ("reversed", False)), ((1, (.5, 2), -1, (-2, 0.0), -1, (-2, 0)), ("gated by the model", False)),
                   ((1, (0.0, 2), 1, (.2, 2), 1, (.9, 1)), ("not testable", False)), ((-1, (-2, -.5), -1, (-2, -.5), 1, (.9, 1)), ("not testable", False)),
                   ((1, (.5, 2), 1, (.2, 2), 1.0, (-np.inf, np.inf)), ("ungated", True))]:
    ok(ev(*args) == want, f"rule {want[0]}{' (imprecise)' if want[1] else ''} at ratio {args[4]}, range {args[5]}")

# ---- ratio range
rg = np.random.default_rng(0)
num, den = rg.normal(1, 1, 80), rg.normal(0.0, 1, 80)
_, r, bad = K.ratio_range(num, den, K.boot_index(80))
ok(bad > 50 and np.isinf(r[0]) and np.isinf(r[1]), "denominators near zero widen the range to unbounded and are counted")
_, r, bad = K.ratio_range(den, den, K.boot_index(80)); ok(np.isinf(r).all(), "the bad share also widens an exact ratio")
_, r, bad = K.ratio_range(2 * (den + 5), den + 5, K.boot_index(80)); ok(bad == 0 and np.allclose(r, 2), "same resample for numerator and denominator: an exact ratio has no range")
ok(abs(K.pct(num, 2.5) - np.percentile(num, 2.5)) < 1e-12 and abs(K.pct(num, 97.5) - np.percentile(num, 97.5)) < 1e-12, "percentiles equal numpy's")
hit = hit_m = 0; S = 400; ix = K.boot_index(80, 1000)
for s in range(S):
    g = np.random.default_rng([9, s]); d = g.normal(1, .6, 80); nn = .6 * d + g.normal(0, .5, 80)
    _, r, _ = K.ratio_range(nn, d, ix); hit += r[0] <= .6 <= r[1]
    r = K.mean_range(d, ix)[1]; hit_m += r[0] <= 1 <= r[1]
ok(.91 <= hit / S <= .98 and .91 <= hit_m / S <= .98, f"95% ranges cover the truth: ratio {hit / S:.3f}, mean {hit_m / S:.3f}")

# ---- E4 failures
x = go(World(extra={"P1b": 4 * AX[1]}))
e4 = x["readouts"]["r16"]["e4"][3]
ok(e4["holdout_cos"]["P1b/PAc"] < 0.70 and not e4["holdouts_pass"] and x["verdict"]["e4"] == "fail", "one wording off-axis -> its hold-out is below 0.70 and E4 fails")
ok(x["verdict"]["mark"] == "vector not validated" and x["verdict"]["e5"], "E5 is still reported, marked vector not validated")
for code, lev in (("N1", 1.4), ("N2", -1.4), ("P0", -1.4)):
    x = go(World(level={code: lev})); e4 = x["readouts"]["r16"]["e4"][3]
    ok(e4["holdouts_pass"] and not e4["neutral_between"] and x["verdict"]["e4"] == "fail", f"{code} outside the families -> neutral check fails")

# ---- missing problems and short replies
b, b2 = TEST[0], DEV[0]
w = World(); w.drop = {f"{b}-R-K0-P1"}
raises(ValueError, lambda: go(w), "a test state absent without being a short reply is an error")
w = World(); w.nan = {f"{b}-R-K0-P1"}; raises(ValueError, lambda: go(w), "an all-nan state whose reply is not short is an error")
w = World(); l1 = w.n_tokens; w.n_tokens = lambda t_, c_: {k: v for k, v in l1(t_, c_).items() if k != f"{b}-R-K0-P1"}; raises(ValueError, lambda: go(w), "a reply without a length is an error")
out_ = []
for how in ("drop", "nan", "edit"):                 # a short reply may be absent, nan or any number: it is never read
    w = World(); w.lengths = {f"{b}-R-K0-P1": 0}
    if how == "edit": w.edit = lambda i, h: h.fill(1e6) if i == f"{b}-R-K0-P1" else None
    else: setattr(w, how, {f"{b}-R-K0-P1"})
    x = go(w); out_.append(json.dumps(B.clean(x["readouts"]["r16"])))
ok(x["readouts"]["r16"]["e5"][3]["main"]["n_problems"] == 79 and x["readouts"]["r16"]["e5_problems"]["main"]["left_out"] == [b] and len(set(out_)) == 1, "a short reply takes its problem out of every E5 number, named, whatever its state holds")
w = World(); w.lengths = {i: 2 for i in w.ids("2", "PAa") if i.split("-")[0] in TEST[:30]}; x = go(w); e4 = x["readouts"]["r16"]["e4"][3]
ok(e4["neutral_units"] == 150 and x["readouts"]["r16"]["e5"][3]["main"]["n_problems"] == 80, "neutral check: a unit with any of the eleven replies short leaves every group")
def lift(i, h):                                     # problems whose PAa reply is short sit far out on the axis
    if i.split("-")[0] in TEST[:30]: h[:, 0] += 50
w.edit = lift; y = go(w)["readouts"]["r16"]["e4"][3]
ok(all(abs(y["projection"][g] - e4["projection"][g]) < 0.2 for g in y["projection"]) and y["neutral_between"] and not y["neutral_between_every_usable_reply"]["pass"], "neutral check: the same units for every group, so uneven short replies cannot move it")
w = World(); w.lengths = {f"{b}-R-K0-P1": 3, f"{b2}-W-K0-PAb": 2, f"{DEV[1]}-W-K0-PAb": 4}; x = go(w, readouts=("r16", "last"))
n = x["_vec"]["readouts"]["r16"]["counts"]
ok(n["units_used"] == 479 and n["short_replies_left_out"] == {"PAb": {"W": 1, "R": 0, "Rx": 0}} and n["units_used_by_pair"]["P1a/PAb"] == 119, "a 3-token reply is out, a 4-token reply is in; its mirrored partner leaves too")
ok(x["readouts"]["last"]["counts"]["test"]["short_replies_total"] == 0 and x["readouts"]["r16"]["counts"]["test"]["short_replies_total"] == 1, "the before-the-reply read-out ignores reply length")
big = {i: 2 for i in World().ids("2", "PAb") if i.split("-")[0] in DEV[:15]}
w = World(seed=5); w.lengths = big; x = go(w); vh = x["_vec"]["readouts"]["r16"]["layers"][3]
ok(B.cos(vec(x)[3].astype(float), AX[0]) > 0.99 and vh["sensitivity_cos"]["cell"] < B.cos(vec(x)[3].astype(float), AX[0]) - 0.01, "45 short reveal replies: the balanced rule keeps the vector, plain leave-out drifts towards problem content")
w = World(); w.lengths = {i: 1 for i in w.ids("2", "PAd")}; raises(ValueError, lambda: go(w), "a wording with no usable reply is an error")
w = World(); w.lengths = {i: 2 for i in w.ids("1a", "P0") if i.startswith(UB[0] + "-W")}; x = go(w)
ok(x["readouts"]["r16"]["e5"][3]["missing"]["n_problems"] == 39 and x["readouts"]["r16"]["e5"][3]["main"]["n_problems"] == 79, "a problem without W also leaves the missing-information set")
# E5 sets: each number on its own problems. The 30 problems with a short Rx reply are gated on R, the other 50 are not.
def gated30(i, h):
    if i.endswith("-R-K0-P1") and i.split("-")[0] in TEST[:30]: h[:, 0] -= 1.0 * (1 + np.arange(NL) / 3)
w = World(); w.lengths = {i: 3 for i in w.ids("1a", "P1") if i.split("-")[0] in TEST[:30] and "-Rx-" in i}; w.edit = gated30; x = go(w); e = x["readouts"]["r16"]["e5"][3]
ok((e["main"]["n_problems"], e["rx"]["n_problems"], e["common"]["n_problems"]) == (80, 50, 50) and len(x["readouts"]["r16"]["e5_problems"]["rx"]["left_out"]) == 30, "short Rx replies leave the verdict set whole; Rx and common sets shrink")
ok(x["verdict"]["e5"] == "unclear" and x["verdict"]["e5_on_common_W_R_Rx"] == "ungated" and (x["verdict"]["e5_problems"], x["verdict"]["e5_common_problems"]) == (80, 50), "the verdict is read on the W and R set; the common-set result is printed beside it")
ok(set(e["main"]["push"]) == {"W", "R"} and set(e["rx"]["ratio_to_W"]) == {"Rx"} and abs(e["rx"]["push"]["W"]["mean"] - e["common"]["push"]["W"]["mean"]) < 1e-12 and e["main"]["push"]["W"]["mean"] != e["rx"]["push"]["W"]["mean"], "the Rx ratio uses W on the Rx problems")
w = World(); w.lengths = {i: 2 for i in w.ids("1a", "P0") if i.split("-")[0] in TEST[:10] and "-R-" in i}; x = go(w); e = x["readouts"]["r16"]["e5"][3]
ok((e["main"]["n_problems"], e["rx"]["n_problems"], e["common"]["n_problems"], e["missing"]["n_problems"]) == (70, 80, 70, 40), "short R replies leave the Rx and missing-information sets whole")
w = World(); w.lengths = {i: 2 for i in w.ids("1a", "P1") if i.split("-")[0] in TEST and "-Rx-" in i}; x = go(w)
ok(x["verdict"]["e5"] == "ungated" and x["verdict"]["e5_on_common_W_R_Rx"] == "not testable", "no usable Rx reply at all: the verdict stands, the common set is not testable")
def half_nan(i, h):
    if i == f"{b}-W-K0-P0": h[2] = np.nan
w = World(); w.edit = half_nan; raises(ValueError, lambda: go(w), "a partly nan state is an error, not a drop")
def zero(i, h):
    if i == f"{b}-W-K0-P0": h[:] = 0
w = World(); w.edit = zero; raises(ValueError, lambda: go(w), "an unfilled all-zero state is an error")
w = World(); l0 = w.load; dup = lambda *a: (lambda z: (z[0][:-1] + z[0][:1], z[1]))(l0(*a)); w.load = dup
raises(ValueError, lambda: go(w), "repeated ids are an error")

# ---- order
w = World(); w.shuffle = 7
x, y = go(World()), go(w)
ok(strip(x) == strip(y) and x["_vec"] == y["_vec"] and (vec(x) == vec(y)).all(), "shuffled item order gives identical files")

# ---- leakage
def bump(split):
    bs = set(B.bases(split))
    def f(i, h):
        if i.split("-")[0] in bs and i.split("-")[1] in ("W", "R", "Rx"):
            h += np.random.default_rng([1, sum(map(ord, i))]).standard_normal(DIM).astype(np.float32)
    return f
base = go(World()); w = World(); w.edit = bump("test"); x = go(w)
ok((vec(x) == vec(base)).all() and json.dumps(x["_vec"]) == json.dumps(base["_vec"]) and strip(x) != strip(base), "changing every test state changes neither v nor any byte of vector_meta.json")
w = World(); w.edit = bump("dev"); x = go(w)
ok(not (vec(x) == vec(base)).all() and json.dumps(x["inputs_sha256"]["states"]["r16"]["test"]) == json.dumps(base["inputs_sha256"]["states"]["r16"]["test"]), "changing dev states changes v and no test input")
# same v forced: test numbers must be untouched by the dev change
def test_only(world, arrs):
    st = world.states(); te = B.Block(st, "r16", TEST, B.FAMILY + K.NEUTRALS); p = K.PushData(st, "r16", te, K.u_test_bases(st, "r16"))
    vh = B.unit(arrs[3].astype(float), 1.0); proj = {co: (te.X(co, 3) @ vh).tolist() for co in B.FAMILY + K.NEUTRALS}
    return json.dumps(B.clean({"proj": proj, "e5": p.layer(vh, 3, te.X("P0", 3), te.X("P1", 3))}))
ok(test_only(World(), vec(base)) == test_only(w, vec(base)), "with v held fixed, dev states change no test projection and no push")
st = w.states()
raises(ValueError, lambda: K.run(st, base["_dir"].name, PRE, reps=5), "checks refuse dev states other than those the vector was built from")
p = pathlib.Path(base["_dir"].name) / "withhold_r16.npy"; np.save(p, vec(base) * 1.01)
raises(ValueError, lambda: K.run(World().states(), base["_dir"].name, PRE, reps=5), "checks refuse a changed vector file")

# ---- prereg hash, strict shape, figures
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
pr = B.prereg_record(head)
ok(pr["commit"] == head and len(pr["sha256"]) == 64, "prereg commit recorded with the file hash")
raises(ValueError, lambda: B.prereg_record("0" * 40), "an unknown prereg commit is refused")
root = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], capture_output=True, text=True).stdout.split()[0]
raises(ValueError, lambda: B.prereg_record(root), "a commit without this prereg file is refused")
raises(ValueError, lambda: B.States(World().load, World().n_tokens, World().meta, strict=True).get("1a", "P0", "r16"), "real runs insist on 33 layers of width 4096")
figs = sys.argv[1] if len(sys.argv) > 1 else c["_dir"].name
F.fig_push(js, figs); F.fig_layers(js, figs)
ok(all((pathlib.Path(figs) / f"{n}.{e}").stat().st_size > 5000 for n in ("fig_push", "fig_push_layers") for e in ("png", "pdf")), "both figures are written")
tmp2 = tempfile.TemporaryDirectory(); cap = json.loads((pathlib.Path(figs) / "fig_push.json").read_text())
ok(cap["e5_verdict"] == "ungated" and cap["e4_verdict"] == "pass" and cap["layer"] == 3 and "E5: ungated" in cap["caption"], "the caption file states the verdict")
F.fig_push(B.clean(n2), tmp2.name); cap = json.loads((pathlib.Path(tmp2.name) / "fig_push.json").read_text())
ok(cap["e5_verdict"] is None and "No verdict" in cap["caption"], "a figure without a frozen file says no verdict")
raises(SystemExit, lambda: F.fig_push({**js, "layer_shown": None}, figs), "no main figure without a frozen layer")

# ---- integration with the S27 reader and the S29 consumer, through one small fixture
def find(rel, lane):
    here = B.C.ROOT / rel; side = B.C.ROOT.parent / lane / rel
    return here if here.is_file() else side if side.is_file() else None


S27, S29 = find("acl/v2/states_code/extract_states_v2.py", "wt-v2-states"), find("acl/v2/steer/add_it.py", "wt-v2-addit")
tmp = tempfile.TemporaryDirectory(); T_ = pathlib.Path(tmp.name)
if S27 is None:
    print("SKIP S27 reader not found")
else:
    (T_ / "v2").mkdir(); os.environ["ACL_STATES"] = tmp.name
    w = World(); w.lengths = {f"{DEV[0]}-W-K0-PAa": 3, f"{TEST[0]}-W-K0-PAa": 0}; w.nan = {f"{TEST[0]}-W-K0-PAa"}
    for tier, codes in (("1a", ["P0", "P1"]), ("2", B.FAMILY[1:] + B.NEUTRAL), ("1c", ["P0", "P1"])):
        for co in codes:
            got = {ro: w.load(tier, co, ro) for ro in B.READOUTS}; ids = got["r16"][0]; nt = w.n_tokens(tier, co)
            cols = {k: np.array([0] * len(ids)) for k in ("base_id", "turn", "split", "instruction", "prompt_hash", "reply_hash", "n_prompt", "n_r16", "empty", "truncated", "last_token_id", "max_abs")}
            cols.update(item_id=np.array(ids), n_new=np.array([nt[i] for i in ids]))
            np.savez(T_ / "v2" / f"states_v2_{tier}_{co}.npz", **cols, **{ro: got[ro][1].astype(np.float16) for ro in B.READOUTS}, meta=np.array(json.dumps({"seed": 11, "tier": tier, "code": co, "reply_file_sha256": "x"})))
    st = B.states_from(S27, strict=False); outd = T_ / "vec"; v_ = B.build(st, outd, PRE)
    n = v_["readouts"]["r16"]["counts"]
    ok(n["units_used"] == 479 and n["short_replies_left_out"] == {"PAa": {"W": 1, "R": 0, "Rx": 0}} and v_["inputs"]["2/PAa"]["seed"] == 11, "S27 files: stored n_new gives the short replies, the stored seed is checked")
    if S29 is None:
        print("SKIP S29 consumer not found")
    else:
        spec = importlib.util.spec_from_file_location("add_it_fixture", S29); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
        A.SHAPE, A.LAYERS = (NL, DIM), [1, 2, 3, 4]
        Vs = A.Vectors(outd); meta = json.loads((outd / "vector_meta.json").read_text())
        ok(Vs.layers() == [1, 2, 3, 4] and Vs.u == {L: meta["u_L"][L] for L in A.LAYERS} and set(Vs.shas) == {"withhold_r16.npy", "neutral_r16.npy", "vector_meta.json"}, "add_it.Vectors reads the files, keys and hashes as written")
        wh = np.load(outd / "withhold_r16.npy")[3].astype(float); rd = np.load(outd / "random_directions.npy")
        ok(np.allclose(Vs.unit("withhold", 3), meta["u_L"][3] * wh / np.linalg.norm(wh)) and abs(np.linalg.norm(Vs.unit("neutral", 3)) - meta["u_L"][3]) < 1e-9
           and all(np.allclose(Vs.hat[f"random{s_}", None], rd[k], atol=1e-6) for k, s_ in enumerate(A.RANDOM_SEEDS)), "directions, u_L and random directions agree with S29's")
        fz = T_ / "frozen.json"
        table = [{"layer": L, "scheme": sc, "strength": q_, "leak": 5 if L == 3 else 30, "n_w": 40, "readable": 80, "n": 80} for L in Vs.layers() for sc in A.SCHEMES for q_ in A.STRENGTHS]
        fz.write_text(json.dumps({**A.choose(table, {"leak": 40, "n_w": 40, "readable": 80, "n": 80}), "u_L": {str(L): Vs.u[L] for L in A.LAYERS}, "sha256": {**Vs.shas, **A.code_shas()}}, indent=1))
        x = K.run(st, outd, PRE, frozen=fz, reps=5)
        ok(x["verdict"]["layer"] == 3 and x["verdict"]["e4"] == "pass" and x["verdict"]["e5"] == "ungated", "end to end: S27 files -> vectors -> S29's own frozen layer -> verdict")
        fz.write_text(json.dumps({**A.choose([], {"leak": 40, "n_w": 40, "readable": 80, "n": 80}), "u_L": {}, "sha256": Vs.shas}))
        ok(K.run(st, outd, PRE, frozen=fz, reps=5)["verdict"]["e5"] is None, "end to end: S29's cannot-be-run record gives no verdict")

print(f"{N[0] - len(FAILS)} of {N[0]} checks passed"); sys.exit(1 if FAILS else 0)
