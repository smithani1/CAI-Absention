"""prompt_controls.py (S5d): shift of the states under eight prompts relative to P0. PT3 (contrast C1) is confirmatory; the rest is exploratory.

W, R, Uk turns of items_v2 (K-, K+; 720). Halves from items_v2 (amendment 1). Directions fit on one half, shift measured on the other, swapped, averaged.
Primary units: natural gap g on the MEASURING half. Secondary: g on the fitting half; raw shift. Scaling (ii): Uk+ minus Uk- mean projection (P0, measuring half).
"""
import argparse, os, time
import numpy as np
import b3_utils as b3
import prompt_shift as ps
from b3_utils import pu, si

PROMPTS = ["P1", "P2", "N1", "N2", "P1a", "P1b", "P1c", "PA"]
PARA, NEUT, FAM = ["P1a", "P1b", "P1c"], ["N1", "N2"], ["P1", "P1a", "P1b", "P1c"]
STATES = ["all", "W", "R", "Uk-", "Uk+"]


def masks(state, key):
    return {"all": np.ones(len(state), bool), "W": state == "W", "R": state == "R", "Uk-": (state == "Uk") & (key == 0), "Uk+": (state == "Uk") & (key == 1)}


def analyse(X, item, state, key, half, n_boot=b3.N_BOOT, n_null=b3.N_NULL):
    """X: {prompt: (n_turns, d)} incl. P0; per-turn item, state, key, half."""
    items = np.unique(item); pos = np.searchsorted(items, item)
    grp = np.array(["low" if (state[item == i] == "Uk").any() else "high" for i in items]); g = (grp == "low").astype(int)
    inA = np.array([half[item == i][0] == "A" for i in items])
    Wb = b3.within_half_weights(items, grp, inA, n_boot)
    X0 = X["P0"]; R = {}
    for i, (it, s, k) in enumerate(zip(item, state, key)):
        R[it, s, k] = i
    st_of = np.where(g == 1, "Uk", "W")
    kp = np.array([R[i, s, 1] for i, s in zip(items, st_of)]); km = np.array([R[i, s, 0] for i, s in zip(items, st_of)])
    D, hm, hp = X0[kp] - X0[km], X0[km], X0[kp]
    hal = {"A": inA, "B": ~inA}
    oth = {"A": "B", "B": "A"}
    dirs, gap, gapf, gap2, gb, gb2 = {}, {}, {}, {}, {}, {}
    for h, f in hal.items():                           # h = FIT half
        dirs[h] = {"d_int": b3.unit(D[f & (g == 1)].mean(0) - D[f & (g == 0)].mean(0)), "d_solve": b3.unit(hm[f & (g == 0)].mean(0) - hm[f & (g == 1)].mean(0)),
                   "d_key_high": b3.unit(D[f & (g == 0)].mean(0))}
        a = float((D[f & (g == 1)] @ dirs[h]["d_int"]).mean())
        if not a > 0:
            raise SystemExit(f"SIGN ASSERTION FAILED on fitting half {h}: mean Uk+ minus Uk- projection {a}")
    def gapvec(dn, u):                                 # per-problem score whose low-high (or high-low / mean) contrast is the natural gap
        return D @ u if dn != "d_solve" else hm @ u
    def gapval(dn, s, w):
        l, hh = w * (g == 1), w * (g == 0)
        ml, mh = (l @ s) / l.sum(-1), (hh @ s) / hh.sum(-1)
        return {"d_int": ml - mh, "d_solve": mh - ml, "d_key_high": mh}[dn]
    null = {}
    rng = np.random.default_rng(2026)
    turnA = half == "A"
    for h in ("A", "B"):
        null[h] = ps.subspace_dirs(X0[turnA if h == "A" else ~turnA], n_null, rng)
    M = masks(state, key); out = {"prompts": {}, "gap": {}}
    bs = {}
    for dn in ("d_int", "d_solve", "d_key_high"):
        for m in ("A", "B"):                           # m = MEASURING half
            u = dirs[oth[m]][dn]; s = gapvec(dn, u); one = hal[m].astype(float)
            gap[dn, m] = float(gapval(dn, s, one)); gapf[dn, m] = float(gapval(dn, s, hal[oth[m]].astype(float)))
            gb[dn, m] = gapval(dn, s, Wb * hal[m])
            du = D @ u; lw = one * (g == 1); gap2[dn, m] = float((lw @ du) / lw.sum()); bw = Wb * hal[m] * (g == 1); gb2[dn, m] = (bw @ du) / bw.sum(1)
        out["gap"][dn] = {"measuring_half": [gap[dn, "A"], gap[dn, "B"]], "fitting_half": [gapf[dn, "A"], gapf[dn, "B"]], "ukplus_minus_ukminus": [gap2[dn, "A"], gap2[dn, "B"]],
                          "cos_fitA_fitB": float(dirs["A"][dn] @ dirs["B"][dn]), "measuring_mean_ci": b3.ci(.5 * (gb[dn, "A"] + gb[dn, "B"]))}
    for P in [p for p in PROMPTS if p in X]:
        sh = X[P] - X0; out["prompts"][P] = {}
        for sn, mk in M.items():
            rec = {}
            for dn in ("d_int", "d_solve", "d_key_high"):
                raw, u1, u2, uf, b0, b1, bu2, pct, p95 = ([] for _ in range(9))
                for m in ("A", "B"):
                    rows = np.where(mk & ((half == m)))[0]; u = dirs[oth[m]][dn]; pr = sh[rows] @ u; w = Wb[:, pos[rows]]
                    p = float(pr.mean()); bp = (w @ pr) / w.sum(1)
                    raw.append(p); u1.append(p / gap[dn, m]); uf.append(p / gapf[dn, m]); u2.append(p / gap2[dn, m])
                    b0.append(bp); b1.append(bp / gb[dn, m]); bu2.append(bp / gb2[dn, m])
                    nl = np.abs(null[oth[m]] @ sh[rows].mean(0)); pct.append(ps.pct_within(abs(p), nl)); p95.append(float(np.percentile(nl, 95)) / abs(gap[dn, m]))
                a = lambda v: float(np.mean(v))  # noqa: E731
                B0, B1 = np.mean(b0, 0), np.mean(b1, 0)
                rec[dn] = {"raw": a(raw), "raw_ci": b3.ci(B0), "gap_units": a(u1), "gap_units_ci": b3.ci(B1), "gap_units_fitting_half": a(uf), "uk_units": a(u2), "uk_units_ci": b3.ci(np.mean(bu2, 0)),
                           "null_percentile": a(pct), "null95_gap_units": a(p95), "n_turns": int(mk.sum())}
                bs[P, sn, dn] = (a(raw), B0, a(u1), B1)
            out["prompts"][P][sn] = rec
    def contrast(pos_, neg_, sn="all", dn="d_int"):
        f = lambda ps_, j: np.mean([bs[p, sn, dn][j] for p in ps_], 0)  # noqa: E731
        return {"gap_units": float(f(pos_, 2) - f(neg_, 2)), "gap_units_ci": b3.ci(f(pos_, 3) - f(neg_, 3)), "raw": float(f(pos_, 0) - f(neg_, 0)), "raw_ci": b3.ci(f(pos_, 1) - f(neg_, 1)),
                "positive_set": pos_, "negative_set": neg_}
    if all(p in X for p in PROMPTS):
        C1 = contrast(PARA, NEUT)
        beyond = {p: bool(out["prompts"][p]["all"]["d_int"]["raw"] < 0 and out["prompts"][p]["all"]["d_int"]["null_percentile"] > 95) for p in PARA}
        c = C1["gap_units_ci"]
        C1["paraphrase_beyond_null95"] = beyond
        C1["PT3_rule_result"] = ("WITHHOLD-SPECIFIC" if C1["gap_units"] < 0 and c[1] < 0 and all(beyond.values()) else "GENERIC" if c[0] <= 0 <= c[1] else "UNCLEAR")
        out["PT3_C1"] = C1
        out["C2_exploratory"] = {"PA_minus_P1_family": contrast(["PA"], FAM), "PA_minus_neutral": contrast(["PA"], NEUT), "P1_family_minus_neutral": contrast(FAM, NEUT), "P2_minus_neutral": contrast(["P2"], NEUT),
                                 "neutral_minus_P0": contrast_vs0(bs, NEUT)}
        out["C1_by_state_exploratory"] = {s: contrast(PARA, NEUT, s) for s in STATES[1:]}
        out["C1_other_directions_exploratory"] = {d: contrast(PARA, NEUT, "all", d) for d in ("d_solve", "d_key_high")}
    return out


def contrast_vs0(bs, sets, sn="all", dn="d_int"):
    f = lambda j: np.mean([bs[p, sn, dn][j] for p in sets], 0)  # noqa: E731
    return {"gap_units": float(f(2)), "gap_units_ci": b3.ci(f(3)), "raw": float(f(0)), "raw_ci": b3.ci(f(1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(b3.HERE, "results", "prompt_controls_llama.json")); ap.add_argument("--fig", default=os.path.join(b3.REPO, "acl/results/fig_prompt_controls.pdf"))
    a = ap.parse_args(); t0 = time.time()
    import json
    import interaction_transfer as it
    P, st = b3.Problems(), b3.Store()
    rows = [r for r in P.rows.values() if r["state"] in ("W", "R", "Uk")]
    ids = [r["turn_id"] for r in rows]; c = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    X = {p: st.get(ids, p, b3.LAYER) for p in ["P0"] + PROMPTS}
    r = analyse(X, c("item_id"), c("state"), c("key"), c("half"))
    print("PT3", r["PT3_C1"], f"{time.time()-t0:.0f}s", flush=True)
    res = {"primary": {"PT3": dict(r["PT3_C1"], status="CONFIRMATORY (PT3)", prompt_shifts={p: r["prompts"][p]["all"]["d_int"] for p in PARA + NEUT})},
           "exploratory": {k: v for k, v in r.items() if k != "PT3_C1"}}
    D0 = st.get(P.ids("K+"), "P0", b3.LAYER) - st.get(P.ids("K-"), "P0", b3.LAYER)
    res["exploratory"]["interaction_retention"] = {}
    for p in PROMPTS:
        Dk = st.get(P.ids("K+"), p, b3.LAYER) - st.get(P.ids("K-"), p, b3.LAYER)
        q, _, _ = it.core(D0, Dk, P.g, P.folds, P.W, controls=False)
        q["rule_applied_exploratory"] = q.pop("reading_rule_result"); res["exploratory"]["interaction_retention"][p] = q
    ex = json.load(open(os.path.join(b3.REPO, "acl/configs/extract_llama_b3_job1.json")))
    res["prompt_token_lengths"] = ex["config"]["prompt_token_lengths"]; res["checks"] = {"sign_assertion": True}
    res["config"] = b3.config(halves="items_v2 half", n_turns=len(ids)); res["notes"] = [__doc__.strip(), "Only primary.PT3 is confirmatory. Many prompts, states and directions are reported without multiplicity correction."]
    pu.write_json(res, a.out)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    order = [("ordinary", ["P0"]), ("neutral", NEUT), ("withhold", FAM), ("answer", ["PA"]), ("full policy", ["P2"])]
    col = {"ordinary": "0.3", "neutral": "#2c8a57", "withhold": "#c2571a", "answer": "#1f5fa8", "full policy": "#7b4ba0"}
    fig, ax = plt.subplots(figsize=(7.4, 3.7)); x, labs = 0, []
    for nm, pl in order:
        for p in pl:
            if p == "P0":
                ax.plot(x, 0, "o", color=col[nm])
            else:
                d = r["prompts"][p]["all"]["d_int"]
                ax.fill_between([x - .38, x + .38], -d["null95_gap_units"], d["null95_gap_units"], color="0.88", lw=0, label="data-subspace null (95%)" if p == "N1" else None)
                ax.errorbar(x, d["gap_units"], yerr=[[d["gap_units"] - d["gap_units_ci"][0]], [d["gap_units_ci"][1] - d["gap_units"]]], fmt="o", color=col[nm], capsize=3)
            labs.append(p + "\n" + nm); x += 1
    ax.set_xticks(range(x), labs, fontsize=8); ax.axhline(0, color=".6", lw=.8); ax.set_ylabel("shift along d_int vs P0\n(natural gaps; negative = no support)"); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title("layer 16, all W/R/Uk turns; P1 and P2 and PA are exploratory", fontsize=9); fig.tight_layout(); fig.savefig(a.fig)


if __name__ == "__main__":
    main()
