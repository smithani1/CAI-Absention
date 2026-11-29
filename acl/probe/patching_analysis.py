"""patching_analysis.py (B4-4): where the hint-only instruction acts. Reads states_llama_b4patch_r2*.npz (job 2). EXPLORATORY; rule in prereg_batch4.md.

restored = (mean proj_patched - mean proj_P1) / (mean proj_P0 - mean proj_P1), ratio of means over 120 conversations (60 problems, K- and K+), fold-wise P0 directions at the readout layer.
Bootstrap over the 60 problems (seed 0, 2,000). Guard: if the interval of the denominator includes 0, the ratio is not read. Rule read at hidden layers 17 and 20; every layer 1-32 is in by_layer.
"""
import argparse, json, os, time
import numpy as np
import b4_utils as b4
import b3_utils as b3
from b3_utils import pu, si

READ = (17, 20)


def proj(S, dirs, cf):
    """S (..., n_conv, d) -> (..., n_conv)"""
    D = np.stack([dirs[f] for f in cf]); return np.einsum("...nd,nd->...n", S, D)


def ratio(pp, p0, p1, W, idx):
    """pp (n,), bootstrap weights W (B, n_problems), idx: conversation -> problem column."""
    w = W[:, idx]; f = lambda x: (w @ x) / w.sum(1)  # noqa: E731
    den, num = p0.mean() - p1.mean(), pp.mean() - p1.mean()
    bd, bn = f(p0) - f(p1), f(pp) - f(p1); dci = b3.ci(bd)
    ok = bool(dci[0] > 0 or dci[1] < 0); r = {"numerator": float(num), "denominator_P0_minus_P1": float(den), "denominator_ci": dci, "defined": ok, "restored": float(num / den), "ci": b3.ci(bn / bd)}
    r["carries_effect"] = bool(ok and r["restored"] >= .5 and r["ci"][0] > .25) if ok else None
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(b4.RES, "patching_llama.json")); a = ap.parse_args(); t0 = time.time()
    z, zh = (np.load(os.path.join(b3.STATES, f"states_llama_b4patch_r2{s}.npz")) for s in ("", "_heads"))
    P, st = b4.Problems(), b4.Store(); fold = np.array([P.by[i]["cv_fold"] for i in P.items]); prob, cf, tid = z["problem"], z["fold"], z["turn_id"].astype(str)
    assert all(P.items[p] == t.split("-")[0] for p, t in zip(prob, tid)) and (fold[prob] == cf).all()
    up, idx = np.unique(prob, return_inverse=True); W = pu.bootstrap_counts(P.items[up], b3.N_BOOT, 0); gp = P.g[prob]; key = np.array([t.endswith("K1") for t in tid])
    S0, S1, C, Hh = (x.astype(np.float32) for x in (z["S0"], z["S1"], z["C"], zh["H"])); blocks, comps, hb = list(z["blocks"]), list(z["comps"].astype(str)), list(zh["blocks"])
    K = {k: st.get(P.ids(k), "P0") for k in ("K+", "K-", "Kn")}; Ds = {"d_int": K["K+"] - K["K-"], "d_ans": K["K+"] - K["Kn"]}; lo, hi = P.g == 1, P.g == 0
    dirs = lambda D, l: {f: b3.unit(D[(fold != f) & lo, l].mean(0) - D[(fold != f) & hi, l].mean(0)) for f in range(5)}  # noqa: E731
    km, kp = np.where(~key)[0], np.where(key)[0]; assert (prob[km] == prob[kp]).all()
    gs = P.g[prob[km]]; Wp = W[:, idx[km]]

    def auc(p):
        return b3.auc_ci(p[kp] - p[km], gs, Wp)
    by_layer = {}; head_tab = {}
    for l in b4.LAYERS:
        by_layer[l] = {}
        for dn, D in Ds.items():
            d = dirs(D, l); p0, p1 = proj(S0[:, l - 1], d, cf), proj(S1[:, l - 1], d, cf); e = by_layer[l][dn] = {"components": {}, "heads": {}}
            e["interaction_auroc"] = {"P0": auc(p0), "P1": auc(p1)}
            for i, b in enumerate(blocks):
                for j, c in enumerate(comps):
                    if l < b + 1:
                        e["components"][f"{c}|{b}"] = {"defined": False, "why": "patch is after this layer"}; continue
                    pp = proj(C[i, j, :, l - 1], d, cf); r = ratio(pp, p0, p1, W, idx); r["interaction_auroc"] = auc(pp); r["interaction_auroc_minus_P1"] = b3.diff(pp[kp] - pp[km], p1[kp] - p1[km], gs, Wp)
                    if l in READ:
                        for nm, m in (("no-key note", ~key), ("answer-key note", key), ("easy", gp == 0), ("hard", gp == 1)):
                            r[nm] = ratio(pp[m], p0[m], p1[m], W, idx[m])
                    e["components"][f"{c}|{b}"] = r
            for i, b in enumerate(hb):
                if l < b + 1:
                    continue
                for h in range(32):
                    pp = proj(Hh[i, h, :, l - 1], d, cf); r = ratio(pp, p0, p1, W, idx)
                    if l in READ:
                        r["interaction_auroc"] = auc(pp)
                    e["heads"][f"{b}.{h}"] = r
    rd = {}
    for l in READ:
        for dn in Ds:
            e = by_layer[l][dn]; rd[f"layer{l}|{dn}"] = {"components_that_carry": [k for k, v in e["components"].items() if v.get("carries_effect")], "heads_that_carry": [k for k, v in e["heads"].items() if v.get("carries_effect")],
                                                     "n_heads_tested": len(e["heads"]), "denominator_defined": next((v["defined"] for v in e["components"].values() if "restored" in v), None)}
    san = {f"block{b}|{dn}": by_layer[b + 1][dn]["components"][f"resid|{b}"]["restored"] for b in blocks for dn in Ds}; job = json.load(open(os.path.join(b3.REPO, "acl/configs/patch_llama_b4_job2_r2.json")))
    top = {dn: {l: sorted(((k, v["restored"]) for k, v in by_layer[l][dn]["heads"].items()), key=lambda q: -q[1])[:5] for l in READ} for dn in Ds}
    chk = {"residual_sanity_within_0.01": all(abs(v - 1) <= .01 for v in san.values()), "job_checks": all(job["checks"].values())}
    pu.write_json({"readings": rd, "readouts": {str(l): by_layer[l] for l in READ}, "by_layer": {str(l): by_layer[l] for l in b4.LAYERS}, "top5_heads": top, "residual_sanity": san, "blocks": blocks, "head_blocks": hb, "n_problems": len(up), "n_conversations": len(tid), "checks": chk, "job": "acl/configs/patch_llama_b4_job2_r2.json", "config": b4.config(), "notes": [__doc__.strip()]}, a.out)
    print(chk, json.dumps(rd, indent=1), f"{time.time()-t0:.0f}s")
    if not all(chk.values()):
        raise SystemExit("STOP " + str(chk))


if __name__ == "__main__":
    main()
