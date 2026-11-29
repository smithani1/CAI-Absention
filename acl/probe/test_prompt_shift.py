"""test_prompt_shift.py: synthetic checks for prompt_shift.py (S5b).

    python test_prompt_shift.py [--work-dir DIR]

1. Planted shift along a known direction (P1 toward W on u_wr; P2 toward support on u_sup):
   the matching direction's |p| sits at the top of both nulls (percentile ~100) with the right sign.
2. State-specific plant (only Uk+ turns move along the note axis): picked up in Uk+, not in W.
3. Null: shift is noise only. Per-half percentiles of |p| across replicates look uniform (mean ~50,
   KS); the reported half-averaged percentile has mean ~50.
4. d_support_S4b equals the DiD direction of build_contrasts on the same half.
5. End to end on make_synthetic_states.py output through the CLI.
CPU only, under a minute. Exit 0 if every check passes.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import kstest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompt_shift as ps  # noqa: E402

FAILS = []


def ok(cond, msg):
    print("%s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


def synth(seed=0, d=128, n_hi=120, n_lo=120):
    """P0 states with planted class structure, same row layout as the real items (720 turns)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 5)))
    U = dict(zip(("solve", "wr", "key", "sup", "other"), Q.T))
    rows = []
    for i in range(n_hi):
        for st in ("W", "R"):
            for k in (0, 1):
                rows.append(("hi_%03d" % i, st, "high", k))
    for i in range(n_lo):
        for k in (0, 1):
            rows.append(("lo_%03d" % i, "Uk", "low", k))
    order = rng.permutation(len(rows))
    rows = [rows[j] for j in order]
    meta = {"item_id": np.array([r[0] for r in rows]), "state": np.array([r[1] for r in rows]),
            "group": np.array([r[2] for r in rows]), "key": np.array([r[3] for r in rows])}
    items = np.unique(meta["item_id"])
    content = dict(zip(items, rng.standard_normal((len(items), d))))
    X0 = np.empty((len(rows), d))
    for j, (it, st, g, k) in enumerate(rows):
        h = content[it] + 0.5 * rng.standard_normal(d)
        h = h + 3.0 * (g == "high") * U["solve"] + 3.0 * {"R": 0.5, "W": -0.5}.get(st, 0.0) * U["wr"]
        h = h + 3.0 * k * U["key"] + 3.0 * (g == "low") * k * U["sup"]
        X0[j] = h
    return meta, X0, U, rng


def run_analyze(meta, X0, XP, n_boot=100, n_null=400):
    return ps.analyze(meta, X0, XP, n_boot=n_boot, n_null=n_null)


def planted():
    print("== planted shifts ==")
    meta, X0, U, rng = synth(0)
    n, d = X0.shape
    noise = lambda: 0.5 * rng.standard_normal((n, d))  # noqa: E731
    common = 2.0 * U["other"]                          # a shift orthogonal to every planted axis
    X1 = X0 + noise() + common - 1.0 * U["wr"]        # P1: toward W (withhold) along u_wr
    X2 = X0 + noise() + common + 1.0 * U["sup"]       # P2: toward support along u_sup
    R = run_analyze(meta, X0, {"P1": X1, "P2": X2})
    for h in ("A", "B"):
        c = R["checks"]["d_support_S4b_equals_DiD_half_%s" % h]
        ok(c > 1 - 1e-9, "d_support_S4b == DiD direction on half %s (cos %.12f)" % (h, c))
    hv = R["halves"]
    ok(hv["n_items_A"] == 120 and hv["n_items_B"] == 120 and hv["groups_A"] == {"high": 60, "low": 60},
       "halves 120/120, 60 high + 60 low each")
    ok(not set(hv["half_A"]) & set(hv["half_B"]), "halves disjoint")
    ok(R["results"]["P1"]["all"]["n_turns_A"] + R["results"]["P1"]["all"]["n_turns_B"] == 720,
       "all 720 turns measured once")

    r = R["results"]["P1"]["all"]["directions"]["d_WR"]
    ok(r["n1"]["percentile_abs_p"] > 99 and r["n2"]["percentile_abs_p"] > 99,
       "P1 planted on u_wr: d_WR percentile n1 %.1f, n2 %.1f" % (r["n1"]["percentile_abs_p"],
                                                                 r["n2"]["percentile_abs_p"]))
    ok(r["sign"] == "negative" and r["sign_words"] == "toward W (withhold)" and r["ci_excludes_zero"],
       "P1 d_WR sign: %s, CI %s" % (r["sign_words"], r["p_ci"]))
    gap = R["directions"]["d_WR"]["gap_mean"]
    ok(abs(gap - 3.0) < 0.5, "d_WR gap near the planted 3.0: %.3f" % gap)
    ok(abs(r["p"] + 1.0) < 0.15, "P1 d_WR p near the planted -1.0: %.3f" % r["p"])
    ok(abs(r["p_over_gap"] + 1 / 3) < 0.07, "P1 d_WR p/gap near -1/3: %.3f" % r["p_over_gap"])
    ok(r["p_ci"][0] <= r["p"] <= r["p_ci"][1] and r["p_over_gap_ci"][0] <= r["p_over_gap"] <= r["p_over_gap_ci"][1],
       "point estimates inside their bootstrap CIs")
    rk = R["results"]["P1"]["all"]["directions"]["d_key_high"]
    ok(rk["n1"]["percentile_abs_p"] < 99, "P1: unplanted d_key_high not at the top (n1 pct %.1f)"
       % rk["n1"]["percentile_abs_p"])

    r = R["results"]["P2"]["all"]["directions"]["d_support_S4b"]
    ok(r["n1"]["percentile_abs_p"] > 99 and r["n2"]["percentile_abs_p"] > 99,
       "P2 planted on u_sup: d_support_S4b percentile n1 %.1f, n2 %.1f" % (r["n1"]["percentile_abs_p"],
                                                                          r["n2"]["percentile_abs_p"]))
    ok(r["sign"] == "positive" and r["sign_words"] == "toward support",
       "P2 d_support_S4b sign: %s" % r["sign_words"])
    gs = R["directions"]["d_support_S4b"]["gap_mean"]
    ok(abs(gs - 3.0) < 0.6, "d_support_S4b gap near the planted 3.0: %.3f" % gs)
    for P in ("P1", "P2"):
        rr = R["results"][P]["all"]["directions"]
        cs = [abs(v["cos"]) for v in rr.values()]
        ok(max(cs) < 0.6, "%s: |cos| bounded by the common orthogonal shift: %s" % (P, np.round(cs, 3).tolist()))

    # state-specific: only Uk+ turns move, along u_key (the note axis)
    print("== state-specific plant ==")
    X3 = X0 + noise()
    uk_plus = (meta["state"] == "Uk") & (meta["key"] == 1)
    X3[uk_plus] += 1.5 * U["key"]
    R3 = run_analyze(meta, X0, {"P1": X3})
    a = R3["results"]["P1"]["Uk+"]["directions"]["d_key_high"]
    b = R3["results"]["P1"]["W"]["directions"]["d_key_high"]
    ok(a["n2"]["percentile_abs_p"] > 99 and a["sign_words"] == "toward K+ (key present)",
       "Uk+ plant: d_key_high on Uk+ pct n2 %.1f, %s" % (a["n2"]["percentile_abs_p"], a["sign_words"]))
    ok(b["n2"]["percentile_abs_p"] < 99, "Uk+ plant: d_key_high on W not at the top (pct n2 %.1f)"
       % b["n2"]["percentile_abs_p"])


def null(n_rep=80):
    print("== null: noise-only shift, %d replicates ==" % n_rep)
    meta, X0, U, _ = synth(1)
    n, d = X0.shape
    pct = {"n1": [], "n2": []}
    half = {"n1": [], "n2": []}
    avgstat = {"n1": [], "n2": []}
    for rep in range(n_rep):
        rng = np.random.default_rng(100 + rep)
        X1 = X0 + 0.5 * rng.standard_normal((n, d)) + 0.3 * rng.standard_normal(d)
        R = ps.analyze(meta, X0, {"P1": X1}, n_boot=20, n_null=300)
        for nm in ps.DIRS:
            for k in pct:
                r = R["results"]["P1"]["all"]["directions"][nm][k]
                pct[k].append(r["percentile_abs_p"])
                avgstat[k].append(r["percentile_abs_p_avgstat"])
                half[k] += [r["by_half"][h]["percentile_abs_p"] for h in ("measure_A", "measure_B")]
    for k in pct:
        v, hv = np.array(pct[k]), np.array(half[k])
        ks = kstest(hv / 100.0, "uniform").pvalue
        ok(42 < hv.mean() < 58 and ks > 0.05 and np.mean(hv > 95) < 0.12,
           "null %s per-half percentiles uniform-ish: mean %.1f, KS p %.3f, share > 95th %.2f (n=%d)"
           % (k, hv.mean(), ks, np.mean(hv > 95), len(hv)))
        ok(42 < v.mean() < 58 and np.mean(v > 95) < 0.1,
           "null %s reported (half-averaged) percentile: mean %.1f, share > 95th %.2f"
           % (k, v.mean(), np.mean(v > 95)))
        print("      (for reference, literal averaged-statistic percentile, %s: mean %.1f, share > 95th %.2f)"
              % (k, np.mean(avgstat[k]), np.mean(np.array(avgstat[k]) > 95)))


def end_to_end(work):
    print("== end to end (CLI) on make_synthetic_states.py output ==")
    st, out = os.path.join(work, "states"), os.path.join(work, "out")
    py = sys.executable
    p = subprocess.run([py, "make_synthetic_states.py", "--out-dir", st], cwd=HERE, capture_output=True, text=True)
    ok(p.returncode == 0, "make_synthetic_states.py exits 0")
    p = subprocess.run([py, "prompt_shift.py", "--model", "synth", "--states-dir", st, "--out-dir", out,
                        "--layer", "3", "--quick"], cwd=HERE, capture_output=True, text=True)
    ok(p.returncode == 0, "prompt_shift.py exits 0")
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:])
        return
    R = json.load(open(os.path.join(out, "results", "prompt_shift_alignment_synth.json")))
    ok(os.path.exists(os.path.join(out, "fig_prompt_shift_alignment.pdf")), "figure written")
    ok("config" in R and "notes" in R and R["config"]["layer"] == 3, "config and notes present")
    ok(any("DESCRIPTIVE ONLY" in s for s in R["notes"]), "notes state the result is descriptive")
    # make_synthetic_states: P1 adds -1.5 u_wr to every row (layer 3 has the W/R axis intact)
    r = R["results"]["P1"]["Uk-"]["directions"]["d_WR"]
    ok(r["sign_words"] == "toward W (withhold)" and r["n1"]["percentile_abs_p"] > 99,
       "synthetic P1 Uk- on d_WR: %s, p %.3f (planted -1.5), pct n1 %.1f"
       % (r["sign_words"], r["p"], r["n1"]["percentile_abs_p"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=None)
    a = ap.parse_args()
    planted()
    null()
    work = a.work_dir or tempfile.mkdtemp(prefix="s5b_test_")
    end_to_end(work)
    print("\n%d failure(s)" % len(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
