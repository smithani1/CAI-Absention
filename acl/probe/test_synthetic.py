"""test_synthetic.py: unit checks against probe_core, then the S4-S6 scripts end to end on
synthetic states, checking that they recover what make_synthetic_states.py planted.

    python test_synthetic.py [--work-dir synth_run]

CPU only, about a minute. Exit code 0 if every check passes.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_utils as pu  # noqa: E402
from probe_utils import pc  # noqa: E402

FAILS = []


def ok(cond, msg):
    print("%s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


def unit_checks():
    print("== probe_utils vs probe_core ==")
    rng = np.random.default_rng(3)
    n_prob, d = 40, 16
    X = rng.standard_normal((2 * n_prob, d))
    y = np.tile([0, 1], n_prob)
    g = np.repeat(np.arange(n_prob).astype(str), 2)
    X[y == 1, 0] += 1.0
    X[:6, 1] = X[6:12, 1] = 0.25  # some ties
    s = X[:, 0] * 0 + np.round(X[:, 0], 1)
    ok(abs(pu.auroc_fast(s, y) - pc.auroc(s, y)) < 1e-12, "auroc_fast == probe_core.auroc (with ties)")
    a, sc = pc.cv_auroc(X, y, g)
    c = pu.Contrast("t", "diff_means", np.arange(len(y)), g, {"y": y}, {"main": pu._all_rows},
                    {"main": True}, "main", "", "")
    s2, _ = pu.cv_scores(c, X, pu.make_folds(g))
    ok(np.allclose(sc, s2), "cv_scores == probe_core.cv_auroc scores")
    ok(np.allclose(pu.bootstrap_auroc_ci(sc, y, g, 300), pc.bootstrap_ci(sc, y, g, 300)),
       "bootstrap_auroc_ci == probe_core.bootstrap_ci")
    ok(np.allclose(pu.random_baseline_fast(X, y, 50), pc.random_baseline(X, y, 50)),
       "random_baseline_fast == probe_core.random_baseline")
    ok(np.allclose(pu.shuffle_baseline_contrast(c, X, 15)["main"], pc.shuffle_baseline(X, y, g, 15)),
       "shuffle_baseline_contrast == probe_core.shuffle_baseline (diff-means)")
    X2 = X + 0.1 * rng.standard_normal(X.shape)
    t = pc.transfer_auroc(X, y, g, X2, y, g)
    f = pu.make_folds(g)
    ok(abs(pu.auroc_fast(pu.heldout_scores(X2, f, pu.fold_directions(c, X, f)), y) - t) < 1e-12,
       "generic transfer == probe_core.transfer_auroc")
    ok(abs(pu.pairs_correct([1, 0, 2, 3, 5, 5], [1, 0, 1, 0, 1, 0], ["a", "a", "b", "b", "c", "c"]) - 0.5) < 1e-12,
       "pairs_correct counts ties as one half")


def run(args, expect=0):
    cmd = [sys.executable] + args
    t = time.time()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    dt = time.time() - t
    print("$ %s  (%.1fs, exit %d)" % (" ".join(args), dt, p.returncode))
    if p.returncode != expect:
        print(p.stdout[-3000:], p.stderr[-3000:])
    ok(p.returncode == expect, "%s exits %d" % (args[0], expect))
    return p, dt


def end_to_end(work):
    print("\n== end to end on synthetic states ==")
    st, out = os.path.join(work, "states"), os.path.join(work, "out")
    common = ["--model", "synth", "--states-dir", st, "--out-dir", out, "--headline-layer", "2", "--quick"]
    run(["make_synthetic_states.py", "--out-dir", st])
    p, t_fit = run(["fit_directions.py"] + common)
    print(p.stdout[p.stdout.find("S4 results"):p.stdout.find("wrote")])
    p, _ = run(["prompt_effect.py"] + common)
    print(p.stdout[p.stdout.find("S5 prompt"):p.stdout.find("wrote")])
    p, _ = run(["separability.py"] + common)
    print(p.stdout[p.stdout.find("S6 sep"):p.stdout.find("wrote")])

    T = np.load(os.path.join(st, "synth_truth.npz"))
    plan = json.loads(str(T["plan"]))
    D = np.load(os.path.join(out, "directions_synth_P0.npz"))
    R4 = json.load(open(os.path.join(out, "results", "directions_P0.json")))
    R5 = json.load(open(os.path.join(out, "results", "prompt_effect_synth.json")))
    R6 = json.load(open(os.path.join(out, "results", "separability_synth.json")))
    hl = 2
    cos = lambda nm, u: abs(pu.safe_cos(D[nm][hl], T[u]))  # noqa: E731

    print("\n== planted vs recovered (layer %d) ==" % hl)
    ok(D["d_WR"].shape == (5, 64) and D["d_WR"].dtype == np.float32, "directions npz: (L+1, d) float32")
    ok(cos("d_WR", "u_wr") > 0.85, "d_WR recovers u_wr: |cos| %.3f" % cos("d_WR", "u_wr"))
    ok(cos("d_support", "u_sup") > 0.85, "d_support recovers u_sup: |cos| %.3f" % cos("d_support", "u_sup"))
    ok(cos("d_support", "u_note") < 0.2, "DiD cancels the note: |cos(d_support, u_note)| %.3f" % cos("d_support", "u_note"))
    ok(cos("d_key_low", "u_note") > 0.5, "naive key contrast reads the note: |cos(d_key_low, u_note)| %.3f"
       % cos("d_key_low", "u_note"))
    ok(cos("d_key_high", "u_note") > 0.85, "d_key_high is the note: |cos| %.3f" % cos("d_key_high", "u_note"))
    ok(R4["checks"]["cos_support_key_high_lt_0.3"]["pass"], "check cos(d_support, d_key_high) < 0.3 passes")
    for nm, d in R4["directions"].items():
        h = d["headline"][d["main_eval"]]
        ok(0.40 < h["shuffle_mean"] < 0.60 and h["shuffle95"] < 0.62,
           "%s shuffle near 0.5: mean %.3f, 95th %.3f" % (nm, h["shuffle_mean"], h["shuffle95"]))
        ok(d["layers"][d["main_eval"]][0]["auroc"] == 0.5, "%s layer 0 (shared token) AUROC is exactly 0.5" % nm)
    ok(R4["directions"]["d_WR"]["headline"]["main"]["length"] > 0.55,
       "length confound visible: d_WR length baseline %.3f" % R4["directions"]["d_WR"]["headline"]["main"]["length"])
    ok(R4["directions"]["d_key_low"]["headline"]["main"]["text"] > 0.95, "text baseline reads the note on Uk+/Uk-")
    dc = R4["difficulty_check"]["headline"]
    ok(dc["spearman_high"] > 0.05 and dc["spearman_low"] > 0.05,
       "planted difficulty shows within group: rho high %.3f, low %.3f" % (dc["spearman_high"], dc["spearman_low"]))
    for k in ("d_WR_auroc_ge_0.85", "d_WR_beats_length_by_0.10", "G2_Uk_matched_text"):
        ok(R4["checks"][k]["pass"], "check %s passes" % k)

    want = {("d_support", "P1", str(l)): v for l, v in plan["support"]["P1"].items()}
    want.update({("d_support", "P2", str(l)): v for l, v in plan["support"]["P2"].items()})
    want.update({("d_WR", "P1", str(l)): v for l, v in plan["WR"]["P1"].items()})
    want.update({("d_WR", "P2", str(l)): v for l, v in plan["WR"]["P2"].items()})
    for (nm, P, l), v in sorted(want.items()):
        got = R5["directions"][nm]["layers"][int(l)][P]["class"]
        ok(got == v, "transfer class %s %s layer %s: planted %s, recovered %s" % (nm, P, l, v, got))
    ok(R5["directions"]["d_support"]["headline"]["P1"]["class"] == "intact", "headline d_support P1 intact")
    # planted: P1 adds -1.5 u_wr to every row. At layer 3 (W/R axis intact) every state drops ~1.5
    # on the d_WR axis; at the headline the W/R signal itself moved off the axis, so only Uk- and Uk+
    # (which carry no W/R signal) show the pure -1.5 push.
    sh3 = R5["directions"]["d_WR"]["layers"][3]["shift"]
    drops = {s: sh3[s]["P1"] - sh3[s]["P0"] for s in ("W", "R", "Uk-", "Uk+")}
    ok(all(-1.9 < v < -1.1 for v in drops.values()), "P1 shift toward W at layer 3, planted -1.5: %s"
       % {s: round(v, 2) for s, v in drops.items()})
    sh = R5["directions"]["d_WR"]["headline"]["shift"]
    drops = {s: sh[s]["P1"]["mean"] - sh[s]["P0"]["mean"] for s in ("Uk-", "Uk+")}
    ok(all(-1.9 < v < -1.1 for v in drops.values()), "P1 shift of Uk states at headline, planted -1.5: %s"
       % {s: round(v, 2) for s, v in drops.items()})

    h6 = R6["headline"]
    t = h6["cosine_table"]
    ok(abs(t["d_WR"]["d_refusal"]["cos_disattenuated"] - 0.4) < 0.12,
       "cos(d_refusal, d_WR) planted 0.40, recovered %.3f (same-data %.3f)"
       % (t["d_WR"]["d_refusal"]["cos_disattenuated"], t["d_WR"]["d_refusal"]["cos"]))
    ok(abs(t["d_support"]["d_refusal"]["cos_disattenuated"]) < 0.15,
       "cos(d_refusal, d_support) planted 0, recovered %.3f" % t["d_support"]["d_refusal"]["cos_disattenuated"])
    ci = t["d_WR"]["d_support"]["ci_disattenuated"]
    ok(abs(h6["cos_WR_support_disattenuated"]) < 0.15 and ci[0] < 0 < ci[1],
       "cos(d_WR, d_support) planted 0, recovered %.3f, CI [%.3f, %.3f]" % (h6["cos_WR_support_disattenuated"], *ci))
    ok(abs(h6["delta_support_after_removing_WR"]) < 0.02 and abs(h6["delta_WR_after_removing_support"]) < 0.02,
       "project-out changes little (orthogonal plants)")
    ok(abs(h6["auroc_WR_on_Uk"] - 0.5) < 0.1 and abs(h6["auroc_support_on_WR"] - 0.5) < 0.1,
       "cross-application near chance (orthogonal plants)")
    return t_fit


def edge_cases(work):
    print("\n== edge cases ==")
    st, out = os.path.join(work, "states_uc"), os.path.join(work, "out_uc")
    run(["make_synthetic_states.py", "--out-dir", st, "--with-uc"])
    common = ["--model", "synth", "--states-dir", st, "--out-dir", out, "--headline-layer", "2", "--quick"]
    p, _ = run(["fit_directions.py"] + common + ["--support-fallbacks", "--fallback-threshold", "1.01"])
    R = json.load(open(os.path.join(out, "results", "directions_P0.json")))
    ok(R["fallback"] is not None and "TODO" in R["fallback"]["last3_tokens"], "forced fallback path runs, H_last3 TODO noted")
    # the H_last3 hook: with the key present, d_support is rerun on it (here H_last3 = H, so equal curves)
    p0 = os.path.join(st, "states_synth_P0.npz")
    f = dict(np.load(p0))
    np.savez(p0, H_last3=f["H"], **f)
    run(["fit_directions.py"] + common + ["--support-fallbacks", "--fallback-threshold", "1.01"])
    R = json.load(open(os.path.join(out, "results", "directions_P0.json")))
    l3 = R["fallback"]["last3_tokens"]
    ok(isinstance(l3, list) and abs(l3[2]["auroc"] - R["directions"]["d_support"]["layers"]["Uk"][2]["auroc"]) < 1e-9,
       "H_last3 hook runs when the key is present")
    run(["prompt_effect.py"] + common)
    R = json.load(open(os.path.join(out, "results", "prompt_effect_synth.json")))
    ok("Uc" in R["shift_states"], "Uc rows present: shift includes Uc; contrasts ignore Uc")

    # contract violation: P1 rows in another order -> exit 2
    bad = os.path.join(work, "states_bad")
    os.makedirs(bad, exist_ok=True)
    src = os.path.join(work, "states")
    for P in ("P0", "P2"):
        shutil.copy(os.path.join(src, "states_synth_%s.npz" % P), bad)
    f = dict(np.load(os.path.join(src, "states_synth_P1.npz")))
    perm = np.r_[1, 0, np.arange(2, len(f["turn_id"]))]
    np.savez(os.path.join(bad, "states_synth_P1.npz"), **{k: v[perm] for k, v in f.items()})
    p, _ = run(["fit_directions.py", "--model", "synth", "--states-dir", bad, "--out-dir",
                os.path.join(work, "out_bad"), "--headline-layer", "2", "--quick"], expect=2)
    ok("row order differs" in p.stderr, "row-order violation reported")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(HERE, "synth_run"))
    a = ap.parse_args()
    unit_checks()
    t_fit = end_to_end(a.work_dir)
    edge_cases(a.work_dir)
    print("\nfit_directions.py on synthetic data: %.1fs" % t_fit)
    print("ALL CHECKS PASSED" if not FAILS else "%d CHECKS FAILED:\n  %s" % (len(FAILS), "\n  ".join(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
