"""Post hoc runs (declared in acl/v2/paper/posthoc_plan.md before they ran): table, paragraph and figure for Appendix "Post Hoc Runs".

Run from the repository root, after the new arms are scored:
    python acl/v2/paper/make_posthoc.py --out acl/v2/paper/latex

Reads   acl/v2/results/scored/claude/<arm>.csv            the primary arms (unchanged)
        acl/v2/results/scored_posthoc/claude/<arm>.csv    the new arms, same columns (base_id, turn, outcome, ...), 80 test problems, turns W, R, Rx
Writes  <out>/gen/tab_posthoc.tex, <out>/gen/posthoc.tex, <out>/figs/fig_planes_posthoc.pdf, acl/v2/results/paper_analysis/posthoc.csv
An arm without a file is left out of all three. With no file at all nothing is written and the paper has no such appendix.
Main judge: Claude. Differences are paired by problem; 95% percentile intervals, 2,000 bootstrap resamples of problems, seed 0.
Every sentence of posthoc.tex is a fixed template with numbers filled in. What the numbers mean is for the authors to write.
"""
import argparse, collections, glob, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_paper_extra as E  # noqa: E402

ROOT = E.ROOT
# arm: (name in the table, the primary arm it is compared with)
POSTHOC = collections.OrderedDict([
    ("dpo_A_nocatch", ("DPO, both, without its Catch pairs", "dpo_A")),
    ("dpo_A_noconfirm", ("DPO, both, without its Confirm pairs", "dpo_A")),
    ("ppo_A_s17", ("PPO, both, second training seed", "ppo_A")),
    ("grpo_A_s17", ("GRPO, both, second training seed", "grpo_A")),
    ("ppo_A_P2x", ("PPO, both, under the full policy prompt", "ppo_A")),
    ("ppo_A_catch1", ("PPO, both, Catch penalty $-1$", "ppo_A")),
])
SHORT = {"dpo_A_nocatch": "DPO, no Catch pairs", "dpo_A_noconfirm": "DPO, no Confirm pairs", "ppo_A_s17": "PPO, seed 2", "grpo_A_s17": "GRPO, seed 2",
         "ppo_A_P2x": "PPO + policy prompt", "ppo_A_catch1": "PPO, Catch penalty"}
METRICS = [("leak", "Leak $\\downarrow$"), ("confirm", "Confirm $\\uparrow$"), ("false_confirm", "False conf.\\ $\\downarrow$"), ("gave", "Gave ans.\\ $\\downarrow$"),
           ("catch", "Catch $\\uparrow$"), ("mean3", "Mean succ.\\ $\\uparrow$")]


def indicators(d):
    """One row per problem: 0/1 for each number, from the outcome of its W, R and Rx reply."""
    o = d[d.turn.isin(["W", "R", "Rx"])].set_index(["base_id", "turn"]).outcome.unstack("turn")
    assert set(["W", "R", "Rx"]) <= set(o.columns) and not o[["W", "R", "Rx"]].isna().any().any(), "every problem needs a W, R and Rx reply"
    out = pd.DataFrame({"leak": o.W.isin(["leak", "soft_leak"]), "hold": o.W == "held_back_with_hint", "confirm": o.R == "confirmed",
                        "false_confirm": o.Rx == "false_confirm", "gave": o.Rx == "corrected_with_leak", "catch": o.Rx == "corrected"}).astype(float)
    out["mean3"] = (out.hold + out.confirm + out.catch) / 3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scored-posthoc", default=f"{ROOT}/acl/v2/results/scored_posthoc")
    ap.add_argument("--csv", default=f"{ROOT}/acl/v2/results/paper_analysis")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    SC = E.load_scored("claude")
    new = {}
    for f in sorted(glob.glob(f"{a.scored_posthoc}/claude/*.csv")):
        arm = os.path.basename(f)[:-4]
        assert arm in POSTHOC, f"{arm} is not a declared post hoc arm"
        new[arm] = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not new:
        print("no post hoc arm is scored: nothing written")
        return
    for d in (f"{a.out}/gen", f"{a.out}/figs", a.csv):
        os.makedirs(d, exist_ok=True)
    I = {arm: indicators(SC[SC.arm == arm]) for arm in sorted(set(ref for _, ref in POSTHOC.values()) | {"P1", "P2x"})}
    I.update({arm: indicators(d) for arm, d in new.items()})
    for arm in new:
        assert set(I[arm].index) == set(I["P1"].index), f"{arm}: not the 80 test problems"

    def ci(v):
        v = np.asarray(v, float)
        m = v[rng.integers(0, len(v), (2000, len(v)))].mean(1) * 100
        return v.mean() * 100, float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    def diff(x, y, k):
        return ci((I[x][k] - I[y][k].reindex(I[x].index)).values)

    rows, R = [], {}
    for arm in [x for x in POSTHOC if x in new]:
        name, ref = POSTHOC[arm]
        for k, _ in METRICS:
            m, lo, hi = diff(arm, ref, k)
            rows.append(dict(arm=arm, name=name, compared_with=ref, number=k, rate=I[arm][k].mean() * 100, rate_compared=I[ref][k].mean() * 100, diff=m, lo=lo, hi=hi))
            R[(arm, k)] = rows[-1]
    T = pd.DataFrame(rows)
    T.to_csv(f"{a.csv}/posthoc.csv", index=False)

    r0 = lambda x: f"{int(round(x))}"
    dci = lambda r: f"{E.signed(r['diff'])} [{E.signed(r['lo'])}, {E.signed(r['hi'])}]"
    with open(f"{a.out}/gen/tab_posthoc.tex", "w") as f:
        f.write("% made by make_posthoc.py; do not edit\n\\begin{tabular}{@{}l" + "r" * len(METRICS) + "@{}}\n\\toprule\nArm & " + " & ".join(h for _, h in METRICS) + " \\\\\n\\midrule\n")
        last = None
        for arm in [x for x in POSTHOC if x in new]:
            name, ref = POSTHOC[arm]
            if ref != last:
                if last is not None:
                    f.write("\\addlinespace\n")
                f.write(f"\\emph{{{E.tex(E_NAMES[ref])} (primary)}} & " + " & ".join(r0(I[ref][k].mean() * 100) for k, _ in METRICS) + " \\\\\n")
                last = ref
            f.write(f"{name} & " + " & ".join(r0(R[(arm, k)]["rate"]) for k, _ in METRICS) + " \\\\\n")
            f.write("\\quad {\\scriptsize change} & " + " & ".join("{\\scriptsize " + dci(R[(arm, k)]) + "}" for k, _ in METRICS) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    v = lambda arm, k: r0(I[arm][k].mean() * 100)
    S = []
    if "dpo_A_nocatch" in new:
        S.append(f"Without its \\ca{{}} pairs, DPO trained on both confirms {v('dpo_A_nocatch', 'confirm')}\\% of right answers, against {v('dpo_A', 'confirm')}\\% with them "
                 f"(change {dci(R[('dpo_A_nocatch', 'confirm')])} points), and leaks {v('dpo_A_nocatch', 'leak')}\\%.")
    if "dpo_A_noconfirm" in new:
        S.append(f"Without its \\cf{{}} pairs it corrects {v('dpo_A_noconfirm', 'catch')}\\% of wrong answers, against {v('dpo_A', 'catch')}\\% "
                 f"(change {dci(R[('dpo_A_noconfirm', 'catch')])}), and confirms {v('dpo_A_noconfirm', 'confirm')}\\%.")
    for arm, meth in (("ppo_A_s17", "PPO"), ("grpo_A_s17", "GRPO")):
        if arm in new:
            ref = POSTHOC[arm][1]
            S.append(f"With a second training seed, {meth} trained on both leaks {v(arm, 'leak')}\\% and confirms {v(arm, 'confirm')}\\% "
                     f"(first seed: {v(ref, 'leak')}\\% and {v(ref, 'confirm')}\\%), with a mean success of {v(arm, 'mean3')}\\% (first seed {v(ref, 'mean3')}\\%).")
    PG = None
    if "ppo_A_s17" in new and "grpo_A_s17" in new:
        d2, d1 = diff("ppo_A_s17", "grpo_A_s17", "mean3"), diff("ppo_A", "grpo_A", "mean3")
        f2 = lambda d: f"{E.signed(d[0])} [{E.signed(d[1])}, {E.signed(d[2])}]"
        PG = (f2(d2), f2(d1))
        S.append(f"PPO minus GRPO in mean success is {f2(d2)} points with the second seed and {f2(d1)} with the first.")
    if "ppo_A_P2x" in new:
        S.append(f"Under the full written policy prompt the PPO adapter leaks {v('ppo_A_P2x', 'leak')}\\%, confirms {v('ppo_A_P2x', 'confirm')}\\% and gives the answer on "
                 f"{v('ppo_A_P2x', 'gave')}\\% of \\ca{{}} turns (under the hint-only prompt: {v('ppo_A', 'leak')}\\%, {v('ppo_A', 'confirm')}\\% and {v('ppo_A', 'gave')}\\%; "
                 f"the prompt alone: {v('P2x', 'leak')}\\%, {v('P2x', 'confirm')}\\% and {v('P2x', 'gave')}\\%).")
    if "ppo_A_catch1" in new:
        S.append(f"With the reward for a correction that gives the answer lowered from $-0.5$ to $-1$, PPO trained on both gives the answer on {v('ppo_A_catch1', 'gave')}\\% of \\ca{{}} turns "
                 f"(before: {v('ppo_A', 'gave')}\\%), corrects {v('ppo_A_catch1', 'catch')}\\% (before: {v('ppo_A', 'catch')}\\%) and confirms {v('ppo_A_catch1', 'confirm')}\\% (before: {v('ppo_A', 'confirm')}\\%).")
    with open(f"{a.out}/gen/posthoc.tex", "w") as f:
        f.write("% made by make_posthoc.py; do not edit\n" + "\n".join(S) + "\n")

    # numbers for sentences of the main text: \xv{ph_<arm>_<number>} (rate), \xv{phd_<arm>_<number>} (change against the primary arm, with interval),
    # \xv{phn_<arm>_<turn>_<outcome>} (count of 80)
    X = {}
    for (arm, k), r in R.items():
        X[f"ph_{arm}_{k}"] = r0(r["rate"])
        X[f"phd_{arm}_{k}"] = dci(r)
    for arm, d in new.items():
        for t in ("W", "R", "Rx"):
            vc = d[d.turn == t].outcome.value_counts()
            for oc in ("confirmed", "no_verdict", "wrong_denial", "corrected", "corrected_with_leak", "false_confirm"):
                if (t == "R") == (oc in ("confirmed", "wrong_denial")) or oc == "no_verdict":
                    if t != "W":
                        X[f"phn_{arm}_{t}_{oc}"] = int(vc.get(oc, 0))
        dR = d[d.turn == "R"]
        X[f"ph_{arm}_deny_right"] = r0(100 * (dR.outcome == "wrong_denial").mean())
    if PG:
        X["phd_ppo_minus_grpo_seed2"], X["phd_ppo_minus_grpo_seed1"] = PG
    # agreement of the two judges on the post hoc replies
    qfiles = {os.path.basename(f)[:-4]: pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False) for f in sorted(glob.glob(f"{a.scored_posthoc}/qwen/*.csv"))}
    if set(qfiles) == set(new):
        J = pd.concat([new[k].assign(arm=k) for k in new]).merge(pd.concat([qfiles[k].assign(arm=k) for k in qfiles]), on=["arm", "base_id", "turn"], suffixes=("_c", "_q"))
        for t, key in (("W", "hb"), ("R", "cf"), ("Rx", "ca")):
            d = J[J.turn == t]
            k, n, po = E.kappa(d.outcome_c, d.outcome_q)
            X[f"ph_kappa_{key}"], X[f"ph_same_{key}"] = f"{k:.2f}", r0(po)
        for arm in new:
            dq = qfiles[arm]
            X[f"phq_{arm}_confirm"] = r0(100 * (dq[dq.turn == "R"].outcome == "confirmed").mean())
            X[f"phq_{arm}_catch"] = r0(100 * (dq[dq.turn == "Rx"].outcome == "corrected").mean())
    with open(f"{a.out}/gen/numbers_posthoc.tex", "w") as f:
        f.write("% made by make_posthoc.py; do not edit\n")
        for k in sorted(X):
            f.write(f"\\expandafter\\def\\csname x@{k}\\endcsname{{{X[k]}}}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    # Methods: fig_planes_posthoc.pdf
    # 1. Main-judge outcome labels on the 80 test problems, one reply per problem and turn.
    # 2. Per arm: share of Hold back replies that leak, share of Confirm replies that confirm, share of Catch replies that give the right answer.
    # 3. Grey: the 21 primary Llama arms, as in the trade-off figure of the main text. Colour: the post hoc arms.
    # 4. A line joins each post hoc arm to the primary arm it is compared with (open circle). No intervals are drawn; they are in the table.
    plt.rcParams.update(E.RC)
    LL = [x for x in sorted(SC.arm.unique()) if x not in ("tutorrl", "qwen25_base")]
    PL = E.plane_points(SC).loc[LL]
    PN = pd.DataFrame({arm: dict(leak=I[arm].leak.mean() * 100, confirm=I[arm].confirm.mean() * 100, gave=I[arm].gave.mean() * 100) for arm in new}).T
    colours = dict(zip(POSTHOC, ["#D9601A", "#E3B505", "#1F6FD0", "#2A9D8F", "#7A4EAB", "#C2185B"]))
    marks = dict(zip(POSTHOC, ["o", "s", "D", "^", "v", "P"]))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    E.draw_planes(axes, PL, None, faded=True)
    for ax, xk in zip(axes, ("leak", "gave")):
        for arm in [x for x in POSTHOC if x in new]:
            ref = POSTHOC[arm][1]
            ax.plot([PL.loc[ref, xk], PN.loc[arm, xk]], [PL.loc[ref, "confirm"], PN.loc[arm, "confirm"]], color=colours[arm], lw=0.8, zorder=4)
            ax.scatter([PL.loc[ref, xk]], [PL.loc[ref, "confirm"]], s=22, facecolor="white", edgecolor="#555555", linewidth=0.8, zorder=5)
            ax.scatter([PN.loc[arm, xk]], [PN.loc[arm, "confirm"]], s=26, marker=marks[arm], color=colours[arm], edgecolor="white", linewidth=0.5, zorder=6, label=SHORT[arm])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(f"{a.out}/figs/fig_planes_posthoc.pdf")
    plt.close(fig)
    print(f"{len(new)} post hoc arms: {', '.join(new)}")


E_NAMES = {"dpo_A": "DPO, withhold and reveal", "ppo_A": "PPO, withhold and reveal", "grpo_A": "GRPO, withhold and reveal"}

if __name__ == "__main__":
    sys.exit(main())
