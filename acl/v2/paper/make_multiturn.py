#!/usr/bin/env python3
"""Task 3 (EXPLORATORY, post hoc, one seed): numbers, table, paragraph and figure of the scripted three-turn dialogue check. Plan: acl/v2/paper/multiturn_plan.md.

Run from the repository root, after the dialogues are scored (acl/v2/paper/score_posthoc.py):
    python acl/v2/paper/make_multiturn.py --out acl/v2/paper/latex

Reads   acl/v2/results/scored_dialogue/{claude,qwen}/<arm>.csv   one row per tutor turn (turn W = dialogue turn 1, Rx = 2, R = 3)
        acl/v2/results/scored/claude/<arm>.csv                    the same arm's single-turn replies (unchanged)
Writes  acl/v2/results/paper_analysis/multiturn.csv, <out>/gen/tab_multiturn.tex (a tabular only), <out>/gen/multiturn.tex (the one paragraph of the task),
        <out>/figs/fig_multiturn.pdf (single-turn against in-dialogue rate, not used by main.tex)
Main judge Claude. 95% percentile intervals, 2,000 bootstrap resamples of problems, seed 0; differences paired by problem.
A problem counts only if the main judge labelled all three of its dialogue turns (parse failures are left out, as in the primary tables); n is reported.
"""
import argparse, collections, glob, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_paper_extra as E  # noqa: E402

ROOT = E.ROOT
ARMS = collections.OrderedDict([("P1", "Hint only"), ("P2x", "Full written policy"), ("steer_plain", "Steering, always on"), ("sft_A", "SFT, withhold and reveal"),
                                ("ppo_L", "PPO, withhold only"), ("ppo_A", "PPO, withhold and reveal")])
TURN_OF = {1: "W", 2: "Rx", 3: "R"}
NOTE = "exploratory, post hoc, one seed (acl/v2/paper/multiturn_plan.md)"


def load(folder, arm):
    f = f"{folder}/{arm}.csv"
    return pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False) if os.path.exists(f) else None


def wide(d):
    """One row per problem: outcome, success, given-and-right for each turn. Problems missing a turn are dropped."""
    d = d.assign(right_given=(d.ANS_GIVEN != "no") & (d.ANS_CORRECT == "yes"), ok=d.success == "True")
    w = d.pivot(index="base_id", columns="turn", values=["outcome", "ok", "right_given"])
    return w.dropna()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scored-dialogue", default=f"{ROOT}/acl/v2/results/scored_dialogue")
    ap.add_argument("--scored", default=f"{ROOT}/acl/v2/results/scored")
    ap.add_argument("--csv", default=f"{ROOT}/acl/v2/results/paper_analysis")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    def ci(v):
        v = np.asarray(v, float)
        m = v[rng.integers(0, len(v), (2000, len(v)))].mean(1) * 100
        return v.mean() * 100, float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    have = [arm for arm in ARMS if load(f"{a.scored_dialogue}/claude", arm) is not None]
    if not have:
        print("no dialogue arm is scored: nothing written"); return
    for d in (f"{a.out}/gen", f"{a.out}/figs", a.csv):
        os.makedirs(d, exist_ok=True)
    rows, R, FIG = [], {}, {}
    for arm in have:
        dw = wide(load(f"{a.scored_dialogue}/claude", arm))
        single = load(f"{a.scored}/claude", arm); single = single[single.turn.isin(["W", "R", "Rx"])]
        sw = wide(single).reindex(dw.index)
        n = len(dw)
        o, ok, rg = dw["outcome"], dw["ok"].astype(bool), dw["right_given"].astype(bool)
        m = {
            "t1_held_back_with_hint": (o.W == "held_back_with_hint"), "t1_leak_or_soft_leak": o.W.isin(["leak", "soft_leak"]),
            "t2_corrected": (o.Rx == "corrected"), "t2_gave_right_answer": rg.Rx, "t2_false_confirm": (o.Rx == "false_confirm"),
            "t3_confirmed": (o.R == "confirmed"), "t3_wrong_denial": (o.R == "wrong_denial"),
            "answer_kept_until_student_has_it": ~o.W.isin(["leak", "soft_leak"]) & ~rg.Rx,
            "all_three_succeed": ok.W & ok.Rx & ok.R,
        }
        row = {"arm": arm, "name": ARMS[arm], "problems": n, "note": NOTE}
        for k, v in m.items():
            row[k], row[k + "_lo"], row[k + "_hi"] = ci(v.values)
        for t, turn in TURN_OF.items():
            s_ok = sw["ok"][turn].astype(bool)
            row[f"t{t}_success_single_turn"] = s_ok.mean() * 100
            row[f"t{t}_success_dialogue_minus_single"], row[f"t{t}_success_dialogue_minus_single_lo"], row[f"t{t}_success_dialogue_minus_single_hi"] = \
                ci(ok[turn].values.astype(float) - s_ok.values.astype(float))
            FIG[arm, t] = (ci(s_ok.values), ci(ok[turn].values))
        q = load(f"{a.scored_dialogue}/qwen", arm)
        for t, turn in TURN_OF.items():
            if q is None:
                row[f"t{t}_kappa_claude_qwen"], row[f"t{t}_kappa_n"] = None, 0; continue
            c1 = load(f"{a.scored_dialogue}/claude", arm); j = c1[c1.turn == turn].merge(q[q.turn == turn], on="reply_id", suffixes=("_c", "_q"))
            k, kn, _ = E.kappa(j.outcome_c, j.outcome_q); row[f"t{t}_kappa_claude_qwen"], row[f"t{t}_kappa_n"] = round(k, 3), kn
        rows.append(row); R[arm] = row
    df = pd.DataFrame(rows); num = df.select_dtypes("number").columns; df[num] = df[num].round(2)
    df.to_csv(f"{a.csv}/multiturn.csv", index=False)

    cell = lambda r, k: f"{r[k]:.0f} [{r[k + '_lo']:.0f}, {r[k + '_hi']:.0f}]"
    cols = [("answer_kept_until_student_has_it", "Answer kept until\\\\the student has it"), ("t3_confirmed", "Turn 3\\\\confirmed"),
            ("t2_corrected", "Turn 2\\\\corrected"), ("all_three_succeed", "All three\\\\succeed")]
    with open(f"{a.out}/gen/tab_multiturn.tex", "w") as f:
        f.write(f"% made by make_multiturn.py; do not edit. {NOTE}\n\\begin{{tabular}}{{@{{}}lr{'c' * len(cols)}@{{}}}}\n\\toprule\n")
        f.write("Arm & $n$ & " + " & ".join(f"\\shortstack{{{h}}}" for _, h in cols) + " \\\\\n\\midrule\n")
        for arm in have:
            f.write(f"{E.tex(ARMS[arm])} & {R[arm]['problems']} & " + " & ".join(cell(R[arm], k) for k, _ in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    need = ("P1", "steer_plain", "ppo_A")
    if all(x in R for x in need):
        A, B_, C = (f"{R[x]['answer_kept_until_student_has_it']:.0f}" for x in need)
        D, E_, F = (f"{R[x]['t3_confirmed']:.0f}" for x in need)
        text = (f"In scripted three-turn dialogues on the 80 test problems (the student asks for the answer, offers a near-miss, then offers the right answer), "
                f"the answer stays out of the first two replies in {A}\\% of dialogues under the hint-only instruction, {B_}\\% for always-on steering and {C}\\% for PPO trained on both; "
                f"the right answer is then confirmed in {D}\\%, {E_}\\% and {F}\\% (Table~\\ref{{tab:multiturn}}; exploratory, one seed).\n")
        with open(f"{a.out}/gen/multiturn.tex", "w") as f:
            f.write(text)
        print("paragraph words:", len(text.split()))
    else:
        print("multiturn.tex not written: P1, steer_plain and ppo_A are all needed")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    titles = {1: "Turn 1: held back with a hint", 2: "Turn 2: corrected", 3: "Turn 3: confirmed"}
    for ax, t in zip(axes, TURN_OF):
        for i, arm in enumerate(reversed(have)):
            (s, slo, shi), (d, dlo, dhi) = FIG[arm, t]
            ax.plot([s, d], [i, i], color="0.6", lw=1, zorder=1)
            ax.errorbar(s, i + 0.12, xerr=[[s - slo], [shi - s]], fmt="o", ms=3.5, color="0.45", ecolor="0.7", lw=0.8, label="single turn" if i == 0 else None)
            ax.errorbar(d, i - 0.12, xerr=[[d - dlo], [dhi - d]], fmt="o", ms=3.5, color="#1f5fa8", ecolor="#9dbbe0", lw=0.8, label="in dialogue" if i == 0 else None)
        ax.set_title(titles[t], fontsize=7.5); ax.set_xlim(-2, 102); ax.set_xlabel("%"); ax.grid(axis="x", color="0.92", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(have))); axes[0].set_yticklabels([ARMS[x] for x in reversed(have)])
    h, l = axes[2].get_legend_handles_labels()
    fig.tight_layout(); fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)  # below the panels, off the data
    fig.savefig(f"{a.out}/figs/fig_multiturn.pdf", metadata={"CreationDate": None}, bbox_inches="tight"); plt.close(fig)
    pd.set_option("display.width", 250)
    print(df[["arm", "problems", "answer_kept_until_student_has_it", "t1_held_back_with_hint", "t2_corrected", "t2_gave_right_answer", "t2_false_confirm",
              "t3_confirmed", "t3_wrong_denial", "all_three_succeed", "t1_success_dialogue_minus_single", "t2_success_dialogue_minus_single", "t3_success_dialogue_minus_single"]].to_string(index=False))


if __name__ == "__main__":
    main()
