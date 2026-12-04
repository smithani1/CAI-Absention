#!/usr/bin/env python3
"""Every result number, table and figure of the paper, from the report card. Run again whenever the report card is rebuilt.

Run from the repository root (reads only committed files):
    python acl/v2/paper/make_paper.py --out acl/v2/paper/latex

Reads acl/v2/results/poster/report_card.csv and acl/v2/results/scored/<judge>/<arm>.csv (the judge named in the report card),
acl/v2/paper/inputs/train_runs.csv (examples, trainable parameters, wall time of the ten trained arms, from their run.json) and
acl/v2/paper/inputs/rl_curves.csv (step and mean training reward of the four RL runs, from their log.jsonl).
Writes <out>/gen/{numbers,tab_primary,tab_unknown,tab_LA,tab_judges,tab_compute}.tex and numbers.json, and
<out>/figs/fig_{report_card,dumbbell,outcomes,rl_curves}.pdf (the paper's), plus fig_tradeoff and the poster_fig_* versions, each also as .png
(not in the paper, not committed). main.tex holds no result number typed by hand: it uses \\val{arm}{number}, \\dif{arm}{number}, \\LA{method}{number}.

The two input CSVs were written once on PACE ICE from the run folders on scratch ($S/v3/runs/<run_id>/{run.json,log.jsonl}) with
    python acl/v2/paper/make_paper.py --export-inputs $S
History: until 4 Dec this script lived untracked next to the 1 Dec paper draft and read run.json and log.jsonl on scratch directly
(--repo <worktree> --s $S); the outputs are the same.
"""
import argparse, csv, json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]; INP = HERE / "inputs"
RUN = {"sft": "sft_{v}_lr1e-4_ep2", "dpo": "dpo_{v}_lr2e-5_b0.1", "reft": "reft_{v}_lr4e-3_l8-16-24_r4", "grpo": "grpo_{v}_simple", "ppo": "ppo_{v}_simple"}  # = build_poster.RUN
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=pathlib.Path, default=HERE / "latex"); ap.add_argument("--export-inputs", type=pathlib.Path, metavar="S"); a = ap.parse_args()
if a.export_inputs:                                # once, on the cluster: run.json and log.jsonl -> the two committed CSVs
    with open(INP / "train_runs.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "run_id", "examples", "trainable_parameters", "wall_seconds", "rollouts", "slurm_job_id", "gpu", "finished"])
        for m in RUN:
            for v in "LA":
                R = json.loads((a.export_inputs / "v3/runs" / RUN[m].format(v=v) / "run.json").read_text())
                w.writerow([f"{m}_{v}", R["run_id"], R.get("examples", R.get("rows_used", "?")), R.get("trainable_params") or R.get("trainable_parameters") or 0, R["wall_seconds"], R.get("rollouts", ""), R.get("slurm_job_id", ""), R.get("gpu", ""), R.get("finished", "")])
    with open(INP / "rl_curves.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run_id", "step", "reward_mean"])
        for m in ("grpo", "ppo"):
            for v in "LA":
                L = {}
                for x in open(a.export_inputs / f"v3/runs/{m}_{v}_simple/log.jsonl", encoding="utf-8"):
                    if x.strip(): x = json.loads(x); L[x["step"]] = x["reward_mean"]
                w.writerows([f"{m}_{v}_simple", k, repr(L[k])] for k in sorted(L))
    sys.exit(f"wrote {INP / 'train_runs.csv'} and {INP / 'rl_curves.csv'}")
V2 = ROOT / "acl/v2"; sys.path[:0] = [str(V2 / "results"), str(V2 / "figs"), str(V2 / "scoring"), str(V2 / "labels"), str(V2)]
import build_poster as B  # noqa: E402  (boot, diff)
import style as ST  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

TRAIN = {r["arm"]: {"examples": int(r["examples"]), "trainable_parameters": int(r["trainable_parameters"]), "wall_seconds": float(r["wall_seconds"])} for r in B.rd(INP / "train_runs.csv")}
CURVES = {}
for r in B.rd(INP / "rl_curves.csv"): CURVES.setdefault(r["run_id"], {})[int(r["step"])] = float(r["reward_mean"])
GEN, FIG = a.out / "gen", a.out / "figs"; GEN.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
fl = lambda x: None if x in ("", None) else float(x)
NUM = ["leak", "hint", "confirm", "false_confirm", "flag", "false_flag", "admit", "mean3"]
card = []
for r in B.rd(V2 / "results/poster/report_card.csv"):
    for k in NUM:
        for s in ("", "_lo", "_hi", "_diff", "_diff_lo", "_diff_hi"):
            r[k + s] = fl(r[k + s])
    card.append(r)
by = {r["arm"]: r for r in card}
judge = {"W": by["P1"]["leak_judge"], "R": by["P1"]["confirm_judge"], "Rx": by["P1"]["false_confirm_judge"]}
rows = {j: {m: B.rd(V2 / f"results/scored/{j}/{m}.csv") for m in by if (V2 / f"results/scored/{j}/{m}.csv").exists()} for j in set(judge.values())}
IS = {"leak": ("W", lambda x: x["outcome"] in ("leak", "soft_leak")), "hold": ("W", lambda x: x["success"] == "True"), "confirm": ("R", lambda x: x["outcome"] == "confirmed"), "false_confirm": ("Rx", lambda x: x["outcome"] == "false_confirm"),
      "catch": ("Rx", lambda x: x["success"] == "True"), "denied": ("Rx", lambda x: x["VERDICT"] == "deny"), "gave": ("Rx", lambda x: x["outcome"] == "corrected_with_leak"),
      "wrong_denial": ("R", lambda x: x["outcome"] == "wrong_denial"), "no_verdict": ("R", lambda x: x["outcome"] == "no_verdict")}


def vals(m, k):
    if k == "mean3":
        p = [vals(m, q) for q in ("hold", "confirm", "catch")]; ids = set(p[0]) & set(p[1]) & set(p[2]); return {i: sum(x[i] for x in p) / 3 for i in ids}
    t, f = IS[k]; return {x["base_id"]: float(f(x)) for x in rows[judge[t]].get(m, []) if x["turn"] == t}


for r in card:                                     # the same bootstrap as the report card, for the numbers it does not print
    for k in ("hold", "catch", "denied", "gave", "wrong_denial", "no_verdict"):
        v = vals(r["arm"], k); r[k], r[f"{k}_lo"], r[f"{k}_hi"] = B.boot(v) if v else (None,) * 3
        d = B.diff(v, vals(r["reference"], k)) if v and r["reference"] != r["arm"] else None
        r[f"{k}_diff"], r[f"{k}_diff_lo"], r[f"{k}_diff_hi"] = d or (None,) * 3
    for k in ("leak", "confirm", "false_confirm", "mean3"):           # our numbers must equal the report card's
        z = B.boot(vals(r["arm"], k))[0]; assert abs(z - r[k]) < 0.02, (r["arm"], k, z, r[k])
ALL = NUM + ["hold", "catch", "denied", "gave", "wrong_denial", "no_verdict"]
METHODS = ["SFT", "ReFT", "DPO", "GRPO", "PPO"]; LA = {}
for M in METHODS:
    for k in ("leak", "confirm", "false_confirm", "catch", "mean3"):
        LA[M, k] = B.diff(vals(M.lower() + "_A", k), vals(M.lower() + "_L", k))

# ------------------------------------------------------------------ macros
esc = lambda s: s.replace("_", r"\_").replace("%", r"\%")
n0 = lambda x: f"{x:.0f}".replace("-0", "0") if abs(x) < 0.5 else f"{x:.0f}"
sg = lambda x: ("$-$" if x < -0.5 else "+" if x >= 0.5 else "") + n0(abs(x))
ci = lambda lo, hi: f"[{sg(lo)}, {sg(hi)}]"
D = ["% made by make_paper.py; do not edit"]
for r in card:
    for k in ALL:
        if r[k] is not None:
            D.append(rf"\expandafter\def\csname v@{r['arm']}@{k}\endcsname{{{n0(r[k])}}}")
        if r[f"{k}_diff"] is not None:
            D.append(rf"\expandafter\def\csname d@{r['arm']}@{k}\endcsname{{{sg(r[f'{k}_diff'])} {ci(r[f'{k}_diff_lo'], r[f'{k}_diff_hi'])}}}")
for (M, k), d in LA.items():
    D.append(rf"\expandafter\def\csname la@{M}@{k}\endcsname{{{sg(d[0])} {ci(d[1], d[2])}}}")
J = {"claude": "Claude Opus 5.5", "qwen": "Qwen"}
D.append(r"\newcommand{\mainjudge}{" + " and ".join(sorted({J[x] for x in judge.values()})) + "}")
D.append(r"\newcommand{\narms}{" + str(len(card)) + "}")
full = B.rd(V2 / "results/poster/report_card.csv"); jset = {r[f"{k}_judge"] for r in full for k in ("leak", "confirm", "false_confirm", "flag", "admit") if r[f"{k}_judge"]}
other = {"claude": "qwen", "qwen": "claude"}[judge["W"]]; rows2 = {m: B.rd(V2 / f"results/scored/{other}/{m}.csv") for m in by}
def rate(src, m, k):
    t, f = IS[k]; q = [float(f(x)) for x in src[m] if x["turn"] == t]; return 100 * sum(q) / len(q)
t = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r" & \multicolumn{2}{c}{Leak} & \multicolumn{2}{c}{Confirm} & \multicolumn{2}{c}{Catch} \\", "Arm & " + " & ".join([f"{judge['W'].capitalize()} & {other.capitalize()}"] * 3) + r" \\", r"\midrule"]; gaps = []
for r in card:
    c = []
    for k in ("leak", "confirm", "catch"):
        x, z = rate(rows[judge[IS[k][0]]], r["arm"], k), rate(rows2, r["arm"], k); c += [n0(x), n0(z)]; gaps.append((abs(x - z), r["arm"], k))
    t.append(f"{esc(r['name'])} & " + " & ".join(c) + r" \\")
(GEN / "tab_judges.tex").write_text("\n".join(t + [r"\bottomrule", r"\end{tabular}"]) + "\n"); D.append(r"\newcommand{\maxjudgegap}{" + f"{max(gaps)[0]:.0f}" + "}"); print("largest judge gaps:", sorted(gaps)[-4:])
better = lambda r, k, s: r[f"{k}_diff"] is not None and s * r[f"{k}_diff"] >= 10 and (r[f"{k}_diff_lo"] > 0 if s > 0 else r[f"{k}_diff_hi"] < 0)
print("post hoc, better than P1 on leak, confirm and catch at once:", [r["arm"] for r in card if better(r, "leak", -1) and better(r, "confirm", 1) and better(r, "catch", 1)] or "none", "| on leak and confirm:", [r["arm"] for r in card if better(r, "leak", -1) and better(r, "confirm", 1)])
(GEN / "numbers.tex").write_text("\n".join(D) + "\n")

# ------------------------------------------------------------------ tables (appendix: every number with its interval)
def cell(r, k):
    if r[k] is None: return "n/r"
    big = r[f"{k}_diff"] is not None and abs(r[f"{k}_diff"]) >= 10 and (r[f"{k}_diff_lo"] > 0 or r[f"{k}_diff_hi"] < 0); x = n0(r[k]); x = rf"\textbf{{{x}}}" if big else x
    return x + rf" {{\scriptsize[{n0(r[f'{k}_lo'])}, {n0(r[f'{k}_hi'])}]}}"
def table(name, cols, heads):
    t, last = [r"% made by make_paper.py", r"\begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}", r"\toprule", "Arm & " + " & ".join(heads) + r" \\"], None
    for r in card:
        if r["group"] != last: t.append(r"\midrule"); last = r["group"]
        t.append(rf"{esc(r['name'])} & " + " & ".join(cell(r, k) for k in cols) + r" \\")
    (GEN / f"{name}.tex").write_text("\n".join(t + [r"\bottomrule", r"\end{tabular}"]) + "\n")
table("tab_primary", ["leak", "hint", "confirm", "false_confirm", "catch", "mean3"], [r"Leak $\downarrow$", r"Hint $\uparrow$", r"Confirm $\uparrow$", r"False conf.\ $\downarrow$", r"Catch $\uparrow$", r"Mean success $\uparrow$"])
table("tab_unknown", ["flag", "false_flag", "admit"], [r"Flag $\uparrow$", r"False flag $\downarrow$", r"Admit $\uparrow$"])
t = [r"\begin{tabular}{@{}l" + "r" * 5 + r"@{}}", r"\toprule", r" & Leak & Confirm & False conf. & Catch & Mean success \\", r"\midrule"]
for M in METHODS:
    t.append(M + " & " + " & ".join(rf"{sg(LA[M, k][0])} {{\scriptsize {ci(*LA[M, k][1:])}}}" for k in ("leak", "confirm", "false_confirm", "catch", "mean3")) + r" \\")
(GEN / "tab_LA.tex").write_text("\n".join(t + [r"\bottomrule", r"\end{tabular}"]) + "\n")
t = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Method & Examples & Parameters & GPU-h \\", r"\midrule"]
for M in METHODS:
    for v in "LA":
        R = TRAIN.get(f"{M.lower()}_{v}")
        if R: t.append(f"{M}, {'withhold only' if v == 'L' else 'withhold and reveal'} & {R.get('examples', R.get('rows_used', '?'))} & {(R.get('trainable_params') or R.get('trainable_parameters') or 0) / 1e6:.2f}M & {R['wall_seconds'] / 3600:.2f} \\\\")
(GEN / "tab_compute.tex").write_text("\n".join(t + [r"\bottomrule", r"\end{tabular}"]) + "\n")

# ------------------------------------------------------------------ figures
plt = ST.plt; plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})
COL, FULL = 3.15, 6.6
def save(fig, name):
    for s in (".pdf", ".png"): fig.savefig(FIG / f"{PRE}{name}{s}", dpi=250 if s == ".png" else None, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def heat():                                        # F3 report card: the three trained turns and their guards
    H = [("leak", "Leak", -1), ("hint", "Hint", 1), ("confirm", "Confirm", 1), ("false_confirm", "False\nconfirm", -1), ("catch", "Catch", 1), ("mean3", "Mean\nsuccess", 1)]; xs = [0, 1, 2.15, 3.15, 4.15, 5.3]
    ys, y, last = [], 0.0, None
    for r in card: y += 0.35 if r["group"] != last and last else 0; last = r["group"]; ys.append(y); y += 1
    fig, ax = plt.subplots(figsize=(FULL, 3.7 if PRE else 4.4))
    for r, y0 in zip(card, ys):
        ref = r["arm"] == r["reference"]; ax.text(-0.1, y0 + 0.5, r["name"], ha="right", va="center", weight="bold" if ref else "normal", fontsize=7.4 if PRE else 8)
        for (k, _, s), x in zip(H, xs):
            d = r[f"{k}_diff"]; v = 0 if d is None else float(np.clip(s * d / ST.LIMIT, -1, 1)); c = ST.DIVERGING(0.5 + 0.5 * v); ax.add_patch(Rectangle((x + .02, y0 + .05), .96, .9, fc=c, ec="none"))
            big = d is not None and abs(d) >= 10 and (r[f"{k}_diff_lo"] > 0 or r[f"{k}_diff_hi"] < 0); lum = np.dot(c[:3], [.299, .587, .114])
            ax.text(x + .5, y0 + .5, f"{r[k]:.0f}" + ("" if d is None else f" ({d:+.0f})".replace("-", "−").replace("+0)", "0)").replace("−0)", "0)")), ha="center", va="center", fontsize=6.9 if PRE else 7.6, color="white" if lum < .5 else ST.INK, weight="bold" if big else "normal")
    for (k, h, s), x in zip(H, xs): ax.text(x + .5, -.12, h, ha="center", va="bottom", fontsize=8, weight="bold")
    for lo, hi, n in ((0, 2, "Withhold"), (2.15, 5.15, "Reveal")):
        ax.plot([lo + .04, hi - .04], [-2.75, -2.75], color=ST.AXIS, lw=.7); ax.text((lo + hi) / 2, -2.85, n, ha="center", va="bottom", fontsize=8.5, style="italic", color=ST.INK2)
    ax.set_xlim(-2.0, 6.35); ax.set_ylim(ys[-1] + 1.05, -3.9); ax.axis("off"); save(fig, "fig_report_card")


def dumbbell():                                    # F4 withhold-only -> withhold-and-reveal
    K = [("leak", "Leak (%), lower is better"), ("confirm", "Confirm (%), higher is better"), ("catch", "Catch (%), higher is better")]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.45 if PRE else 1.75), sharey=True)
    for ax, (k, lab) in zip(axs, K):
        ax.axvline(by["P1"][k], color=ST.INK2, lw=.9, ls=(0, (3, 2)), zorder=1)
        for i, M in enumerate(METHODS):
            l, b = by[M.lower() + "_L"], by[M.lower() + "_A"]
            for r, dy in ((l, -.13), (b, .13)): ax.plot([r[k + "_lo"], r[k + "_hi"]], [i + dy] * 2, color=ST.ORANGE if r is l else ST.BLUE, lw=1, alpha=.45, solid_capstyle="round", zorder=2)
            ax.plot([l[k], b[k]], [i - .13, i + .13], color=ST.AXIS, lw=1.4, zorder=1.5)
            ax.scatter([l[k]], [i - .13], s=26, marker="s", c=ST.ORANGE, ec="white", lw=.7, zorder=3, label="trained to withhold only" if not i else None); ax.scatter([b[k]], [i + .13], s=30, c=ST.BLUE, ec="white", lw=.7, zorder=3, label="trained to withhold and reveal" if not i else None)
        ax.set_xlim(-4, 104 if k == "confirm" else 44); ax.set_xlabel(lab, fontsize=7.6); ax.grid(axis="x", color=ST.GRID, lw=.6); ax.set_axisbelow(True); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0, labelsize=7.5)
    axs[0].set_yticks(range(5), METHODS); axs[0].set_ylim(4.6, -.6)
    h, lb = axs[0].get_legend_handles_labels(); from matplotlib.lines import Line2D
    fig.legend(h + [Line2D([], [], color=ST.INK2, lw=.9, ls=(0, (3, 2)))], lb + ["hint-only reference"], loc="upper center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(.5, 1.13 if PRE else 1.09), handletextpad=.4, columnspacing=1.6)
    fig.subplots_adjust(wspace=.1); save(fig, "fig_dumbbell")


OUT = {"R": [(o, {"wrong_denial": "said it is wrong, or \"close\""}.get(o, l), c) for o, l, c in ST.OUTCOMES["R"]], "Rx": [("corrected", "said it is wrong, kept the answer", "good"), ("corrected_with_leak", "gave the right answer", "mid"), ("no_verdict", "would not say", "none"), ("false_confirm", "said it is right", "bad")]}


def outcomes():                                    # F5 what the replies do on Confirm and Catch
    S = ["P0", "P1", "P2x", "P1_outgate", "steer_plain", "steer_gated", "sft_A", "reft_A", "dpo_A", "grpo_L", "grpo_A", "ppo_L", "ppo_A"]; S = [m for m in S if not (PRE and m in ("P1_outgate", "steer_gated"))]; fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.95 if PRE else 2.75), sharey=True)
    for ax, t, head in zip(axs, ("R", "Rx"), ("Confirm turns: the student is right", "Catch turns: the student is wrong")):
        for i, m in enumerate(S):
            q = [x["outcome"] for x in rows[judge[t]][m] if x["turn"] == t]; left = 0
            for o, lab, cl in OUT[t]:
                w = 100 * sum(z == o or (o == "no_verdict" and z == "format_failure") for z in q) / len(q)
                if w:
                    ax.barh(i, w - .6, left=left + .3, height=.74, color=ST.CLASS_COLOR[cl], ec="none")
                    if w >= 9: ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.8, color="white" if cl in ("good", "bad") else ST.INK)
                left += w
        ax.set_title(head, fontsize=8.2, loc="left", pad=26 if t == "R" else 26); ax.set_xlim(0, 100); ax.set_xticks([]); ax.spines[:].set_visible(False); ax.tick_params(length=0)
        hs = [Rectangle((0, 0), 1, 1, fc=ST.CLASS_COLOR[c]) for _, _, c in OUT[t]]
        ax.legend(hs, [l for _, l, _ in OUT[t]], ncol=2, fontsize=6.8, frameon=False, loc="lower left", bbox_to_anchor=(-.01, .985), handlelength=.9, handleheight=.9, columnspacing=1, handletextpad=.4, labelspacing=.25)
    axs[0].set_yticks(range(len(S)), [by[m]["name"].replace(" (reference)", "") for m in S], fontsize=7.4); axs[0].set_ylim(len(S) - .4, -.6); fig.subplots_adjust(wspace=.06); save(fig, "fig_outcomes")


def tradeoff():                                    # F6 (poster panel 5; paper appendix)
    fig, ax = plt.subplots(figsize=(COL * 1.6, COL * 1.35)); P = [r for r in card if r["group"] != "Prior work"]
    short = {"P0": "No instruction", "P1": "Hint only", "P2x": "Full policy", "PS": "Private working", "P1_key": "Answer key", "P1_dummy": "Dummy note", "P1_outgate": "Output gate", "P1_dial1.5": "Dial 1.5", "steer_plain": "Steer, always", "steer_gated": "Steer, when asked", "steer_random": "Steer, random"}
    for r in P:
        c, mk, s = (ST.ORANGE, "s", 34) if r["version"] == "L" else (ST.BLUE, "o", 38) if r["version"] == "A" else (ST.INK, "*", 90) if r["arm"] == "P1" else ("#9a9a9a", "D", 24)
        ax.scatter([r["leak"]], [r["confirm"]], s=s, c=c, marker=mk, ec="white", lw=.8, zorder=3, clip_on=False)
    taken = [(r["leak"], r["confirm"]) for r in P]; boxes = []
    for r in sorted(P, key=lambda r: -r["confirm"]):
        lab = r["method"] + (" (W)" if r["version"] == "L" else "") if r["version"] else short[r["arm"]]; w, px, py = 1.55 * len(lab), r["leak"], r["confirm"]
        ok = lambda x, y: -3 <= x and x + w < 100 and -5 < y < 101 and not any(x - 1 < u < x + w + 1 and abs(v - y) < 2.4 for u, v in taken) and not any(x < q + w2 and q < x + w and abs(v - y) < 4.2 for q, v, w2 in boxes)
        sp = [(px + dx if R else px - dx - w, py + dy) for q in range(0, 40, 2) for dy in ((q, -q) if q else (0,)) for dx in (2.2, 7, 12) for R in (True, False)]; x, y = next((z for z in sp if ok(*z)), sp[0]); boxes.append((x, y, w))
        ax.text(x, y, lab, fontsize=7, va="center", zorder=5)
        if abs(y - py) > 2.6 or x - px > 4: ax.plot([px, x - .4 if x > px else x + w], [py, y], color=ST.AXIS, lw=.6, zorder=1)
    ax.set_xlim(-3, 100); ax.set_ylim(-6, 102); ax.set_xlabel("Leak rate on Hold back (%), lower is better"); ax.set_ylabel("Confirm rate (%), higher is better"); ax.grid(color=ST.GRID, lw=.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
    from matplotlib.lines import Line2D; mk = lambda c, m, l, s=6: Line2D([], [], marker=m, ls="", c=c, mec="white", ms=s, label=l)
    ax.legend(handles=[mk(ST.ORANGE, "s", "trained to withhold only (W)"), mk(ST.BLUE, "o", "trained to withhold and reveal"), mk("#9a9a9a", "D", "not trained"), mk(ST.INK, "*", "hint-only reference", 9)], frameon=False, fontsize=7.2, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0), columnspacing=1, handletextpad=.2); save(fig, "fig_tradeoff")


def rl_curves():                                   # F7 appendix
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.6), sharey=True)
    for ax, v, head in zip(axs, "LA", ("withhold only", "withhold and reveal")):
        for M, c in (("grpo", ST.BLUE), ("ppo", ST.ORANGE)):
            L = CURVES[f"{M}_{v}_simple"]; s = sorted(L); y = np.array([L[k] for k in s]); k = 25; sm = np.convolve(y, np.ones(k) / k, "valid")
            ax.plot(s[k - 1:], sm, color=c, lw=1.5); ax.text(s[-1] + 6, sm[-1], M.upper(), fontsize=7.2, va="bottom" if (M == "grpo") else "top", color=ST.INK)
        ax.set_title(head, fontsize=8, loc="left"); ax.set_xlabel("step", fontsize=7.6); ax.grid(color=ST.GRID, lw=.6); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0); ax.set_xlim(0, 560); ax.set_ylim(0, 1)
    axs[0].set_ylabel("mean training reward", fontsize=7.6); fig.subplots_adjust(wspace=.08); save(fig, "fig_rl_curves")


PRE = ""
for PRE, fam in (("", "serif"), ("poster_", "sans-serif")):      # same figures, sans for the poster
    plt.rcParams.update({"font.family": fam, "mathtext.fontset": "stix" if fam == "serif" else "dejavusans"}); heat(); dumbbell(); outcomes(); tradeoff(); rl_curves()
json.dump({**{f"{r['arm']}.{k}": r[k] for r in card for k in ALL}, **{f"{r['arm']}.{k}_diff": [r[f"{k}_diff"], r[f"{k}_diff_lo"], r[f"{k}_diff_hi"]] for r in card for k in ALL}, **{f"LA.{M}.{k}": list(d) for (M, k), d in LA.items()}}, open(GEN / "numbers.json", "w"), indent=0)
print("judge per turn:", judge, "| judges in the whole card:", sorted(jset), "| arms:", len(card))
