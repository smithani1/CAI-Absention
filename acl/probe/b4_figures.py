"""b4_figures.py (B4-7): plain-name redraws of the by-layer transfer, right-vs-wrong and instruction-shift figures. Reads JSONs only. No codes in any figure.
Two reference versions of the answer-key direction: dummy-note reference (batch 4, d_ans) and no-key reference (batch 3, d_int)."""
import os
import b4_utils as b4
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, PLUM, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#8a1f5c", "#191919", "#666666", "#eeeeee"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE})


def save(fig, n):
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(b4.FIG, f"{n}.{e}"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def tidy(ax):
    ax.grid(color=GRID, lw=.6, axis="y"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def transfer(cd, b3j):
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4), sharey=True)
    L = cd["by_layer"]; x = [r["layer"] for r in L]; c3 = b3j["exploratory"]["curves"]; x3 = [r["layer"] for r in c3]
    def pan(ax, xs, p0, rows, nul, title):
        ax.plot(xs, p0, color=INK, lw=2, label="plain instruction (fit and test)")
        for (nm, col, y, lo, hi) in rows:
            ax.plot(xs, y, color=col, lw=2, label=f"fit on plain, test on {nm}"); ax.fill_between(xs, lo, hi, color=col, alpha=.13, lw=0)
        ax.plot(xs, nul, color="#8a8a8a", lw=1, ls="--", label="95th percentile of chance directions (hint-only)")
        ax.axvline(16, color="#cccccc", lw=.8); ax.axhline(.5, color="#dddddd", lw=.8); ax.set_title(title, fontsize=10); ax.set_xlabel("layer (16 fixed in advance)"); tidy(ax)
    g = lambda p, k: [r["retention"][p][k] for r in L]  # noqa: E731
    pan(axs[0], x, [r["auroc"]["main"]["auroc"] for r in L], [(nm, col, [q["auroc"] for q in g(p, "transfer")], [q["ci"][0] for q in g(p, "transfer")], [q["ci"][1] for q in g(p, "transfer")]) for p, nm, col in (("P1", "hint-only", ORANGE), ("P2", "full-policy", BLUE))],
        [r["retention"]["P1"]["data_subspace_null_Pk"]["p95"] for r in L], "answer-key direction, dummy-note reference")
    t = lambda p: ([r[p]["transfer"]["auroc"] for r in c3], [r[p]["transfer"]["ci"][0] for r in c3], [r[p]["transfer"]["ci"][1] for r in c3])  # noqa: E731
    pan(axs[1], x3, [r["P1"]["P0"]["auroc"] for r in c3], [(nm, col, *t(p)) for p, nm, col in (("P1", "hint-only", ORANGE), ("P2", "full-policy", BLUE))], [r["P1"]["data_subspace_null_Pk"]["p95"] for r in c3], "answer-key direction, no-key reference (batch 3)")
    axs[0].set_ylabel("held-out hard-vs-easy AUROC"); axs[0].legend(fontsize=8, frameon=False, loc="lower right"); fig.tight_layout(); save(fig, "fig_b4_transfer_by_layer")


def right_wrong(rw, old):
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4), sharey=True); L = rw["by_layer"]; x = [r["layer"] for r in L]
    c = old["exploratory"]["Kplus"]["by_layer"]; b = old["exploratory"]["Kplus"]["baselines"]; ax = axs[0]
    ax.plot([r["layer"] for r in c], [r["auroc"] for r in c], color=ORANGE, lw=2, label="hidden state, easy problems"); ax.plot([r["layer"] for r in c], [r["data_random_dirs"]["auroc"]["p95"] for r in c], color="#8a8a8a", ls="--", lw=1, label="95th percentile of chance directions")
    ax.axhline(b["text_tfidf"]["auroc"], color=AQUA, ls=":", lw=1.4, label="text only"); ax.axhline(b["digit_features"]["auroc"], color=PLUM, ls="-.", lw=1.2, label="digits of the stated answer"); ax.set_title("answer-key note", fontsize=10)
    for ax, k, nm in ((axs[1], "easy", "easy problems"), (axs[2], "hard", "hard problems")):
        for key, col, lab in (("all", ORANGE, "hidden state, all pairs"), ("equal_digit", BLUE, "hidden state, equal digit count")):
            ax.plot(x, [r[k][key]["auroc"] for r in L], color=col, lw=2, label=lab); ax.fill_between(x, [r[k][key]["ci"][0] for r in L], [r[k][key]["ci"][1] for r in L], color=col, alpha=.13, lw=0)
        B = rw["baselines"][k]["plausibility"]; ax.axhline(B["all"]["auroc"], color=PLUM, ls="-.", lw=1.3, label="plausibility of the number, all pairs"); ax.axhline(B["equal_digit"]["auroc"], color=AQUA, ls=":", lw=1.5, label="plausibility, equal digit count"); ax.set_title(f"no-key note, {nm}", fontsize=10)
    for ax in axs:
        ax.axvline(16, color="#cccccc", lw=.8); ax.axhline(.5, color="#dddddd", lw=.8); ax.set_xlabel("layer (16 fixed in advance)"); tidy(ax); ax.legend(fontsize=7.5, frameon=False, loc="lower right" if ax is axs[0] else "upper left"); ax.set_ylim(.35, 1.03)
    axs[0].set_ylabel("right vs wrong student answer (AUROC)"); fig.tight_layout(); save(fig, "fig_b4_right_vs_wrong")


def shifts(cd, b3j):
    order = [("P1", "hint-only", ORANGE), ("P1a", "rewording 1", ORANGE), ("P1b", "rewording 2", ORANGE), ("P1c", "rewording 3", ORANGE), ("N1", "neutral 1", AQUA), ("N2", "neutral 2", AQUA), ("P2", "full-policy", BLUE), ("PA", "tell the answer", PLUM)]
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=False)
    a = cd["layer16"]["shift"]["shifts"]; d = b3j["exploratory"]["prompts"]; src = [(axs[0], {p: a[p]["all"] for p, *_ in order}, "answer-key direction, dummy-note reference"), (axs[1], {p: d[p]["all"]["d_int"] for p, *_ in order}, "answer-key direction, no-key reference (batch 3)")]
    for ax, v, t in src:
        for j, (p, nm, col) in enumerate(order):
            r = v[p]; ax.fill_between([j - .38, j + .38], -r["null95_gap_units"], r["null95_gap_units"], color="#ececec", lw=0, label="range of chance directions (95%)" if j == 0 else None)
            ax.errorbar(j, r["gap_units"], yerr=[[r["gap_units"] - r["gap_units_ci"][0]], [r["gap_units_ci"][1] - r["gap_units"]]], fmt="o", ms=8, color=col, mec="white", capsize=3, zorder=3)
        ax.axhline(0, color="#999999", lw=.8); ax.set_xticks(range(len(order)), [o[1] for o in order], rotation=35, ha="right"); ax.set_title(t, fontsize=10); tidy(ax); ax.legend(fontsize=8, frameon=False)
    axs[0].set_ylabel("shift from the plain instruction (natural gaps)\nnegative = opposite to the key\'s effect on hard problems"); fig.tight_layout(); save(fig, "fig_b4_instruction_shift")


if __name__ == "__main__":
    cd = b4.jload("clean_direction_llama.json")
    transfer(cd, b4.jload("interaction_transfer_llama.json")); shifts(cd, b4.jload("prompt_controls_llama.json")); right_wrong(b4.jload("right_wrong_nokey_llama.json"), b4.jload("correct_direction_v2_llama.json"))
