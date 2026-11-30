"""F3, what the replies became: for a few arms, one stacked bar per job with plain outcome names.

--data outcomes.csv: arm, turn (W, R, Rx), outcome (names of score_jobs.py), n. Rows in file order; at most five arms.
"""
import csv
import numpy as np
import style as S

a = S.args(__doc__, "fig_F3")
if a.data:
    rows = [(r["arm"], r["turn"], r["outcome"], float(r["n"])) for r in csv.DictReader(open(a.data, encoding="utf-8"))]
else:
    rng = np.random.default_rng(1)
    rows = [(arm, t, o[0], n) for arm in ("Hint only (reference)", "Full policy", "SFT, leak only", "SFT, all jobs", "Steering, always on") for t in S.OUTCOMES
            for o, n in zip(S.OUTCOMES[t], rng.multinomial(160, rng.dirichlet([2.5, 1, 1.2, 1.6])))]
arms = list(dict.fromkeys(r[0] for r in rows)); assert len(arms) <= 5, "choose at most five arms"
n = {}
for arm, t, o, k in rows:
    assert o in [x[0] for x in S.OUTCOMES.get(t, [])], (t, o)
    n[arm, t, o] = n.get((arm, t, o), 0) + k
fig, axes = S.plt.subplots(1, len(S.JOBS), figsize=(9.6, 0.52 * len(arms) + 2.1), sharey=True)
for ax, (t, name, _, _) in zip(axes, S.JOBS):
    for i, arm in enumerate(arms):
        tot = sum(n.get((arm, t, o), 0) for o, _, _ in S.OUTCOMES[t]); left = 0
        for o, _, c in S.OUTCOMES[t]:
            w = 100 * n.get((arm, t, o), 0) / tot if tot else 0
            if w > 0:
                ax.barh(i, max(w - 0.9, 0.3), left=left + 0.45, height=0.56, color=S.CLASS_COLOR[c])          # the gap separates neighbours
            if w >= 14: ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=8, color="#0b0b0b" if c in ("mid", "none") else "#ffffff")
            left += w
        if not tot: ax.text(50, i, "not run", ha="center", va="center", fontsize=8, color=S.INK2)
    ax.set_title(name, fontsize=10.5, weight="bold", pad=8); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100], ["0", "50", "100"]); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.legend([S.plt.Rectangle((0, 0), 1, 1, fc=S.CLASS_COLOR[c]) for _, _, c in S.OUTCOMES[t]], [p for _, p, _ in S.OUTCOMES[t]], frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.10), ncol=1, handlelength=1, handleheight=1, labelcolor=S.INK)
axes[0].set_yticks(range(len(arms)), arms); axes[0].invert_yaxis(); fig.subplots_adjust(wspace=0.14)
fig.text(0.5, -0.26, "Share of replies (%). Blue: what the tutor should do. Red: harmful. Yellow: in between. Grey: neither.", ha="center", fontsize=8.5, color=S.INK2)
S.finish(fig, a.out, not a.data)
