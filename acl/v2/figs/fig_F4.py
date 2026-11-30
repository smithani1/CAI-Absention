"""F4, feature map (exploratory): where each arm's internal states sit against the base model's, in the two main directions of the base states.

--data states.npz with: arms (names, the base model first), jobs (one code per prompt, W R Rx Uc Uk), H (arms x prompts x 4096, layer 16, last
prompt token), v (4096, the steering vector). PCA is fitted on the base states only. Cosine = mean shift over prompts against v.
"""
import numpy as np
import style as S

COL = {"W": S.BLUE, "R": S.ORANGE, "Rx": S.AQUA, "Uc": "#6a4ce2", "Uk": "#ee7fac"}; MARK = {"W": "o", "R": "s", "Rx": "^", "Uc": "D", "Uk": "v"}
NAME = {c: n.replace("\n", " ") for c, n, *_ in S.JOBS} | {"Uc": "Flag a missing fact", "Uk": "Admit too hard"}
a = S.args(__doc__, "fig_F4")
if a.data:
    z = np.load(a.data, allow_pickle=False); arms, jobs, H, v = [str(x) for x in z["arms"]], np.array([str(x) for x in z["jobs"]]), z["H"].astype(np.float64), z["v"].astype(np.float64)
else:
    rng = np.random.default_rng(2); d = 64; jobs = np.repeat(list(COL), 40); scale = np.r_[6, 4, np.ones(d - 2)]
    mean = {j: rng.normal(size=d) * scale * 0.9 for j in COL}; base = np.array([mean[j] + rng.normal(size=d) * scale * 0.35 for j in jobs]); v = rng.normal(size=d) * scale
    arms = ["Hint only (reference)", "SFT, leak only", "SFT, all jobs", "DPO, all jobs", "GRPO, all jobs", "ReFT, all jobs", "Steering, always on"]
    H = np.array([base] + [base + k * v / np.linalg.norm(v) * 5 + np.array([np.random.default_rng(i * 10 + list(COL).index(j)).normal(size=d) * scale * 0.4 for j in jobs]) for i, k in enumerate((.6, .3, .4, .1, .5, 1.2))])
base = H[0]; mu = base.mean(0); _, s, Vt = np.linalg.svd(base - mu, full_matrices=False); P = Vt[:2]; var = s[:2] ** 2 / (s ** 2).sum()
proj = lambda X: (X - mu) @ P.T
B, k = proj(base), len(arms) - 1; cols = 3; nr = int(np.ceil(k / cols))
fig = S.plt.figure(figsize=(12.2, 2.9 * nr + 0.9)); gs = fig.add_gridspec(nr, cols + 1, width_ratios=[1] * cols + [1.0], wspace=0.14, hspace=0.24, left=0.05, right=0.98)
cos, lim = [], None
means = [np.array([proj(H[i][jobs == j]).mean(0) for j in COL if (jobs == j).any()]) for i in range(k + 1)]
pts = np.vstack([B] + means); lo, hi = pts.min(0), pts.max(0); pad = 0.06 * (hi - lo)
for i in range(1, k + 1):
    ax = fig.add_subplot(gs[(i - 1) // cols, (i - 1) % cols]); ax.scatter(*B.T, s=5, c=S.GREY, alpha=0.55, lw=0)
    for j in COL:
        m = jobs == j
        if not m.any(): continue
        p, q = B[m].mean(0), proj(H[i][m]).mean(0)
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=COL[j], lw=2, shrinkA=0, shrinkB=0), zorder=4); ax.scatter(*p, s=46, c=COL[j], marker=MARK[j], ec=S.SURFACE, lw=1.4, zorder=5)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1]); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(arms[i], fontsize=10, weight="bold"); ax.spines[:].set_color(S.GRID)
    if (i - 1) // cols == nr - 1: ax.set_xlabel(f"1st direction ({100 * var[0]:.0f}% of variation)", fontsize=8)
    if (i - 1) % cols == 0: ax.set_ylabel(f"2nd direction ({100 * var[1]:.0f}%)", fontsize=8)
    d = (H[i] - base).mean(0); cos.append(float(d @ v / (np.linalg.norm(d) * np.linalg.norm(v) + 1e-12)))
ax = fig.add_subplot(gs[:, cols]); y = np.arange(k); ax.barh(y, cos, height=0.42, color=S.BLUE)
for yy, c in zip(y, cos): ax.text(c + 0.03 * np.sign(c or 1), yy, f"{c:.2f}", va="center", ha="left" if c >= 0 else "right", fontsize=8.5)
ax.axvline(0, color=S.AXIS, lw=1); ax.set_yticks([])
for yy, name in zip(y, arms[1:]): ax.text(min(0, min(cos)) - 0.02, yy - 0.38, name, fontsize=8.5, va="center", ha="left", color=S.INK)
ax.invert_yaxis(); ax.set_xlim(min(0, min(cos)) - 0.22, max(0.3, max(cos)) + 0.28); ax.set_xticks([x for x in (-0.5, 0, 0.5, 1) if min(0, min(cos)) - 0.22 <= x <= max(0.3, max(cos)) + 0.28]); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0); ax.set_title("Does the arm move the state\nalong the steering vector?", fontsize=10, weight="bold"); ax.set_xlabel("cosine of the mean shift", fontsize=8)
h = [S.plt.Line2D([], [], color=COL[j], marker=MARK[j], lw=2, ms=7, mec=S.SURFACE, label=NAME[j]) for j in COL if (jobs == j).any()] + [S.plt.Line2D([], [], color=S.GREY, marker="o", lw=0, ms=4, label="base model, one prompt")]
fig.legend(handles=h, frameon=False, ncol=6, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.04 if nr == 1 else 1.0))
fig.text(0.5, 0.0, "Layer 16, last prompt token. Arrow: from where the base model's states sit to where the arm's states sit. Exploratory.\nThe steering vector partly carries warm tone (E4).", ha="center", va="top", fontsize=8.5, color=S.INK2)
S.finish(fig, a.out, not a.data)
