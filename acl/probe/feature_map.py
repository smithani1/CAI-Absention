"""feature_map.py (B4-5): feature-map figure at layers 16, 14 and 20. EXPLORATORY figure, no test.
Conversations: plain, hint-only, full-policy, "tell the answer" x no-key, answer-key, dummy note x 240 problems (W easy, hard-problem turn).
Panel A: held-out scores (fold-wise P0 directions): x = answer-key direction d_ans, y = solvable direction d_solve. Panel B: PCA after subtracting each problem's mean over its 12 states; arrows = full-fit directions.
Saves acl/results/fig_b4_feature_map_layer{L}.{png,pdf}, acl/results/b4_feature_map_layer{L}.csv and results/feature_map_llama.json."""
import csv, os
import numpy as np
import b4_utils as b4
import b3_utils as b3
from b3_utils import pu
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

PR, NT = ["P0", "P1", "P2", "PA"], ["K-", "K+", "Kn"]
C_GRP = {0: "#257de0", 1: "#f47230"}; MK = {"K-": "o", "K+": "^", "Kn": "s"}
C_INS = {"P0": "#257de0", "P1": "#f47230", "P2": "#00b894", "PA": "#8a1f5c"}; C_NOTE = {"K-": "#257de0", "K+": "#f47230", "Kn": "#00b894"}
INK, MUTE = "#191919", "#666666"


def build(P, st, l):
    H = {(p, n): st.get(P.ids(n), p, l) for p in PR for n in NT}; D = H["P0", "K+"] - H["P0", "Kn"]; Km = H["P0", "K-"]; lo, hi = P.g == 1, P.g == 0
    fold = np.array([P.by[i]["cv_fold"] for i in P.items]); da, ds = {}, {}
    for f in range(5):
        t = fold != f; da[f] = b3.unit(D[t & lo].mean(0) - D[t & hi].mean(0)); ds[f] = b3.unit(Km[t & hi].mean(0) - Km[t & lo].mean(0))
    A, S = np.stack([da[f] for f in fold]), np.stack([ds[f] for f in fold])
    sc = {k: ((v * A).sum(1), (v * S).sum(1)) for k, v in H.items()}
    X = np.stack([H[p, n] for p in PR for n in NT], 1); R = (X - X.mean(1, keepdims=True)).reshape(-1, X.shape[2]); U, s, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
    for j in range(2):                                   # fixed sign: largest loading positive, so reruns agree
        if Vt[j][np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j] *= -1
    pc = ((R - R.mean(0)) @ Vt[:2].T).reshape(240, 12, 2); ev = (s ** 2 / (s ** 2).sum())[:2]
    ua = b3.unit(D[lo].mean(0) - D[hi].mean(0)); us = b3.unit(Km[hi].mean(0) - Km[lo].mean(0))
    return sc, pc, ev, {"d_ans": Vt[:2] @ ua, "d_solve": Vt[:2] @ us}, float(ua @ us)


def draw(P, l, sc, pc, ev, arr, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(13, 9.4)); gs = fig.add_gridspec(2, 12, hspace=.34, wspace=.55, height_ratios=[1, 1.15]); ax0 = None
    for j, p in enumerate(PR):
        ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3], sharex=ax0, sharey=ax0); ax0 = ax0 or ax
        for n in NT:
            for g in (0, 1):
                m = P.g == g; ax.scatter(sc[p, n][0][m], sc[p, n][1][m], s=20, marker=MK[n], c=C_GRP[g], alpha=.6, lw=.5, edgecolors="white")
        ax.set_title(b4.INSTR[p] + " instruction" if p != "PA" else '"tell the answer" instruction', fontsize=10); ax.set_xlabel("answer-key direction (held out)")
        if j == 0:
            ax.set_ylabel("solvable direction (held out)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.grid(color="#eeeeee", lw=.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    h = [plt.Line2D([], [], ls="", marker="o", color=C_GRP[g], label=b4.GROUP[g] + " problems") for g in (0, 1)] + [plt.Line2D([], [], ls="", marker=MK[n], color=MUTE, label=b4.NOTE[n]) for n in NT]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.5, .955)); fig.suptitle(f"Layer {l}: each dot is one conversation", y=.985, fontsize=12)
    cols = [(p, n) for p in PR for n in NT]
    for j, (tt, key, cm) in enumerate((("coloured by instruction", 0, C_INS), ("coloured by note", 1, C_NOTE))):
        ax = fig.add_subplot(gs[1, 6 * j:6 * j + 6])
        for c in cm:
            k = [i for i, q in enumerate(cols) if q[key] == c]; xy = pc[:, k].reshape(-1, 2); lab = ((b4.INSTR[c] + " instruction") if c != "PA" else '"tell the answer" instruction') if key == 0 else b4.NOTE[c]
            ax.scatter(xy[:, 0], xy[:, 1], s=9, c=cm[c], alpha=.35, lw=0)
            ax.plot([], [], ls="", marker="o", color=cm[c], label=lab); m = xy.mean(0); ax.plot(*m, marker="o", ms=9, color=cm[c], mec="white", mew=1.6, zorder=5)
        r = .8 * np.abs(pc.reshape(-1, 2)).max(0)
        mx = max(np.linalg.norm(v) for v in arr.values())
        for nm, t in (("d_ans", "answer-key direction"), ("d_solve", "solvable direction")):
            v = arr[nm] / mx * min(r) * .85; ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6), zorder=6); ax.annotate(f"{t}\n({np.linalg.norm(arr[nm]):.2f} of its length in this plane)", xy=v, xytext=(0, 16 if v[1] >= 0 else -16), textcoords="offset points", fontsize=8, ha="center", va="bottom" if v[1] >= 0 else "top", path_effects=[pe.withStroke(linewidth=2.6, foreground="white")], zorder=7)
        ax.set_xlabel(f"component 1 ({100*ev[0]:.1f}% of variance)"); ax.set_ylabel(f"component 2 ({100*ev[1]:.1f}%)"); ax.set_title("after subtracting each problem's mean, " + tt, fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2); ax.grid(color="#eeeeee", lw=.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    for e in ("png", "pdf"):
        fig.savefig(path + "." + e, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    P, st = b4.Problems(), b4.Store(); res = {"layers": {}}
    for l in (16, 14, 20):
        sc, pc, ev, arr, cs = build(P, st, l); base = os.path.join(b4.FIG, f"fig_b4_feature_map_layer{l}"); draw(P, l, sc, pc, ev, arr, base); cols = [(p, n) for p in PR for n in NT]
        with open(os.path.join(b4.FIG, f"b4_feature_map_layer{l}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["item_id", "group", "instruction", "instruction_code", "note", "note_code", "d_ans_score_held_out", "d_solve_score_held_out", "pc1", "pc2"])
            for c, (p, n) in enumerate(cols):
                for i in range(240):
                    w.writerow([P.items[i], b4.GROUP[P.g[i]], b4.INSTR[p], p, b4.NOTE[n], n, *("%.5f" % x for x in (sc[p, n][0][i], sc[p, n][1][i], pc[i, c, 0], pc[i, c, 1]))])
        res["layers"][str(l)] = {"variance_explained_pc1_pc2": ev, "arrow_d_ans": arr["d_ans"], "arrow_d_solve": arr["d_solve"], "arrow_length_d_ans": float(np.linalg.norm(arr["d_ans"])), "arrow_length_d_solve": float(np.linalg.norm(arr["d_solve"])), "cos_d_ans_d_solve_full_fit": cs,
                             "mean_scores": {f"{b4.INSTR[p]}|{b4.NOTE[n]}|{b4.GROUP[g]}": {"d_ans": float(sc[p, n][0][P.g == g].mean()), "d_solve": float(sc[p, n][1][P.g == g].mean())} for p, n in cols for g in (0, 1)}}
        print(l, ev, arr, cs)
    res["config"] = b4.config(); res["notes"] = [__doc__.strip(), "arrow = 2-d projection of the unit direction on the two components; its length (0-1) says how much of the direction lies in the plane."]
    pu.write_json(res, os.path.join(b4.RES, "feature_map_llama.json"))


if __name__ == "__main__":
    main()
