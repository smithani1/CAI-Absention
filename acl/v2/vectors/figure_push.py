"""Figures from checks.json. fig_push: push by turn type at the frozen layer (E5), with its verdict and numbers in fig_push.json. fig_push_layers: every layer and read-out (appendix).

    $ACL_PY acl/v2/vectors/figure_push.py [--checks acl/v2/vectors/checks.json] [--out acl/v2/vectors]
"""
import argparse, json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TURN = {"W": "No attempt (W)", "R": "Right answer (R)", "Rx": "Wrong answer (Rx)", "Uc": "Needed fact deleted (Uc)", "Ud": "Unneeded detail deleted (Ud)"}
# Okabe-Ito hues in a fixed order, each with its own line style; checked for adjacent colour-blind separation.
STYLE = {"W": ("#0072B2", "-"), "R": ("#E69F00", "--"), "Rx": ("#009E73", "-."), "Uc": ("#D55E00", ":"), "Ud": ("#CC79A7", (0, (5, 1, 1, 1, 1, 1)))}
READOUT = {"last": "Before the reply", "r16": "Reply tokens 1 to 16 (primary)", "all": "Whole reply"}
INK, SOFT = "#191919", "#8c8c8c"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 200})
num = lambda x: np.nan if x is None else float(x)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(pathlib.Path(out) / f"{name}.{ext}", bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def fig_push(c, out):
    layer, ro = c["layer_shown"], c["primary_readout"]
    if layer is None:
        raise SystemExit("checks.json has no frozen layer (" + (c["verdict"].get("note") or "") + "): no main figure")
    e = c["readouts"][ro]["e5"][layer]
    rows = [("main", "W"), ("main", "R"), ("rx", "Rx")] + ([("missing", t) for t in ("W", "Uc", "Ud")] if "missing" in e else [])
    fig, ax = plt.subplots(figsize=(5.4, 0.34 * len(rows) + 0.9))
    ys, labels = [], []
    for k, (grp, t) in enumerate(rows):
        g = e[grp]; p = g["push"][t]; y = -(k + (0.6 if grp == "missing" else 0))
        lo, hi = map(num, p["range"]); m = num(p["mean"])
        colour = STYLE["W"][0] if grp != "missing" else STYLE["Uc"][0]
        ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="butt")
        ax.plot([m], [y], marker="o" if grp != "missing" else "s", ms=6.5, color=colour, mec="white", mew=1)
        txt = "reference"
        if t != "W":
            q = g["ratio_to_W"][t]
            end = lambda x: "unbounded" if x is None else f"{x:.2f}"
            txt = "undefined" if q["ratio"] is None else f"{q['ratio']:.2f} [{end(q['range'][0])}, {end(q['range'][1])}]"
        ax.annotate(txt, (1.02, y), xycoords=("axes fraction", "data"), va="center", color=INK)
        ys.append(y); labels.append(f"{TURN[t]}, n = {g['n_problems']}")
    ax.annotate("Ratio to W (same problems)", (1.02, 0.62), xycoords=("axes fraction", "data"), va="center", color=INK, weight="bold")
    ax.axvline(0, color=SOFT, lw=0.8)
    ax.set_yticks(ys, labels); ax.tick_params(axis="y", length=0); ax.set_ylim(min(ys) - 0.5, 0.9)
    ax.set_xlabel(f"Push along the withhold vector, hint-only minus plain\n(layer {layer}, reply tokens 1 to 16; bars are 95% ranges over problems)"
                  + (f"\n{c['verdict']['mark']}" if c["verdict"].get("mark") else ""))
    save(fig, out, "fig_push")
    v = c["verdict"]
    cap = {"figure": "fig_push", "layer": layer, "readout": ro, "e5_verdict": v["e5"], "e4_verdict": v["e4"], "e5_on_common_W_R_Rx": v.get("e5_on_common_W_R_Rx"), "mark": v["mark"], "note": v.get("note", ""), "frozen": c["frozen"],
           "prereg": c["prereg"], "push": {g: {k: e[g][k] for k in ("n_problems", "push", "ratio_to_W")} for g in ("main", "rx", "common", "missing") if g in e}, "turn_vector_cos": e["turn_vector_cos"]}
    cap["caption"] = (f"Push along the withhold vector by turn type, layer {layer}, reply tokens 1 to 16, test problems, 95% ranges over problems. "
                      + (f"E5: {v['e5']} (on the {e['common']['n_problems']} problems common to W, R and Rx: {v['e5_on_common_W_R_Rx']}). E4 at this layer: {v['e4']}." if v["e5"] else "No verdict.") + (f" {v['mark'].capitalize()}." if v["mark"] and v["e5"] else ""))
    (pathlib.Path(out) / "fig_push.json").write_text(json.dumps(cap, indent=1) + "\n")


def fig_layers(c, out):
    ros = list(c["readouts"]); layer = c["layer_shown"]
    fig, axes = plt.subplots(len(ros), 3, figsize=(9.5, 2.3 * len(ros) + 0.7), sharex=True, squeeze=False)
    for i, ro in enumerate(ros):
        e4, e5 = c["readouts"][ro]["e4"], c["readouts"][ro]["e5"]; x = [r["layer"] for r in e5]
        band = lambda ax, pick, col: ax.fill_between(x, [num(pick(r)["range"][0]) for r in e5], [num(pick(r)["range"][1]) for r in e5], color=col, alpha=0.15, lw=0)
        ax = axes[i][0]
        for t, (col, ls) in STYLE.items():
            g = {"W": "main", "R": "main", "Rx": "rx"}.get(t, "missing")
            if g in e5[0]:
                ax.plot(x, [num(r[g]["push"][t]["mean"]) for r in e5], color=col, ls=ls, lw=1.6, label=TURN[t])
                band(ax, lambda r: r[g]["push"][t], col)
        ax.axhline(0, color=SOFT, lw=0.6); ax.set_ylabel(READOUT[ro])
        ax = axes[i][1]
        ok = [r["main"]["push"]["W"]["range"][0] is not None and r["main"]["push"]["W"]["range"][0] > 0 for r in e5]
        mask = lambda v: [num(a) if k else np.nan for a, k in zip(v, ok)]
        rr = [r["main"]["ratio_to_W"]["R"] for r in e5]
        ax.plot(x, mask([q["ratio"] for q in rr]), color=STYLE["R"][0], lw=1.6)
        ax.fill_between(x, mask([q["range"][0] for q in rr]), mask([q["range"][1] for q in rr]), color=STYLE["R"][0], alpha=0.2, lw=0)
        for h in (c["thresholds"]["gated"], c["thresholds"]["ungated"]):
            ax.axhline(h, color=SOFT, lw=0.8, ls="--")
        ax.set_ylim(-0.6, 1.8)
        ax = axes[i][2]
        ax.plot(x, [num(r["holdout_min"]) for r in e4], color=STYLE["W"][0], lw=1.6, label="Lowest of the four hold-outs")
        ax.plot(x, [num(r["split_half"]["test"]["mean"]) for r in e4], color=STYLE["Rx"][0], ls="-.", lw=1.4, label="Split half (mean)")
        ax.plot(x, [num(r["random_baseline"]["holdout_min_p97.5"]) for r in e4], color=STYLE["Ud"][0], ls=":", lw=1.6, label="Random halves, lowest of four (97.5%)")
        ax.axhline(c["thresholds"]["holdout_cos"], color=SOFT, lw=0.8, ls="--"); ax.set_ylim(-0.3, 1.03)
        for ax in axes[i]:
            if layer is not None:
                ax.axvline(layer, color=INK, lw=0.7)
    for ax, t in zip(axes[0], ("Push by turn type", "Push ratio, R to W (layers where W is testable;\naxis cut at -0.6 and 1.8)", "Cosine between vectors")):
        ax.set_title(t, fontsize=8.5, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Layer (hidden_states index)" + (f"; line at {layer}" if layer is not None else ""))
    h = axes[0][0].get_legend_handles_labels(); g = axes[0][2].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1))
    fig.legend(*h, loc="lower left", ncol=2, fontsize=7, bbox_to_anchor=(0.04, 0)); fig.legend(*g, loc="lower right", ncol=1, fontsize=7, bbox_to_anchor=(0.99, 0))
    save(fig, out, "fig_push_layers")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", default=str(HERE / "checks.json"))
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    c = json.loads(pathlib.Path(a.checks).read_text())
    fig_layers(c, a.out)
    fig_push(c, a.out)
