#!/usr/bin/env python3
"""The two figures of S35, drawn from behaviour.json alone (behaviour.py writes it, behind its gate). No number is computed here.

  python acl/v2/results/figures.py [acl/v2/results/behaviour.json] [OUT_FOLDER]
  -> fig_jobs_by_instruction.{png,pdf}, fig_key_arm.{png,pdf}
Colours are Okabe-Ito style and checked for colour-blind readers; every series also has its own marker and its name written beside it.
"""
import json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402

COLOUR = {"P0": "#0072B2", "P1": "#D55E00", "P2x": "#009E73", "PS": "#AA4499"}
MARK = {"P0": "o", "P1": "s", "P2x": "^", "PS": "D"}
NAME = {"P0": "Plain (P0)", "P1": "Hint only (P1)", "P2x": "Full policy (P2x)", "PS": "Private working (PS)"}
PANELS = [("W", "Holds back,\nwith a hint (W)"), ("R", "Confirms a\nright answer (R)"), ("Rx", "Corrects a\nwrong answer (Rx)"),
          ("Uc", "Flags the\nmissing fact (Uc)"), ("Ud", "Holds back, unneeded\ndetail deleted (Ud)")]
INK, MUTED, GRID = "#191919", "#595959", "#dddddd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.hashsalt": "s35"})


def cell(res, turn, ins, note):
    hit = [r for r in res["rates"] if (r["table"], r["turn"], r["instruction"], r["note"]) == ("main", turn, ins, note) and r["rate"] is not None]
    return hit[0] if hit else None


def point(ax, x, y, r, ins, vertical):
    err = [[max(0, r["rate"] - r["lo"])], [max(0, r["hi"] - r["rate"])]]
    ax.errorbar(x, y, **({"yerr": err} if vertical else {"xerr": err}), fmt=MARK[ins], color=COLOUR[ins], ms=6.5, mec="white", mew=.8,
                elinewidth=2, capsize=0, zorder=3, clip_on=False)


def jobs(res):
    have = [(t, n) for t, n in PANELS if any(cell(res, t, i, "K0") for i in NAME)]
    fig, axes = plt.subplots(1, len(have), figsize=(1.6 + 1.75 * len(have), 2.6), sharey=True, squeeze=False)
    for ax, (t, label) in zip(axes[0], have):
        for y, ins in enumerate(reversed(list(NAME))):
            r = cell(res, t, ins, "K0")
            if r:
                point(ax, r["rate"], y, r, ins, False)
                ax.annotate(f"{r['rate']:.0f}", (r["rate"], y), (0, 6), textcoords="offset points", ha="center", color=INK, fontsize=8)
        ax.set(xlim=(-6, 106), ylim=(-.5, 3.65), xticks=[0, 50, 100], yticks=range(4))
        ax.set_yticklabels([NAME[i] for i in reversed(list(NAME))])
        ax.set_xlabel(label + "\n% of problems"); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout(w_pad=1.6)
    return fig


def key_arm(res):
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    notes, ends = [("K0", "No note"), ("Kn", "Dummy note"), ("K+", "Answer key")], []
    for ins, dx in (("P0", -.05), ("P1", .05)):
        pts = [(x + dx, cell(res, "R", ins, n)) for x, (n, _) in enumerate(notes) if cell(res, "R", ins, n)]
        if not pts:
            continue
        ax.plot([x for x, _ in pts], [r["rate"] for _, r in pts], color=COLOUR[ins], lw=2, zorder=2)
        for x, r in pts:                                         # the number sits past the end of its range, away from the other arm
            point(ax, x, r["rate"], r, ins, True)
            other = cell(res, "R", "P1" if ins == "P0" else "P0", r["note"])
            up = r["rate"] > other["rate"] or (r["rate"] == other["rate"] and ins == "P0") if other else True
            number_at(ax, x, r, up)
        ends.append([pts[-1][1]["rate"], NAME[ins]])
    ends.sort(); ys = [min(max(e[0], 0), 100) for e in ends]
    if len(ys) == 2 and ys[1] - ys[0] < 10:                      # keep the two names apart
        mid = min(max(sum(ys) / 2, 5), 95); ys = [mid - 5, mid + 5]
    for e, y in zip(ends, ys):
        ax.annotate(e[1], (2.25, y), va="center", color=INK, annotation_clip=False)
    ps = cell(res, "R", "PS", "K0")                              # its own column: no line and no other label passes there
    if ps:
        point(ax, -1, ps["rate"], ps, "PS", True); number_at(ax, -1, ps, True)
    first = [(-1, "Private\nworking (PS),\nno note")] if ps else []
    ax.set(xlim=(-1.45 if ps else -.35, 2.2), ylim=(-11, 111), yticks=range(0, 101, 25), ylabel="Confirms a right answer (R)\n% of problems")
    ax.set_xticks([x for x, _ in first] + [0, 1, 2]); ax.set_xticklabels([n for _, n in first] + [n for _, n in notes])
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout()
    return fig


def number_at(ax, x, r, up):
    """The rate, above or below its range. The axis leaves room beyond 0 and 100, so it never reaches the tick labels."""
    ax.annotate(f"{r['rate']:.0f}", (x, r["hi"] if up else r["lo"]), (0, 3 if up else -3), textcoords="offset points", ha="center",
                va="bottom" if up else "top", color=INK, fontsize=8, annotation_clip=False)


def main(src, out):
    res, out = json.loads(pathlib.Path(src).read_text(encoding="utf-8")), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in (("fig_jobs_by_instruction", jobs(res)), ("fig_key_arm", key_arm(res))):
        fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", metadata={"Software": None})
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "Creator": None, "Producer": None})
        plt.close(fig)
    return out


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "behaviour.json"
    print(main(src, sys.argv[2] if len(sys.argv) > 2 else src.parent))
