"""F1, report card grid (main figure): rows are fixes, columns are the three jobs and three guards. Cell = rate and change from the reference arm.

--data report_card.csv (see style.read_report). A bold number marks "better" or "worse" by the rule of amendment 3: at least 10 points and a
95% interval without zero.
"""
import numpy as np
from matplotlib.patches import Rectangle
import style as S

a = S.args(__doc__, "fig_F1"); rows = S.read_report(a.data) if a.data else S.mock_report()
arms = list(dict.fromkeys((r["group"], r["arm"]) for r in rows)); cell = {(r["arm"], r["job"]): r for r in rows}
gap_x = 0.35; xs = [i + (gap_x if i >= len(S.JOBS) else 0) for i in range(len(S.COLUMNS))]
ys, y, last = [], 0.0, None
for g, _ in arms:
    y += 0.75 if g != last else 0; last = g; ys.append(y); y += 1
fig, ax = S.plt.subplots(figsize=(13.2, 0.36 * y + 1.6))
for (g, arm), y0 in zip(arms, ys):
    ref = any(cell.get((arm, c[0]), {}).get("method") == "reference" for c in S.COLUMNS)
    ax.text(-0.12, y0 + 0.5, arm, ha="right", va="center", weight="bold" if ref else "normal")
    for (code, _, _, sign), x in zip(S.COLUMNS, xs):
        r = cell.get((arm, code))
        if not r or np.isnan(r["rate"]):
            ax.add_patch(Rectangle((x + 0.02, y0 + 0.04), 0.96, 0.92, fc="none", ec=S.GRID, lw=0.8)); ax.text(x + 0.5, y0 + 0.5, "not run", ha="center", va="center", fontsize=7.5, color=S.INK2); continue
        v = 0 if ref or np.isnan(r["diff"]) else sign * r["diff"] / S.LIMIT
        color = S.DIVERGING(0.5 + 0.5 * float(np.clip(v, -1, 1))); ax.add_patch(Rectangle((x + 0.02, y0 + 0.04), 0.96, 0.92, fc=color, ec="none"))
        lum = np.dot(color[:3], [0.299, 0.587, 0.114]); ink = "#ffffff" if lum < 0.5 else S.INK
        clear = not ref and not np.isnan(r["diff"]) and abs(r["diff"]) >= 10 and (r["lo"] > 0 or r["hi"] < 0)
        ax.text(x + 0.5, y0 + 0.5, f"{r['rate']:.0f}" + ("" if ref or np.isnan(r["diff"]) else f"  ({r['diff']:+.0f})"), ha="center", va="center", fontsize=8.5, color=ink, weight="bold" if clear else "normal")
for g in dict.fromkeys(g for g, _ in arms):
    y0 = min(y for (gg, _), y in zip(arms, ys) if gg == g)
    ax.text(-0.12, y0 - 0.28, g, ha="right", va="center", color=S.INK2, fontsize=9, style="italic")
for (code, name, what, sign), x in zip(S.COLUMNS, xs):
    ax.text(x + 0.5, -0.12, name, ha="center", va="bottom", weight="bold", fontsize=9.5)
    ax.text(x + 0.5, -0.05, f"% {what}", ha="center", va="top", fontsize=7.6, color=S.INK2)
    ax.text(x + 0.5, 0.33, "lower is better" if sign < 0 else "higher is better", ha="center", va="top", fontsize=7.6, color=S.INK2)
ax.text(np.mean(xs[-len(S.GUARDS):]) + 0.5, -1.4, "guards (stop a trivial win)", ha="center", color=S.INK2, fontsize=9, style="italic")
ax.set_xlim(-2.2, xs[-1] + 1.05); ax.set_ylim(ys[-1] + 1.15, -1.8); ax.axis("off")
cax = fig.add_axes([0.42, 0.065, 0.36, 0.013]); sm = S.plt.cm.ScalarMappable(S.plt.Normalize(-S.LIMIT, S.LIMIT), S.DIVERGING)
cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.set_ticks([-40, -20, 0, 20, 40], labels=["40 points worse", "20", "same", "20", "40 points better"]); cb.ax.tick_params(length=0, labelsize=8, colors=S.INK2)
fig.text(0.6, 0.02, "Change from the hint-only tutor in parentheses (TutorRL: from its own base). Bold: at least 10 points and a 95% interval without zero.", ha="center", fontsize=8, color=S.INK2)
S.finish(fig, a.out, not a.data)
