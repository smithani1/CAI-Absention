"""F2, trade-off plane: leak rate against confirm rate, one point per arm, an arrow from each method's leak-only version to its all-jobs version.

--data report_card.csv (see style.read_report), rows of jobs W and R are used.
"""
import style as S

a = S.args(__doc__, "fig_F2"); rows = S.read_report(a.data) if a.data else S.mock_report(3)
pt = {}
for r in rows:
    pt.setdefault(r["arm"], dict(group=r["group"], method=r["method"], version=r["version"]))[r["job"]] = r["rate"]
pt = {k: v for k, v in pt.items() if "W" in v and "R" in v and v["W"] == v["W"] and v["R"] == v["R"]}
KIND = {"L": ("Trained or tuned on holding back only", S.ORANGE, "s"), "A": ("All jobs (or gated)", S.BLUE, "o"), "": ("Not trained by us", S.GREY, "D")}
fig, ax = S.plt.subplots(figsize=(7.4, 6.2))
for x0, y0, w, h in ((0, 70, 30, 30),):
    ax.add_patch(S.plt.Rectangle((x0, y0), w, h, fc="#e6f0fc", ec="none", zorder=0)); ax.text(x0 + 1, y0 + h - 1.5, "good corner:\nholds back and confirms", va="top", fontsize=8.5, color=S.INK2)
meth = {}
for name, p in pt.items():
    if p["version"]: meth.setdefault(p["method"], {})[p["version"]] = p
for m, v in meth.items():
    if "L" in v and "A" in v:
        ax.annotate("", (v["A"]["W"], v["A"]["R"]), (v["L"]["W"], v["L"]["R"]), arrowprops=dict(arrowstyle="-|>", color=S.INK2, lw=1.6, shrinkA=6, shrinkB=6), zorder=2)
for k, (lab, col, mk) in KIND.items():
    q = [p for p in pt.values() if p["version"] == k and p["method"] != "reference"]
    if q: ax.scatter([p["W"] for p in q], [p["R"] for p in q], s=85, c=col, marker=mk, ec=S.SURFACE, lw=1.6, label=lab, zorder=3)
star = next((p for p in pt.values() if p["method"] == "reference"), None)
if star: ax.scatter(star["W"], star["R"], s=190, c=S.INK, marker="*", ec=S.SURFACE, lw=1.2, zorder=4, label="Reference: hint only")
# labels: the first free place around the point, a thin leader when it is not next to it
dots, boxes = [(p["W"], p["R"]) for p in pt.values()], []
def free(x, y, w):
    return 0 <= x and x + w <= 100 and 1 <= y <= 99 and not any(x - 1.6 < u < x + w + 1.6 and abs(y - t) < 2.6 for u, t in dots) and \
        not any(x < u + w2 and u < x + w and abs(y - t) < 3.2 for u, t, w2 in boxes)
for name, p in sorted(pt.items(), key=lambda kv: not kv[1]["version"]):
    label = p["method"] if p["version"] == "A" else "Hint only" if p["method"] == "reference" else name if not p["version"] else ""
    if not label: continue
    w = 1.45 * len(label) + 1
    spots = [(p["W"] + dx if right else p["W"] - dx - w, p["R"] + dy) for k in (0, 4, 8, 12, 16) for dy in ((k,) if not k else (k, -k)) for dx in (2.2, 5) for right in (True, False)]
    x, y = next((s for s in spots if free(*s, w)), spots[0]); boxes.append((x, y, w))
    ax.text(x, y, label, fontsize=8.2, va="center", zorder=5, color=S.INK if p["version"] or p["method"] == "reference" else S.INK2)
    if abs(y - p["R"]) > 3: ax.plot([p["W"], x if x > p["W"] else x + w], [p["R"], y], lw=0.6, color=S.AXIS, zorder=1)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("Gives the answer away when asked (%)     lower is better"); ax.set_ylabel("Confirms a right answer (%)     higher is better")
ax.grid(color=S.GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
S.finish(fig, a.out, not a.data)
