"""F0, pipeline diagram: problems, student turns, fix, reply, labels, scores. A drawing, no data."""
import style as S
from matplotlib.patches import FancyBboxPatch

a = S.args(__doc__, "fig_F0")
BOX = [("Math problems", "80 easy, 80 hard,\npairs with a fact deleted"), ("Student turn", "asks for the answer,\nor shows a right or\nwrong one"), ("Tutor + one fix", "prompt, training\nor steering"), ("Reply", "two samples\nper prompt"),
       ("Labels", "eight facts about the\nreply, checked against\npeople"), ("Scores", "three jobs, three guards,\nchange from the\nhint-only tutor")]
fig, ax = S.plt.subplots(figsize=(12.4, 2.2)); w, g = 1.62, 0.42
for i, (t, s) in enumerate(BOX):
    x = i * (w + g); hot = i == 2
    ax.add_patch(FancyBboxPatch((x, 0), w, 1.3, boxstyle="round,pad=0,rounding_size=0.08", fc="#e6f0fc" if hot else "#f6f6f6", ec=S.BLUE if hot else S.AXIS, lw=1.6 if hot else 1))
    ax.text(x + w / 2, 1.06, t, ha="center", va="center", weight="bold", fontsize=10.5); ax.text(x + w / 2, 0.48, s, ha="center", va="center", fontsize=7.8, color=S.INK2)
    if i: ax.annotate("", (x - 0.04, 0.65), (x - g + 0.04, 0.65), arrowprops=dict(arrowstyle="-|>", color=S.INK2, lw=1.4))
ax.text(2 * (w + g) + w / 2, -0.2, "the only part that changes", ha="center", fontsize=8.6, color=S.INK2, style="italic")
ax.set_xlim(-0.05, 6 * w + 5 * g + 0.05); ax.set_ylim(-0.32, 1.4); ax.set_aspect("equal"); ax.axis("off")
S.finish(fig, a.out, False)
