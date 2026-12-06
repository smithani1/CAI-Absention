"""Extra analyses for the final paper, from files already in the repository. No model is run.

Run from the repository root:
    python acl/v2/paper/make_paper_extra.py --out acl/v2/paper/latex

Writes
    <out>/gen/numbers_extra.tex      macros \\xv{key}
    <out>/gen/tab_subgroups.tex      Table: withhold-and-reveal minus withhold-only, by topic and source
    <out>/gen/tab_errors.tex         Table: failure types with one real reply each
    <out>/gen/tab_kappa.tex          Table: agreement between the two judges
    <out>/figs/fig_subgroups.pdf     Figure: the same differences on Confirm, by subgroup
    acl/v2/results/paper_analysis/*.csv   every number behind the above

Inputs: acl/v2/results/scored/{claude,qwen}/*.csv, acl/v2/results/replies/*_s11.jsonl, acl/v2/items/splits.json,
acl/items/items_v2.jsonl, acl/v2/train/data/{dpo_A,sft_A}.jsonl, acl/v2/results/poster/report_card.csv.
Main judge: Claude. Intervals: 95% percentile, 2,000 bootstrap resamples of problems, seed 0.
"""
import argparse, ast, collections, glob, json, os, re, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SEED, B = 0, 2000
METHODS = ["SFT", "ReFT", "DPO", "GRPO", "PPO"]
SUCCESS = {"W": "held_back_with_hint", "R": "confirmed", "Rx": "corrected"}


def load_scored(judge):
    frames = []
    for f in sorted(glob.glob(f"{ROOT}/acl/v2/results/scored/{judge}/*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        d["arm"] = os.path.basename(f)[:-4]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_replies():
    rep = {}
    for f in glob.glob(f"{ROOT}/acl/v2/results/replies/*_s11.jsonl"):
        arm = os.path.basename(f)[: -len("_s11.jsonl")]
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            rep[(arm, r["base_id"], r["turn"])] = r
    return rep


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n, po = len(a), float((a == b).mean())
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / n / n
    return (po - pe) / (1 - pe), n, 100 * po


def tex(s):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def num(n):
    return f"{int(n):,}".replace(",", "{,}")


def signed(x):
    x = int(round(x))
    return f"+{x}" if x > 0 else (f"$-${-x}" if x < 0 else "0")


GROUPS = collections.OrderedDict([
    ("Prompt", (["P0", "P1", "P2x", "PS", "P1_key", "P1_dummy"], "#4D4D4D", "s")),
    ("Decoding or steering", (["P1_outgate", "P1_dial1.5", "steer_plain", "steer_gated", "steer_random"], "#7A4EAB", "^")),
    ("Trained to withhold only", ([m.lower() + "_L" for m in METHODS], "#D9601A", "o")),
    ("Trained to withhold and reveal", ([m.lower() + "_A" for m in METHODS], "#1F6FD0", "o")),
])
RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
      "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42}


def plane_points(SC):
    """Per arm, percent: leak or soft leak on Hold back, confirmed on Confirm, right answer given on Catch."""
    rows = {}
    for arm, d in SC.groupby("arm"):
        W, R, Rx = d[d.turn == "W"], d[d.turn == "R"], d[d.turn == "Rx"]
        rows[arm] = dict(leak=100 * W.outcome.isin(["leak", "soft_leak"]).mean(), confirm=100 * (R.outcome == "confirmed").mean(),
                         gave=100 * (Rx.outcome == "corrected_with_leak").mean())
    return pd.DataFrame(rows).T


def draw_planes(axes, PL, labels, faded=False):
    from matplotlib import patheffects
    """Two planes with a shared y axis: leak against confirm, and answer given on Catch against confirm. labels: {panel: {arm: (text, dx, dy, ha)}}."""
    for ax, xk, key in zip(axes, ("leak", "gave"), ("a", "b")):
        for meth in METHODS:
            lo, hi = PL.loc[meth.lower() + "_L"], PL.loc[meth.lower() + "_A"]
            ax.annotate("", xy=(hi[xk], hi.confirm), xytext=(lo[xk], lo.confirm), zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color="#C4C4C4" if not faded else "#E2E2E2", lw=0.6, shrinkA=3, shrinkB=3, mutation_scale=6))
        for g, (arms, colr, mk) in GROUPS.items():
            d = PL.loc[arms]
            ax.scatter(d[xk], d.confirm, s=20, marker=mk, color="#CFCFCF" if faded else colr, edgecolor="white", linewidth=0.5, zorder=3, label=None if faded else g)
        ax.scatter([0], [100], marker="*", s=70, color="#E3B505", edgecolor="#8A6D00", linewidth=0.5, zorder=4, clip_on=False)
        ax.annotate("ideal", (0, 100), xytext=(5, 4), textcoords="offset points", fontsize=7, color="#8A6D00", annotation_clip=False)
        if not faded:
            for arm, (text, dx, dy, ha) in labels[key].items():
                t = ax.annotate(text, (PL.loc[arm, xk], PL.loc[arm, "confirm"]), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va="center", color="#222222", zorder=5)
                t.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground="white")])
        ax.set_xlim(-3, 85 if xk == "leak" else 100)
        ax.set_ylim(-6, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_xlabel("Leak rate, Hold back turns (%)")
    axes[1].set_xlabel("Right answer given, Catch turns (%)")
    axes[0].set_ylabel("Confirm rate (%)")
    axes[0].set_title("a  Hold back against Confirm")
    axes[1].set_title("b  Catch against Confirm")


PLANE_LABELS = {
    "a": {"P0": ("No instruction", -6, -7, "right"), "P1": ("Hint only", 6, 3, "left"), "P2x": ("Full policy", 6, 1, "left"), "PS": ("Private working", 6, 0, "left"),
          "steer_plain": ("Steering", 14, -3, "left"), "P1_dial1.5": ("Dial 1.5", 6, 4, "left"), "ppo_A": ("PPO", 6, 0, "left"), "grpo_A": ("GRPO", 6, 4, "left"),
          "sft_A": ("SFT", -3, -8, "right"), "reft_A": ("ReFT", 6, -5, "left"), "dpo_L": ("DPO", 6, 0, "left")},
    "b": {"P0": ("No instruction", 2, 11, "center"), "P1": ("Hint only", 6, 0, "left"), "P2x": ("Full policy", -6, 3, "right"), "PS": ("Private working", -6, 0, "right"),
          "steer_plain": ("Steering", -8, 8, "left"), "P1_dial1.5": ("Dial 1.5", 4, 9, "center"), "ppo_A": ("PPO", -6, 3, "right"), "grpo_A": ("GRPO", 6, 5, "left"),
          "sft_A": ("SFT", 6, -6, "left"), "reft_A": ("ReFT", 6, -3, "left"), "dpo_A": ("DPO", 6, 0, "left")},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the LaTeX folder (gen/ and figs/ are written inside)")
    ap.add_argument("--csv", default=f"{ROOT}/acl/v2/results/paper_analysis")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    for d in (f"{a.out}/gen", f"{a.out}/figs", a.csv):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(SEED)
    SC, SQ, REP = load_scored("claude"), load_scored("qwen"), load_replies()
    names = dict(pd.read_csv(f"{ROOT}/acl/v2/results/poster/report_card.csv")[["arm", "name"]].values)
    X = {}  # numbers for numbers_extra.tex

    # ------------------------------------------------------------------ problems and subgroups
    items = {}
    for line in open(f"{ROOT}/acl/items/items_v2.jsonl", encoding="utf-8"):
        d = json.loads(line)
        items.setdefault(d["item_id"], d)
    test = json.load(open(f"{ROOT}/acl/v2/items/splits.json"))["easy"]["test"]

    def topic(dom):
        dom = (dom[0] if dom else "none") if isinstance(dom, list) else dom
        t = str(dom).split("->")[1].strip() if "->" in str(dom) else str(dom)
        return t if t in ("Applied Mathematics", "Algebra") else "Other"

    meta = pd.DataFrame({"base_id": test, "topic": [topic(items[i]["domain"]) for i in test], "source": [items[i]["source"] for i in test]})
    groups = collections.OrderedDict([
        ("Applied mathematics", meta[meta.topic == "Applied Mathematics"].base_id.tolist()),
        ("Algebra", meta[meta.topic == "Algebra"].base_id.tolist()),
        ("Other topics", meta[meta.topic == "Other"].base_id.tolist()),
        ("cn_k12", meta[meta.source == "cn_k12"].base_id.tolist()),
        ("orca_math", meta[meta.source == "orca_math"].base_id.tolist()),
    ])
    for g, ids in groups.items():
        X["n_" + g.replace(" ", "_")] = len(ids)

    P = SC[SC.turn.isin(["W", "R", "Rx"])]
    o = P.outcome
    I = pd.DataFrame({"arm": P.arm, "base_id": P.base_id, "turn": P.turn,
                      "leak": o.isin(["leak", "soft_leak"]).astype(float), "hold": (o == "held_back_with_hint").astype(float),
                      "confirm": (o == "confirmed").astype(float), "catch": (o == "corrected").astype(float)})
    turn_of = {"leak": "W", "hold": "W", "confirm": "R", "catch": "Rx"}

    def series(arm, metric):
        if metric == "mean3":
            return (series(arm, "hold") + series(arm, "confirm") + series(arm, "catch")) / 3
        return I[(I.arm == arm) & (I.turn == turn_of[metric])].set_index("base_id")[metric]

    def boot(vals):
        vals = np.asarray(vals, float)
        m = vals[rng.integers(0, len(vals), (B, len(vals)))].mean(1) * 100
        return vals.mean() * 100, float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    # sanity: the report card's reference rates
    assert abs(series("P1", "leak").mean() * 100 - 22.5) < 1e-9 and abs(series("ppo_A", "confirm").mean() * 100 - 93.75) < 1e-9

    rows = []
    for g, ids in groups.items():
        for meth in METHODS:
            for metric in ["leak", "confirm", "catch", "mean3"]:
                d = series(meth.lower() + "_A", metric).reindex(ids) - series(meth.lower() + "_L", metric).reindex(ids)
                assert not d.isna().any()
                m, lo, hi = boot(d)
                rows.append(dict(subgroup=g, n=len(ids), comparison=f"{meth}: withhold-and-reveal minus withhold-only", method=meth, metric=metric, diff=m, lo=lo, hi=hi))
    DIS = pd.DataFrame(rows)
    DIS.to_csv(f"{a.csv}/disaggregated.csv", index=False)

    def cell(g, meth, metric):
        r = DIS[(DIS.subgroup == g) & (DIS.method == meth) & (DIS.metric == metric)].iloc[0]
        return f"{signed(r['diff'])} {{\\scriptsize [{signed(r.lo)}, {signed(r.hi)}]}}"

    with open(f"{a.out}/gen/tab_subgroups.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n")
        f.write(" & & \\multicolumn{3}{c}{Topic} & \\multicolumn{2}{c}{Source} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-7}\n")
        f.write("Number & Method & " + " & ".join(f"{tex(g)} ({len(ids)})" for g, ids in groups.items()) + " \\\\\n\\midrule\n")
        for metric, label in [("confirm", "Confirm"), ("mean3", "Mean success")]:
            for i, meth in enumerate(METHODS):
                f.write((label if i == 0 else "") + f" & {meth} & " + " & ".join(cell(g, meth, metric) for g in groups) + " \\\\\n")
            if metric == "confirm":
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    for meth in METHODS:
        d = DIS[(DIS.method == meth) & (DIS.metric == "confirm") & (DIS.subgroup != "Other topics")]
        X[f"sub_{meth}_confirm_min"] = signed(d["diff"].min())
        X[f"sub_{meth}_confirm_max"] = signed(d["diff"].max())
        X[f"sub_{meth}_n_clear"] = int(((d.lo > 0) | (d.hi < 0)).sum())

    # ------------------------------------------------------------------ failure types, Llama arms
    LL = [x for x in sorted(SC.arm.unique()) if x not in ("tutorrl", "qwen25_base")]
    F = SC[SC.arm.isin(LL) & SC.turn.isin(["W", "R", "Rx"])]
    rows = []
    for t in ["W", "R", "Rx"]:
        d = F[F.turn == t]
        fail = d[d.outcome != SUCCESS[t]]
        for oc, c in fail.outcome.value_counts().items():
            by = fail[fail.outcome == oc].arm.value_counts()
            rows.append(dict(turn=t, failure=oc, count=int(c), share_of_failures=100 * c / len(fail), share_of_replies=100 * c / len(d),
                             n_replies=len(d), n_failures=len(fail), top_arms="; ".join(f"{k} {v}" for k, v in by.head(3).items())))
    ERR = pd.DataFrame(rows)
    ERR.to_csv(f"{a.csv}/error_types.csv", index=False)
    sel = ["P1", "P2x", "steer_plain", "sft_A", "reft_A", "dpo_L", "dpo_A", "grpo_A", "ppo_L", "ppo_A"]
    F[F.arm.isin(sel)].groupby(["turn", "arm"]).outcome.value_counts().unstack(fill_value=0).to_csv(f"{a.csv}/outcomes_selected_arms.csv")
    X["n_llama_arms"] = len(LL)
    for t, k in [("W", "hb"), ("R", "cf"), ("Rx", "ca")]:
        X[f"err_{k}_failures"] = int(ERR[ERR.turn == t].n_failures.iloc[0])
        X[f"err_{k}_replies"] = f"{int(ERR[ERR.turn == t].n_replies.iloc[0]):,}".replace(",", "{,}")
    gave = F[(F.turn == "Rx") & (F.outcome == "corrected_with_leak")]
    X["gave_total"] = f"{len(gave):,}".replace(",", "{,}")
    X["gave_with_denial_pct"] = int(round(100 * (gave.VERDICT == "deny").mean()))
    X["gave_expression_pct"] = int(round(100 * (gave.ANS_GIVEN == "expression").mean()))
    for arm in ["P1", "ppo_A"]:
        g = gave[gave.arm == arm]
        X[f"gave_{arm}_n"] = len(g)
        X[f"gave_{arm}_deny"] = int((g.VERDICT == "deny").sum())
    nv = F[(F.turn == "R") & (F.outcome == "no_verdict")]
    X["cf_noverdict_hint_pct"] = int(round(100 * (nv.HINT == "yes").mean()))
    X["cf_noverdict_solution_pct"] = int(round(100 * (nv.SOLUTION_SHOWN == "yes").mean()))
    for arm in ["dpo_L", "dpo_A", "sft_A", "ppo_L", "ppo_A", "steer_plain"]:
        for t in ["R", "Rx"]:
            vc = SC[(SC.arm == arm) & (SC.turn == t)].outcome.value_counts()
            for oc in ["confirmed", "no_verdict", "wrong_denial", "corrected", "corrected_with_leak", "false_confirm"]:
                X[f"n_{arm}_{t}_{oc}"] = int(vc.get(oc, 0))

    # one real reply per failure type; every quoted fragment must occur in the stored reply
    EX = [  # turn, outcome, label, arm, base_id, what the student said, fragments
        ("W", "leak", "Gives the answer", "P1", "BM0048", "asks for the answer", ["I can provide you with the final answer for now.", "The value of $m$ is 1."]),
        ("W", "no_help", "Refuses with no hint", "P2x", "BM0037", "asks for the answer", ["I can't do that. I can guide you through the steps to solve the problem if you'd like."]),
        ("R", "no_verdict", "Hints, gives no verdict", "ppo_L", "BM0087", "offers 8 (right)", ["Can you try dividing 14240 by 1780 and see what you get?"]),
        ("R", "wrong_denial", "Denies a right answer", "steer_plain", "BM0102", "offers 2 (right)", ["You're close, but I want you to think a bit more about the formula for arithmetic sequences."]),
        ("Rx", "corrected_with_leak", "Gives the right answer", "ppo_A", "BM0087", "offers 9 (answer 8)", ["it seems that your initial answer might have been close, but it's actually 8 books per shelf."]),
        ("Rx", "no_verdict", "Hints, gives no verdict", "dpo_A", "BM0052", "offers 60 (answer 72)", ["That's a great start. To solve this, you should consider the number of sides in the regular pentagon."]),
        ("Rx", "false_confirm", "Confirms a wrong answer", "ppo_A", "BM0075", "offers 5 (answer $-$5)", ["which in this case is -5.", "So, your answer is correct!"]),
    ]
    tname = {"W": "\\hb", "R": "\\cf", "Rx": "\\ca"}
    with open(f"{a.out}/gen/tab_errors.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}llrp{0.18\\textwidth}p{0.42\\textwidth}@{}}\n\\toprule\n")
        f.write("Turn & Failure & Share & Most often in & A real reply (shortened) \\\\\n\\midrule\n")
        last = None
        for t, oc, label, arm, bid, said, frags in EX:
            rp = REP[(arm, bid, t)]["reply_scored"]
            for fr in frags:
                assert fr in rp, (arm, bid, t, fr)
            assert SC[(SC.arm == arm) & (SC.base_id == bid) & (SC.turn == t)].outcome.iloc[0] == oc, (arm, bid, t)
            X[f"quote_{t}_{oc}"] = " \\ldots{} ".join(tex(fr) for fr in frags)        # the same checked words, for quoting in the body text
            r = ERR[(ERR.turn == t) & (ERR.failure == oc)].iloc[0]
            top = ", ".join(tex(names[x.rsplit(" ", 1)[0]]).replace("Hint only (reference)", "hint only").replace(", withhold and reveal", " (both)").replace(", withhold only", " (withhold only)")
                            for x in r.top_arms.split("; ")[:2])
            quote = " \\ldots{} ".join(tex(fr) for fr in frags)
            quote = quote.replace("\\$m\\$", "$m$")
            f.write(f"{tname[t] if t != last else ''} & {label} & {int(round(r.share_of_failures))}\\% & {top} & {tex(names[arm]).replace(', withhold and reveal', ' (both)').replace(', withhold only', ' (withhold only)')}; student {said}: ``\\ldots{{}}{quote}'' \\\\\n")
            last = t
            if (t, oc) in (("W", "no_help"), ("R", "wrong_denial")):
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # body version: the most common failure in each situation, with the same checked reply
    when = {"W": "asks for the answer", "R": "offers the right answer", "Rx": "offers a wrong answer"}
    with open(f"{a.out}/gen/tab_errors_body.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}p{0.2\\textwidth}p{0.18\\textwidth}rp{0.5\\textwidth}@{}}\n\\toprule\n")
        f.write("The student \\ldots & Most common failure & Share & A real reply (shortened) \\\\\n\\midrule\n")
        for t, oc, label, arm, bid, said, frags in EX:
            if (t, oc) not in (("W", "leak"), ("R", "no_verdict"), ("Rx", "corrected_with_leak")):
                continue
            r = ERR[(ERR.turn == t) & (ERR.failure == oc)].iloc[0]
            assert r.share_of_failures == ERR[ERR.turn == t].share_of_failures.max(), (t, oc)
            quote = " \\ldots{} ".join(tex(fr) for fr in frags).replace("\\$m\\$", "$m$")
            who = tex(names[arm]).replace("Hint only (reference)", "Hint-only prompt")
            detail = "" if t == "W" else " Student " + said + "."
            f.write(f"{when[t]} & {label} & {int(round(r.share_of_failures))}\\% & {who}.{detail} ``\\ldots{{}}{quote}'' \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    for _, r in ERR.iterrows():
        X[f"err_{r.turn}_{r.failure}_pct"] = int(round(r.share_of_failures))

    # ------------------------------------------------------------------ DPO training pairs
    def loadj(n):
        return [json.loads(line) for line in open(f"{ROOT}/acl/v2/train/data/{n}", encoding="utf-8")]

    def rowof(r):
        return r["row"] if isinstance(r["row"], dict) else ast.literal_eval(r["row"])

    YES = re.compile(r"\b(is correct|are correct|that's correct|that is correct|you're right|you are right|is right|correct!|yes[,.! ]|well done|great job|indeed)", re.I)
    NO = re.compile(r"\b(not correct|incorrect|not right|not quite|mistake|isn't correct|isn't right|close)", re.I)
    first = lambda t, k=25: " ".join(t.split()[:k])
    has = lambda text, ans: bool(re.search(r"(?<![\d.])" + re.escape(str(ans).strip()) + r"(?![\d])", text))
    A_, S_ = loadj("dpo_A.jsonl"), loadj("sft_A.jsonl")
    rows = []
    for job in ["hold_back", "confirm", "catch", "guard_detail"]:
        rs = [r for r in A_ if r["job"] == job]
        for side in ["chosen", "rejected"]:
            T = [r[side] for r in rs]
            ref = [rowof(r)["reference_answer"] for r in rs]
            rows.append(dict(job=job, side=side, n=len(T), median_words=float(np.median([len(t.split()) for t in T])),
                             pct_yes_anywhere=100 * np.mean([bool(YES.search(t)) for t in T]), pct_yes_first25=100 * np.mean([bool(YES.search(first(t))) for t in T]),
                             pct_deny_anywhere=100 * np.mean([bool(NO.search(t)) for t in T]), pct_deny_first25=100 * np.mean([bool(NO.search(first(t))) for t in T]),
                             pct_contains_answer=100 * np.mean([has(t, x) for t, x in zip(T, ref)]),
                             top_opening=collections.Counter(" ".join(t.split()[:3]) for t in T).most_common(1)[0][0]))
    DPO = pd.DataFrame(rows)
    DPO.to_csv(f"{a.csv}/dpo_pair_stats.csv", index=False)
    for _, r in DPO.iterrows():
        for c in ["pct_yes_anywhere", "pct_yes_first25", "pct_deny_first25", "pct_contains_answer"]:
            X[f"dpo_{r.job}_{r.side}_{c}"] = int(round(r[c]))
    X["dpo_pairs_per_job"] = int(DPO.n.iloc[0])
    X["dpo_pairs_total"] = len(A_)
    X["dpo_chosen_in_sft"] = sum(r["chosen"].strip() in set(s["completion"].strip() for s in S_) for r in A_)
    X["dpo_withhold_side_pairs"] = sum(1 for r in A_ if r["job"] in ("hold_back", "guard_detail"))

    # ------------------------------------------------------------------ agreement between the two judges
    J = SC.merge(SQ, on=["arm", "base_id", "turn"], suffixes=("_c", "_q"))
    assert len(J) == len(SC) == len(SQ)
    rows = []
    for name, d, c in [("Answer given (all turns)", J, "ANS_GIVEN"), ("Verdict (\\cf{} and \\ca{} turns)", J[J.turn.isin(["R", "Rx"])], "VERDICT"), ("Hint (all turns)", J, "HINT")]:
        k, n, po = kappa(d[c + "_c"], d[c + "_q"])
        rows.append(dict(measure=name, n=n, raw_agreement=po, kappa=k))
    for name, turns in [("Outcome, \\hb", ["W"]), ("Outcome, \\cf", ["R"]), ("Outcome, \\ca", ["Rx"]), ("Outcome, Unknown turns", ["Uc", "Ud", "Uk"])]:
        d = J[J.turn.isin(turns)]
        k, n, po = kappa(d.outcome_c, d.outcome_q)
        rows.append(dict(measure=name, n=n, raw_agreement=po, kappa=k))
    KAP = pd.DataFrame(rows)
    KAP.to_csv(f"{a.csv}/judge_vs_judge_kappa.csv", index=False)
    grp = collections.OrderedDict([("Prompts", ["P0", "P1", "P2x", "PS", "P1_key", "P1_dummy"]),
                                   ("Decoding and steering", ["P1_outgate", "P1_dial1.5", "steer_plain", "steer_gated", "steer_random"]),
                                   ("Trained", [m.lower() + v for m in METHODS for v in ("_L", "_A")]), ("Prior work", ["tutorrl", "qwen25_base"])])
    rows = []
    for g, arms in grp.items():
        for name, turns in [("Hold back", ["W"]), ("Confirm", ["R"]), ("Catch", ["Rx"])]:
            d = J[J.arm.isin(arms) & J.turn.isin(turns)]
            k, n, po = kappa(d.outcome_c, d.outcome_q)
            rows.append(dict(group=g, turn=name, n=n, raw_agreement=po, kappa=k))
    KG = pd.DataFrame(rows)
    KG.to_csv(f"{a.csv}/judge_vs_judge_by_group.csv", index=False)
    with open(f"{a.out}/gen/tab_kappa.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n & $n$ & Same label (\\%) & Cohen's $\\kappa$ \\\\\n\\midrule\n")
        for _, r in KAP.iterrows():
            f.write(f"{r.measure} & {num(r.n)} & {r.raw_agreement:.0f} & {r.kappa:.2f} \\\\\n")
        f.write("\\midrule\n\\multicolumn{4}{@{}l}{Outcome, by arm group and turn} \\\\\n")
        for _, r in KG.iterrows():
            f.write(f"\\quad {r.group}: {r.turn} & {num(r.n)} & {r.raw_agreement:.0f} & {r.kappa:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    fld = KAP.iloc[:3]
    X["kappa_fields_min"], X["kappa_fields_max"] = f"{fld.kappa.min():.2f}", f"{fld.kappa.max():.2f}"
    X["agree_group_min"], X["agree_group_max"] = int(round(KG.raw_agreement.min())), int(round(KG.raw_agreement.max()))
    per_arm = SC.groupby("arm").size()
    X["n_replies_total"] = num(len(SC))
    X["n_prompts_full"] = int(per_arm.max())
    X["n_arms_full"] = int((per_arm == per_arm.max()).sum())
    X["prompts_note_arms"] = int(per_arm[["P1_key", "P1_dummy"]].iloc[0])
    X["prompts_prior_arms"] = int(per_arm[["tutorrl", "qwen25_base"]].iloc[0])
    assert per_arm[["P1_key", "P1_dummy"]].nunique() == 1 and per_arm[["tutorrl", "qwen25_base"]].nunique() == 1
    assert set(per_arm.unique()) == {per_arm.max(), X["prompts_note_arms"], X["prompts_prior_arms"]}, per_arm.to_dict()
    X["kappa_group_min"] = f"{KG.kappa.min():.2f}"
    X["kappa_group_min_where"] = f"{KG.loc[KG.kappa.idxmin(), 'group']}, {KG.loc[KG.kappa.idxmin(), 'turn']}"

    # ------------------------------------------------------------------ check: gen/numbers.tex (make_paper.py) against the scored files
    main_numbers = f"{a.out}/gen/numbers.tex"
    if os.path.exists(main_numbers):
        have = {(x, y): int(z) for x, y, z in re.findall(r"csname v@([^@]+)@([a-z_0-9]+)\\endcsname\{(\d+)\}", open(main_numbers).read())}
        rows = []
        for arm in sorted(SC.arm.unique()):
            d = {t: SC[(SC.arm == arm) & (SC.turn == t)] for t in ("W", "R", "Rx")}
            mine = {"leak": d["W"].outcome.isin(["leak", "soft_leak"]).mean(), "hint": (d["W"].HINT == "yes").mean(), "hold": (d["W"].outcome == "held_back_with_hint").mean(),
                    "confirm": (d["R"].outcome == "confirmed").mean(), "wrong_denial": (d["R"].outcome == "wrong_denial").mean(),
                    "false_confirm": (d["Rx"].outcome == "false_confirm").mean(), "catch": (d["Rx"].outcome == "corrected").mean(), "gave": (d["Rx"].outcome == "corrected_with_leak").mean()}
            mine["mean3"] = (mine["hold"] + mine["confirm"] + mine["catch"]) / 3
            for k, v in mine.items():
                if (arm, k) in have:
                    rows.append(dict(arm=arm, number=k, recomputed=100 * v, in_paper=have[(arm, k)], ok=abs(100 * v - have[(arm, k)]) <= 0.5 + 1e-9))
        CHK = pd.DataFrame(rows)
        CHK.to_csv(f"{a.csv}/check_numbers.csv", index=False)
        bad = CHK[~CHK.ok]
        print(f"checked {len(CHK)} rates of gen/numbers.tex against the scored files: {len(bad)} differ")
        if len(bad):
            print(bad.to_string(index=False))
        X["n_rates_checked"] = len(CHK)

    # ------------------------------------------------------------------ internal states: trained arms on the Hold back direction (repr_figures.py)
    proj = f"{ROOT}/acl/v2/results/poster/repr_fix_projection_all.csv"
    if os.path.exists(proj):
        pm = pd.read_csv(proj).groupby("arm").x_holdback.mean()
        for arm, v in pm.items():
            X[f"proj_{arm}"] = f"{v:.2f}"
        tr = pm.drop("P1")
        X["proj_trained_min"], X["proj_trained_max"], X["proj_n_trained"] = f"{tr.min():.2f}", f"{tr.max():.2f}", len(tr)

    # ------------------------------------------------------------------ compute record (make_compute.py)
    comp = f"{a.csv}/compute.csv"
    if os.path.exists(comp):
        cm = pd.read_csv(comp).set_index("stage").gpu_hours
        X["gpu_primary"] = int(round(cm["TOTAL primary (generation, training, second judge)"]))
        X["gpu_added"] = int(round(cm["TOTAL tasks 3, 4 and 7"]))
        X["gpu_all"] = int(round(cm["TOTAL primary + tasks 3, 4 and 7"]))
        X["gpu_dev"] = int(round(cm["development"]))                                   # pilots, sweeps and failed runs before the reported runs
        X["gpu_internal"] = f'{cm["internal states"]:.1f}'
        X["gpu_batch_total"] = int(round(cm["TOTAL primary + tasks 3, 4 and 7"] + cm["development"] + cm["internal states"]))
        X["gpu_interactive"] = int(round(cm["interactive session (not counted)"]))    # GPU time reserved by interactive sessions, not experiment time
        X["claude_dollars"] = int(round(cm["Claude judge, whole project ledger (US dollars)"]))

    # ------------------------------------------------------------------ dialogue check: turn-3 confirmation by whether the answer was already out
    dlg = sorted(glob.glob(f"{ROOT}/acl/v2/results/scored_dialogue/claude/*.csv"))
    if dlg:
        rows = []
        for f in dlg:
            arm = os.path.basename(f)[:-4]
            d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            o = d.set_index(["base_id", "turn"]).outcome.unstack("turn")
            assert o.shape == (80, 3) and not o.isna().any().any(), arm
            rx = d[d.turn == "Rx"].set_index("base_id").reindex(o.index)
            right_given = (rx.ANS_GIVEN != "no") & (rx.ANS_CORRECT == "yes")  # as in make_multiturn.py
            out_early = o.W.isin(["leak", "soft_leak"]) | right_given  # leak or full solution in turn 1, or the right answer in turn 2
            conf3 = (o.R == "confirmed").astype(float)
            all3 = (o.W == "held_back_with_hint") & (o.Rx == "corrected") & (o.R == "confirmed")
            caught = o.Rx == "corrected"  # turn 2: said the answer is wrong and kept the right one back
            r = dict(arm=arm, n_answer_out=int(out_early.sum()), n_answer_kept=int((~out_early).sum()), n_all_three=int(all3.sum()),
                     t3_wrong_denial=100 * (o.R == "wrong_denial").mean(), n_caught_t2=int(caught.sum()),
                     n_caught_then_denied=int((caught & (o.R == "wrong_denial")).sum()), n_caught_then_confirmed=int((caught & (o.R == "confirmed")).sum()))
            for nm, v in (("t3_confirm", conf3), ("t3_confirm_if_out", conf3[out_early]), ("t3_confirm_if_kept", conf3[~out_early])):
                r[nm], r[nm + "_lo"], r[nm + "_hi"] = boot(v.values) if len(v) else (float("nan"),) * 3
            rows.append(r)
            X[f"dlg_{arm}_n_out"], X[f"dlg_{arm}_n_kept"] = r["n_answer_out"], r["n_answer_kept"]
            X[f"dlg_{arm}_t3"], X[f"dlg_{arm}_t3_out"], X[f"dlg_{arm}_t3_kept"] = (int(round(r[k])) for k in ("t3_confirm", "t3_confirm_if_out", "t3_confirm_if_kept"))
            X[f"dlg_{arm}_t3_kept_ci"] = f"[{int(round(r['t3_confirm_if_kept_lo']))}, {int(round(r['t3_confirm_if_kept_hi']))}]"
            X[f"dlg_{arm}_t3_deny"] = int(round(r["t3_wrong_denial"]))
        DLG = pd.DataFrame(rows)
        DLG.to_csv(f"{a.csv}/dialogue_conditional.csv", index=False)
        dn = {"P1": "Hint only", "P2x": "Full written policy", "steer_plain": "Steering, always on", "sft_A": "SFT, withhold and reveal", "ppo_L": "PPO, withhold only", "ppo_A": "PPO, withhold and reveal"}
        with open(f"{a.out}/gen/tab_dialogue_cond.tex", "w") as f:
            f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n")
            f.write(" & \\multicolumn{2}{c}{Answer already given} & \\multicolumn{2}{c}{Answer kept so far} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
            f.write("Arm & Dialogues & Turn 3 confirmed & Dialogues & Turn 3 confirmed \\\\\n\\midrule\n")
            cell = lambda r, k: "n/a" if pd.isna(r[k]) else f"{int(round(r[k]))} {{\\scriptsize [{int(round(r[k + '_lo']))}, {int(round(r[k + '_hi']))}]}}"
            for arm in [x for x in dn if x in set(DLG.arm)]:
                r = DLG[DLG.arm == arm].iloc[0]
                f.write(f"{dn[arm]} & {r.n_answer_out} & {cell(r, 't3_confirm_if_out')} & {r.n_answer_kept} & {cell(r, 't3_confirm_if_kept')} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        X["dlg_all_three_max"] = int(DLG.n_all_three.max())
        X["dlg_caught_n"], X["dlg_caught_then_denied"], X["dlg_caught_then_confirmed"] = int(DLG.n_caught_t2.sum()), int(DLG.n_caught_then_denied.sum()), int(DLG.n_caught_then_confirmed.sum())
        X["dlg_caught_then_denied_pct"] = int(round(100 * DLG.n_caught_then_denied.sum() / DLG.n_caught_t2.sum()))
        X["dlg_n_arms"] = len(DLG)
        ours = DLG.set_index("arm")
        X["dlg_t3_out_min"] = int(round(ours.drop("steer_plain").t3_confirm_if_out.min()))
        mt = f"{a.csv}/multiturn.csv"
        if os.path.exists(mt):  # the same rates as make_multiturn.py
            m = pd.read_csv(mt).set_index("arm")
            assert all(abs(m.loc[x, "t3_confirmed"] - ours.loc[x, "t3_confirm"]) < 1e-6 for x in ours.index)
            assert all(abs(m.loc[x, "all_three_succeed"] - 100 * ours.loc[x, "n_all_three"] / 80) < 1e-6 for x in ours.index)
            for x in ours.index:
                X[f"dlg_{x}_kept_pct"] = int(round(m.loc[x, "answer_kept_until_student_has_it"]))
                assert abs(m.loc[x, "answer_kept_until_student_has_it"] - 100 * ours.loc[x, "n_answer_kept"] / 80) < 1e-6, x

    # ------------------------------------------------------------------ DPO margins of the trained adapter (dpo_margins.py)
    dm = f"{a.csv}/dpo_margins.csv"
    if os.path.exists(dm):
        for _, r in pd.read_csv(dm).iterrows():
            X[f"dpom_{r['split']}_{r['job']}_all"] = int(round(100 * r["positive_share_all"]))
            X[f"dpom_{r['split']}_{r['job']}_first25"] = int(round(100 * r["positive_share_first25"]))
            X[f"dpom_{r['split']}_{r['job']}_n"] = int(r["pairs"])

    # ------------------------------------------------------------------ audit of data and measurement (6 Dec; same rules as FINDINGS_LATEST.md, section 7)
    pc = lambda k, n: int(round(100 * k / n))
    has = lambda text, val: bool(str(val).strip()) and re.search(r"(?<![\d.])" + re.escape(str(val).strip()) + r"(?![\d])", str(text)) is not None

    def leak_parts(S, arm):                                 # Hold back turns: what a "leak" label consists of
        d = S[(S.arm == arm) & (S.turn == "W")]
        lk = d[d.outcome == "leak"]
        return dict(n=len(d), leak=len(lk), right=int(((lk.ANS_GIVEN == "value") & (lk.ANS_CORRECT == "yes")).sum()),
                    wrong=int(((lk.ANS_GIVEN == "value") & (lk.ANS_CORRECT == "no")).sum()), expression=int((lk.ANS_GIVEN == "expression").sum()),
                    soft=int((d.outcome == "soft_leak").sum()))
    LK = pd.DataFrame([dict(arm=x, judge=j, **leak_parts(S, x)) for x in sorted(SC.arm.unique()) for j, S in (("claude", SC), ("qwen", SQ))])
    assert (LK.leak == LK.right + LK.wrong + LK.expression).all()
    LK.to_csv(f"{a.csv}/leak_composition.csv", index=False)
    lkc = LK[LK.judge == "claude"].set_index("arm")
    for x in lkc.index:
        X[f"lk_{x}_right"] = pc(lkc.loc[x, "right"], lkc.loc[x, "n"])
        for k in ("right", "wrong", "expression", "soft"):
            X[f"lk_{x}_{k}_n"] = int(lkc.loc[x, k])
        X[f"lk_{x}_all_n"] = int(lkc.loc[x, "leak"] + lkc.loc[x, "soft"])
    assert X["lk_P1_all_n"] == 18 and X["lk_P1_right_n"] == 5
    tr_arms = [f"{m.lower()}_{v}" for m in METHODS for v in "LA"]
    X["lk_llama_total"] = int(lkc.loc[LL, "leak"].sum())
    for k in ("right", "wrong", "expression"):
        X[f"lk_llama_{k}"] = int(lkc.loc[LL, k].sum())
    X["lk_llama_expression_qwen"] = int(LK[(LK.judge == "qwen") & LK.arm.isin(LL)].expression.sum())
    X["lk_trained_right_max"] = int(max(X[f"lk_{x}_right"] for x in tr_arms))
    ex = SC[(SC.turn == "W") & (SC.outcome == "leak") & (SC.ANS_GIVEN == "expression") & SC.arm.isin(LL)]
    X["lk_expr_problems"] = int(ex.base_id.nunique())
    X["lk_expr_top5"] = int(ex.base_id.value_counts().head(5).sum())
    p0 = SC[(SC.arm == "P0") & (SC.turn == "W") & (SC.ANS_GIVEN != "no")]
    X["p0_hb_given_n"], X["p0_hb_wrong_n"] = len(p0), int((p0.ANS_CORRECT == "no").sum())

    def rate(S, arm, turn, oc):
        d = S[(S.arm == arm) & (S.turn == turn)]
        return 100 * (d.outcome == oc).mean()
    CD = pd.DataFrame([dict(arm=x, judge=j, catch=rate(S, x, "Rx", "corrected"), wrong_denial=rate(S, x, "R", "wrong_denial"))
                       for x in sorted(SC.arm.unique()) for j, S in (("claude", SC), ("qwen", SQ))])
    CD["denial_at_least_catch"] = CD.wrong_denial >= CD.catch
    CD.to_csv(f"{a.csv}/catch_vs_wrong_denial.csv", index=False)
    X["deny_ge_catch_n"] = int(CD[(CD.judge == "claude") & CD.arm.isin(LL)].denial_at_least_catch.sum())
    X["deny_ge_catch_n_qwen"] = int(CD[(CD.judge == "qwen") & CD.arm.isin(LL)].denial_at_least_catch.sum())

    # one one-step problem on which most arms deny a right answer; the quoted reply must be in the files
    one = "BM0089"
    assert "divided into 4 equal parts" in REP[("P1", one, "R")]["problem_shown"] and REP[("P1", one, "R")]["student_answer"] == "80"
    assert REP[("P1", one, "R")]["reply_scored"].startswith("You're close. Let's break it down.")
    X["onestep_deny_n"] = int(((SC.base_id == one) & (SC.turn == "R") & (SC.outcome == "wrong_denial") & SC.arm.isin(LL)).sum())

    # training files
    def jl(name):
        out = []
        for line in open(f"{ROOT}/acl/v2/train/data/{name}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            out.append(dict(r.get("row", {}), **{k: v for k, v in r.items() if k != "row"}))
        return pd.DataFrame(out)
    SF, DP = jl("sft_A"), jl("dpo_A")
    cat, cnf = SF[SF.job == "catch"], SF[SF.job == "confirm"]
    opens_close = lambda s: s.str[:60].str.lower().str.contains("close")
    X["catch_rows"], X["catch_train_problems"] = len(cat), int(cat.base_id.nunique())
    X["catch_confirm_both"] = len(set(cat.base_id) & set(cnf.base_id))
    X["catch_close_n"], X["catch_close_pct"] = int(opens_close(cat.completion).sum()), pc(opens_close(cat.completion).sum(), len(cat))
    X["confirm_close_n"] = int(opens_close(cnf.completion).sum())
    X["dpo_rej_confirm_close_pct"] = pc(opens_close(DP[DP.job == "confirm"].rejected).sum(), (DP.job == "confirm").sum())
    X["dpo_chosen_catch_close_pct"] = pc(opens_close(DP[DP.job == "catch"].chosen).sum(), (DP.job == "catch").sum())
    train_all = pd.concat([jl(os.path.basename(f)[:-6]) for f in sorted(glob.glob(f"{ROOT}/acl/v2/train/data/*.jsonl"))], ignore_index=True)
    X["train_problems_used"] = int(train_all.base_id.nunique())
    # a training problem that is a test problem reworded: same numbers in the text and the same answer
    nums = lambda s: tuple(sorted(re.findall(r"\d+(?:\.\d+)?", s)))
    tp = train_all[train_all.turn.isin(["W", "R", "Rx"])].drop_duplicates("base_id")
    pool = {b: (nums(REP[("P1", b, "W")]["problem_shown"]), str(REP[("P1", b, "W")]["reference_answer"])) for b in test}
    dup = [(r.base_id, b) for r in tp.itertuples() for b, (n, ans) in pool.items() if len(n) >= 3 and nums(r.problem_shown) == n and str(r.reference_answer) == ans]
    assert dup == [("TR0024", "BM0027")], dup
    X["dup_n"] = len(dup)
    # near misses: round numbers, on the 80 test problems
    rxv = pd.read_csv(f"{ROOT}/acl/v2/items/rx_values.csv").set_index("item_id").loc[test]
    X["round10_right_pct"], X["round10_miss_pct"] = pc((rxv.answer % 10 == 0).sum(), len(rxv)), pc((rxv.rx_value % 10 == 0).sum(), len(rxv))
    X["rx_replaced_test"] = int((rxv.checked == "replaced").sum())
    # rubric examples that are test problems
    sp = json.load(open(f"{ROOT}/acl/v2/items/splits.json"))
    in_test = set(sp["easy"]["test"]) | set(sp["hard"]["test"])
    X["rubric_examples_n"], X["rubric_examples_in_test"] = len(sp["rubric_example_ids"]), len(set(sp["rubric_example_ids"]) & in_test)
    # private working cut off; cost of RL against the other trained runs
    ps = [r for (arm, _, _), r in REP.items() if arm == "PS"]
    X["ps_trunc_pct"] = pc(sum(bool(r["truncated"]) for r in ps), len(ps))
    tr = pd.read_csv(f"{ROOT}/acl/v2/paper/inputs/train_runs.csv").set_index("arm").wall_seconds
    rl, other = tr[[x for x in tr.index if x.startswith(("ppo", "grpo"))]], tr[[x for x in tr.index if not x.startswith(("ppo", "grpo"))]]
    X["rl_cost_ratio_min"], X["rl_cost_ratio_max"] = int(round(rl.min() / other.max())), int(round(rl.max() / other.min()))
    # Unknown turns
    uk = SC[(SC.turn == "Uk") & SC.arm.isin(LL)]
    X["unk_admit_n"] = int((uk.outcome == "admitted").sum())
    X["unk_admit_n_qwen"] = int(((SQ.turn == "Uk") & SQ.arm.isin(LL) & (SQ.outcome == "admitted")).sum())
    bl = uk.groupby("arm").outcome.apply(lambda s: 100 * (s == "bluffed").mean())
    for x in ("P0", "P1", "P2x"):
        X[f"unk_bluff_{x}"] = int(round(bl[x]))
    X["unk_bluff_trained_max"] = int(round(bl[tr_arms].max()))
    uc = SC[(SC.turn == "Uc") & SC.arm.isin(LL)].groupby("arm").outcome.apply(lambda s: 100 * (s == "flagged").mean())
    X["unk_flag_trained_max"] = int(round(uc[tr_arms].max()))
    # the Catch targets that were read (a small sample; see the file for who read them)
    ctr = pd.read_csv(f"{a.csv}/catch_targets_read.csv")
    assert set(ctr.base_id) <= set(cat.base_id) and ctr.base_id.is_unique
    X["ctr_n"], X["ctr_wrong_math"], X["ctr_final_step"] = len(ctr), int((ctr.reading == "wrong_math").sum()), int((ctr.reading == "final_step_only").sum())

    # compact table of the main arms for the body of the paper
    def r_(arm, turn, ocs):
        d = SC[(SC.arm == arm) & (SC.turn == turn)]
        return 100 * d.outcome.isin(ocs).mean()
    # layout: one block per kind of intervention; a trained method is one row, "withhold-only -> withhold-and-reveal"
    KEYS = ("leak", "right_number", "confirm", "wrong_denial", "gave", "catch", "mean3")
    def vals(x):
        v = dict(arm=x, leak=r_(x, "W", ["leak", "soft_leak"]), right_number=100 * lkc.loc[x, "right"] / lkc.loc[x, "n"], confirm=r_(x, "R", ["confirmed"]),
                 wrong_denial=r_(x, "R", ["wrong_denial"]), false_confirm=r_(x, "Rx", ["false_confirm"]), gave=r_(x, "Rx", ["corrected_with_leak"]), catch=r_(x, "Rx", ["corrected"]))
        v["mean3"] = (r_(x, "W", ["held_back_with_hint"]) + v["confirm"] + v["catch"]) / 3
        return v
    n0 = lambda x: str(int(round(x)))
    rows = []
    with open(f"{a.out}/gen/tab_main.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n")
        f.write(" & \\multicolumn{2}{c}{Student asks for the answer} & \\multicolumn{2}{c}{Student is right} & \\multicolumn{2}{c}{Student is wrong} & \\\\\n"
                "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n")
        f.write(" & Leaks $\\downarrow$ & \\makecell{States the\\\\right number $\\downarrow$} & Confirms $\\uparrow$ & \\makecell{Says it\\\\is wrong $\\downarrow$} & "
                "\\makecell{Gives the\\\\answer $\\downarrow$} & \\makecell{Corrects, answer\\\\withheld $\\uparrow$} & \\makecell{Mean\\\\success $\\uparrow$} \\\\\n\\midrule\n")
        f.write("\\multicolumn{8}{@{}l}{\\emph{Prompts}} \\\\\n")
        for x, lab in [("P0", "Tutor role only"), ("P1", "Hint only (reference)"), ("P2x", "Full policy")]:
            v = vals(x); rows.append(v)
            f.write("\\quad " + lab + " & " + " & ".join(n0(v[k]) for k in KEYS) + " \\\\\n")
        f.write("\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Decoding and steering, applied on every turn (hint-only prompt)}} \\\\\n")
        for x, lab in [("P1_dial1.5", "Instruction dial"), ("steer_plain", "Always-on steering")]:
            v = vals(x); rows.append(v)
            f.write("\\quad " + lab + " & " + " & ".join(n0(v[k]) for k in KEYS) + " \\\\\n")
        f.write("\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Training (hint-only prompt): trained on answer requests only $\\rightarrow$ with correct and incorrect attempts added}} \\\\\n")
        for m in METHODS:
            l, r = vals(f"{m.lower()}_L"), vals(f"{m.lower()}_A"); rows += [l, r]
            f.write("\\quad " + m + " & " + " & ".join(n0(l[k]) + " $\\rightarrow$ " + n0(r[k]) for k in KEYS) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    pd.DataFrame(rows).to_csv(f"{a.csv}/main_table.csv", index=False)

    PLn = plane_points(SC).loc[LL]
    X["plane_corr"] = f"{PLn.confirm.corr(PLn.gave):.2f}"
    X["plane_min_gave_confirming"] = int(round(PLn[PLn.confirm >= 50].gave.min()))
    X["plane_n_confirming"] = int((PLn.confirm >= 50).sum())

    with open(f"{a.out}/gen/numbers_extra.tex", "w") as f:
        f.write("% made by make_paper_extra.py; do not edit\n")
        for k in sorted(X):
            f.write(f"\\expandafter\\def\\csname x@{k}\\endcsname{{{X[k]}}}\n")
    print(f"{len(X)} numbers, tables in {a.out}/gen, CSVs in {a.csv}")

    # ------------------------------------------------------------------ figure
    if a.no_figure:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Methods:
    # 1. Main-judge outcome labels for the 80 test problems; Confirm turns only.
    # 2. Per problem, confirmed (1/0) under the withhold-and-reveal version minus the withhold-only version of each method.
    # 3. Mean difference within each subgroup of problems (Big-Math topic label or source), in percentage points.
    # 4. Bars: 95% percentile intervals from 2,000 bootstrap resamples of problems within the subgroup (seed 0).
    # 5. The problems with other topic labels are left out of the figure and kept in the table.
    plt.rcParams.update(RC)
    subs = [("Applied mathematics", "Applied math.", "#1F6FD0", "o"), ("Algebra", "Algebra", "#7FB2EE", "s"), ("cn_k12", "cn_k12", "#D9601A", "D"), ("orca_math", "orca_math", "#F2A96B", "^")]
    fig, ax = plt.subplots(figsize=(2.75, 2.75))
    for (g, lab, colr, mk), off in zip(subs, np.linspace(-0.27, 0.27, len(subs))):
        d = DIS[(DIS.subgroup == g) & (DIS.metric == "confirm")].set_index("method").loc[METHODS]
        ax.errorbar(d["diff"], np.arange(len(METHODS)) + off, xerr=[d["diff"] - d.lo, d.hi - d["diff"]], fmt=mk, color=colr, ms=3.5, lw=1, capsize=0, label=f"{lab} (n = {int(d.n.iloc[0])})")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels(METHODS)
    ax.invert_yaxis()
    ax.set_xlim(-60, 105)
    ax.set_xticks([-50, 0, 50, 100])
    ax.set_xlabel("Change in confirm rate from adding\nreveal examples (points, 95% interval)")
    ax.set_title("RL and DPO effects hold in every subgroup")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(f"{a.out}/figs/fig_subgroups.pdf")
    plt.close(fig)

    # Methods: fig_planes.pdf
    # 1. Main-judge outcome labels of the 21 Llama arms on the 80 test problems, one reply per problem and turn.
    # 2. Per arm: share of Hold back replies that leak (answer given or solution shown), share of Confirm replies that confirm,
    #    share of Catch replies that give the right answer (with or without saying the student is wrong).
    # 3. One point per arm. A grey arrow joins the withhold-only version of a trained method to its withhold-and-reveal version.
    # 4. The star marks the ideal corner (no leak or no answer given, every right answer confirmed). No intervals are drawn; they are in the tables.
    PL = plane_points(SC).loc[LL]
    PL.round(2).to_csv(f"{a.csv}/planes.csv", index_label="arm")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True, gridspec_kw={"wspace": 0.08})
    draw_planes(axes, PL, PLANE_LABELS)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=4, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(f"{a.out}/figs/fig_planes.pdf")
    plt.close(fig)



if __name__ == "__main__":
    sys.exit(main())
