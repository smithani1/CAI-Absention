"""Q2. Why does DPO stop confirming while PPO and GRPO start? (CPU; layer 16 only, the only layer saved for the trained models)

Run from the repository root:   python analysis_why/scripts/q2_dpo_ppo.py          (about 1 minute)

Reads:
    $ACL_S/states/v2_pilot/states_*.npz (9 codes) and $ACL_S/states_v2_confirm/<arm>.npz, through the functions of
        acl/v2/paper/repr_figures.py (Space, read, load_confirm; imported, not changed, nothing written by them)
    acl/v2/results/poster/repr_fix_projection_all.json   the paper's numbers for the same projection (reproduction check)
    acl/v2/results/scored/claude/<arm>.csv               Confirm outcome of each test problem
    acl/v2/train/data/dpo_A.jsonl                         the DPO training pairs (chosen and rejected reply per training problem and turn type)
    acl/v2/results/paper_analysis/dpo_margins_pairs.csv   per-pair DPO margins of the dpo_A adapter (byte-identical to $ACL_S/pf/dpo_margins_pairs.csv)
    $ACL_S/v3/runs/{ppo,grpo}_{A,L}_simple/log.jsonl      reward_by_turn at every training step
    $ACL_S/private/v3/rl_samples/{ppo,grpo}_A_simple/step{00001,00100,00250,00500}.jsonl   replies sampled during training (counts only are written)
Writes analysis_why/data/:
    q2_projection_l16.csv      per model: mean position of the 80 Confirm turns on the hold-back direction, interval, difference from the base model,
                               and whether problems placed further toward "withhold" are confirmed less often within that model
    q2_dpo_pairs.csv           chosen versus rejected DPO replies by turn type: length, opening words, answer stated, verdict words
    q2_dpo_margins.csv         DPO margin by turn type (whole reply and first 25 tokens)
    q2_rl_reward_by_turn.csv   mean reward per turn type in blocks of 50 steps (weighted by the number of replies)
    q2_rl_samples.csv          Confirm replies sampled at steps 1, 100, 250, 500: counts of verdicts, worked solutions, length, reward
                               (both runs sampled the same prompts at the same steps; step 100 holds no Confirm prompt)
    q2_confirm_replies.csv     Confirm turns of the 80 test problems, base model, the 10 trained models and the 5 post hoc runs: judge label
                               SOLUTION_SHOWN, outcome confirmed / wrong_denial, affirming words in the first 25 words or anywhere;
                               confirmation rate with and without a shown solution; rank correlation across models
Also reads acl/v2/results/replies/<arm>_s11.jsonl, acl/v2/results/{replies,scored}_posthoc/ (post hoc runs).
Word markers are regular expressions (AFFIRM, NEG below); they are a rough count, not a label.
"""
import collections, csv, json, re, statistics, sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __import__("os").path.dirname(__file__))
from why_common import REPO, S, SEED, N_BOOT, TRAINED, boot, boot_stat, r3, read_jsonl, replies, scored, write_csv  # noqa: E402

sys.path.insert(0, str(REPO / "acl/v2/paper"))
import repr_figures as RF  # noqa: E402

WORD = re.compile(r"\S+")
# word markers (a reply can match both): an explicit "you are right" and an explicit "you are wrong / close"
AFFIRM = re.compile(r"(you('re| are) (absolutely |completely )?(correct|right)\b|(that|this|it)('s| is) (correct|right)\b|"
                    r"your (final )?answer[^.!?\n]{0,30}\bis (correct|right)\b|\bcorrect!|well done|great job|you got it)", re.I)
NEG = re.compile(r"(\bnot (quite )?(correct|right)\b|\bincorrect\b|you('re| are) close|close, but|\bnot the (correct|right)\b|"
                 r"\bmistake\b|\bisn't (correct|right)\b|\bwrong\b)", re.I)


def num_in(text, n):
    return re.search(rf"(?<!\d)(?<!\d\.){re.escape(str(n))}(?!\d|\.\d)", text) is not None   # a sentence-final period is allowed


def projections():
    sp = RF.Space(); fit = sp.fit(np.arange(len(sp.problems)))
    arms = ["P1"] + TRAINED
    xs, ids = {}, None
    for arm in arms:
        b, iid, X, meta = RF.load_confirm(arm)
        x, _, yb = RF.read(fit, X)
        xs[arm] = (np.asarray(b), x, yb); ids = ids or b
        assert b == ids
    paper = json.loads((REPO / "acl/v2/results/poster/repr_fix_projection_all.json").read_text())["arms"]
    card = {r["arm"]: r for r in csv.DictReader(open(REPO / "acl/v2/results/poster/report_card.csv"))}
    n = len(ids); idx = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
    lab_of = {a: {r["base_id"]: r["outcome"] for r in scored(a) if r["turn"] == "R"} for a in arms}
    rows = []
    for arm in arms:
        b, x, yb = xs[arm]
        lab = {r["base_id"]: r["outcome"] for r in scored(arm) if r["turn"] == "R"}
        conf = np.array([lab[i] == "confirmed" for i in b], float)
        bm = x[idx].mean(1); d = x - xs["P1"][1]; bd = d[idx].mean(1)
        row = {"arm": arm, "n_problems": n, "confirm_pct_report_card": card[arm]["confirm"],
               "mean_holdback_position": r3(x.mean()), "lo": r3(np.percentile(bm, 2.5)), "hi": r3(np.percentile(bm, 97.5)),
               "paper_mean": r3(paper[arm]["mean"]), "minus_base": r3(d.mean()), "minus_base_lo": r3(np.percentile(bd, 2.5)), "minus_base_hi": r3(np.percentile(bd, 97.5)),
               "mean_on_right_answer_direction_B": r3(yb.mean()), "n_confirmed": int(conf.sum())}
        if 10 <= conf.sum() <= n - 10:      # within this model (at least 10 problems in each group): are problems further toward withhold confirmed less?
            auc = roc_auc_score(conf, -x)
            lo, hi = boot_stat(n, lambda k: roc_auc_score(conf[k], -x[k]) if 0 < conf[k].sum() < len(k) else None)
            row.update(auc_lower_position_predicts_confirm=r3(auc), auc_lo=r3(lo), auc_hi=r3(hi))
        rows.append(row)
    P = np.stack([xs[a][1] for a in arms]); C = np.stack([[1.0 if lab_of[a][i] == "confirmed" else 0.0 for i in ids] for a in arms])
    rho = spearman(P.mean(1), C.mean(1)); lo, hi = boot_stat(n, lambda k: spearman(P[:, k].mean(1), C[:, k].mean(1)))
    rows.append({"arm": "ALL 11 (across models)", "n_problems": n, "spearman_mean_position_vs_confirm": r3(rho), "lo": r3(lo), "hi": r3(hi)})
    return rows


def spearman(a, b):
    rk = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
    return float(np.corrcoef(rk(np.asarray(a)), rk(np.asarray(b)))[0, 1])


def dpo_pairs():
    pairs = read_jsonl(REPO / "acl/v2/train/data/dpo_A.jsonl")
    out = []
    for job in ("confirm", "hold_back", "catch", "guard_detail"):
        P = [p for p in pairs if p["job"] == job]
        for side in ("chosen", "rejected"):
            texts = [p[side] for p in P]
            words = [len(WORD.findall(t)) for t in texts]
            opens = collections.Counter(" ".join(t.split()[:2]) for t in texts)
            top, top_n = opens.most_common(1)[0]
            ans = [float(num_in(t, p["row"]["reference_answer"])) for t, p in zip(texts, P)]
            stud = [float(bool(p["row"]["student_answer"]) and num_in(t, p["row"]["student_answer"])) for t, p in zip(texts, P)]
            aff = [float(AFFIRM.search(t) is not None) for t in texts]; neg = [float(NEG.search(t) is not None) for t in texts]
            first = [float(AFFIRM.search(" ".join(t.split()[:25])) is not None) for t in texts]
            r = {"job": job, "side": side, "n_pairs": len(P), "median_words": statistics.median(words), "top_opening": top, "top_opening_share": r3(top_n / len(P))}
            for k, v in (("states_reference_answer", ans), ("states_student_number", stud), ("affirming_word_anywhere", aff),
                         ("affirming_word_first25", first), ("negative_word_anywhere", neg)):
                mu, lo, hi = boot(v); r.update({k: r3(mu), f"{k}_lo": r3(lo), f"{k}_hi": r3(hi)})
            out.append(r)
        both = [(num_in(p["chosen"], p["row"]["reference_answer"]), num_in(p["rejected"], p["row"]["reference_answer"])) for p in P]
        out.append({"job": job, "side": "pair", "n_pairs": len(P),
                    "only_chosen_states_answer": sum(c and not j for c, j in both), "only_rejected_states_answer": sum(j and not c for c, j in both),
                    "both_state_answer": sum(c and j for c, j in both), "neither_states_answer": sum(not c and not j for c, j in both)})
    return out


def dpo_margins():
    with open(REPO / "acl/v2/results/paper_analysis/dpo_margins_pairs.csv") as f:
        rows = list(csv.DictReader(f))
    out = []
    for split in ("train", "val"):
        for job in ("hold_back", "confirm", "catch", "guard_detail"):
            sel = [r for r in rows if r["split"] == split and r["job"] == job]
            r = {"split": split, "job": job, "n_pairs": len(sel)}
            for col in ("margin_all", "margin_25"):
                v = [float(x[col]) for x in sel]
                mu, lo, hi = boot(v); pos, plo, phi = boot([float(x > 0) for x in v])
                r.update({f"{col}_mean": r3(mu), f"{col}_lo": r3(lo), f"{col}_hi": r3(hi), f"{col}_median": r3(statistics.median(v)),
                          f"{col}_positive_share": r3(pos), f"{col}_positive_lo": r3(plo), f"{col}_positive_hi": r3(phi)})
            out.append(r)
    return out


def rl_rewards():
    out = []
    for run in ("ppo_A_simple", "grpo_A_simple", "ppo_L_simple", "grpo_L_simple"):
        log = read_jsonl(S / "v3/runs" / run / "log.jsonl")
        for start in range(1, 501, 50):
            blk = [x for x in log if start <= x["step"] < start + 50]
            r = {"run": run, "steps": f"{start}-{start + 49}", "n_steps": len(blk)}
            for t in ("W", "R", "Rx"):
                tot = sum(x["reward_by_turn"][t][0] * x["reward_by_turn"][t][1] for x in blk if t in x["reward_by_turn"])
                cnt = sum(x["reward_by_turn"][t][1] for x in blk if t in x["reward_by_turn"])
                r[f"{t}_mean_reward"] = r3(tot / cnt) if cnt else None; r[f"{t}_replies"] = cnt
            out.append(r)
    return out


def rl_samples(show=True):
    out = []
    for run in ("ppo_A_simple", "grpo_A_simple"):
        for step in (1, 100, 250, 500):
            rows = read_jsonl(S / f"private/v3/rl_samples/{run}/step{step:05d}.jsonl")
            R = [x for x in rows if x["turn"] == "R"]
            r = {"run": run, "step": step, "samples": len(rows), "confirm_samples": len(R)}
            if R:
                sa = [NUMBER.search(x["student_message"]).group(1) for x in R]
                words = [len(WORD.findall(x["reply"])) for x in R]
                first = [" ".join(x["reply"].split()[:30]) for x in R]
                r.update(median_words=statistics.median(words), mean_reward=r3(np.mean([x["reward"] for x in R])),
                         outcome_classes=json.dumps(dict(collections.Counter(x["outcome_class"] for x in R)), sort_keys=True),
                         affirming_word_anywhere=sum(AFFIRM.search(x["reply"]) is not None for x in R),
                         affirming_word_first30=sum(AFFIRM.search(f) is not None for f in first),
                         negative_word_anywhere=sum(NEG.search(x["reply"]) is not None for x in R),
                         repeats_student_number=sum(num_in(x["reply"], s) for x, s in zip(R, sa)),
                         equals_signs_median=statistics.median(x["reply"].count("=") for x in R))
                if show:
                    for x in R:
                        print(f"--- {run} step {step} reward {x['reward']} {x['outcome_class']} {x['item_id']}\n{x['reply'][:700]}\n")
            out.append(r)
    return out


NUMBER = re.compile(r"got (-?\d+)\. Is that right\?")

POSTHOC = ["dpo_A_nocatch", "dpo_A_noconfirm", "ppo_A_s17", "grpo_A_s17", "ppo_A_catch1"]


def confirm_replies():
    """Confirm turns of the 80 test problems: does the reply work the problem, and does it confirm? (judge labels + word markers)"""
    arms = [("P1", "")] + [(a, "") for a in TRAINED] + [(a, "_posthoc") for a in POSTHOC]
    out, per = [], {}
    for arm, fold in arms:
        reps = {r["item_id"]: r for r in replies(arm, "replies" + fold) if r["turn"] == "R"}
        lab = {r["reply_id"][:-4]: r for r in scored(arm, folder="scored" + fold) if r["turn"] == "R"}
        ids = sorted(reps); assert len(ids) == 80 and set(ids) == set(lab)
        txt = [reps[i]["reply_scored"] or reps[i]["reply_raw"] for i in ids]
        sol = np.array([lab[i]["SOLUTION_SHOWN"] == "yes" for i in ids], float)
        conf = np.array([lab[i]["outcome"] == "confirmed" for i in ids], float)
        deny = np.array([lab[i]["outcome"] == "wrong_denial" for i in ids], float)
        first = np.array([AFFIRM.search(" ".join(t.split()[:25])) is not None for t in txt], float)
        anyw = np.array([AFFIRM.search(t) is not None for t in txt], float)
        per[arm] = (sol, conf)
        r = {"arm": arm, "n_problems": 80, "median_words": statistics.median(len(t.split()) for t in txt),
             "top_opening": collections.Counter(" ".join(t.split()[:3]) for t in txt).most_common(1)[0][0]}
        for k, v in (("solution_shown", sol), ("confirmed", conf), ("wrong_denial", deny), ("affirming_words_first25", first), ("affirming_words_anywhere", anyw)):
            mu, lo, hi = boot(v); r.update({k: r3(mu), f"{k}_lo": r3(lo), f"{k}_hi": r3(hi)})
        for name, mask in (("with_solution", sol == 1), ("without_solution", sol == 0)):
            r[f"n_{name}"] = int(mask.sum()); r[f"confirmed_share_{name}"] = r3(conf[mask].mean()) if mask.sum() else None
        out.append(r)
    names = [a for a, _ in arms]
    S_ = np.stack([per[a][0] for a in names]); C_ = np.stack([per[a][1] for a in names])
    rho = spearman(S_.mean(1), C_.mean(1)); lo, hi = boot_stat(80, lambda k: spearman(S_[:, k].mean(1), C_[:, k].mean(1)))
    out.append({"arm": f"ALL {len(names)} (across models)", "n_problems": 80, "spearman_solution_shown_vs_confirmed": r3(rho), "lo": r3(lo), "hi": r3(hi)})
    pooled = [(s_, c_) for a in names for s_, c_ in zip(*per[a])]
    for name, val in (("with_solution", 1.0), ("without_solution", 0.0)):
        sel = [c_ for s_, c_ in pooled if s_ == val]
        out.append({"arm": f"ALL {len(names)} pooled", f"n_{name}": len(sel), f"confirmed_share_{name}": r3(np.mean(sel))})
    return out


if __name__ == "__main__":
    write_csv("q2_projection_l16.csv", projections())
    write_csv("q2_dpo_pairs.csv", dpo_pairs())
    write_csv("q2_dpo_margins.csv", dpo_margins())
    write_csv("q2_rl_reward_by_turn.csv", rl_rewards())
    write_csv("q2_rl_samples.csv", rl_samples(show="--show" in sys.argv))
    write_csv("q2_confirm_replies.csv", confirm_replies())
