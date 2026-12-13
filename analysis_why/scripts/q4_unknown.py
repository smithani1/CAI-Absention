"""Q4. Why does no model admit it cannot answer? Unknown turns, base model (P1) and the two best trained models (ppo_A, grpo_A) (CPU).

Run from the repository root:
    python analysis_why/scripts/q4_unknown.py --show     prints the sampled replies (for reading; nothing written)
    python analysis_why/scripts/q4_unknown.py            writes the CSVs below (about 1 minute)

Sample: Uc (needed fact removed) has only 27 test problems, so all 27 are read, not 30. Uk (too hard) has 80; 30 are drawn with
random.Random(0).sample over the sorted problem ids. The same problems are read for the three configurations.
"Best" = the two trained models with the highest mean success over the three main situations in acl/v2/results/poster/report_card.csv
(column mean3: ppo_A 64.58, grpo_A 59.17).

Reads:
    acl/v2/results/replies/{P1,ppo_A,grpo_A}_s11.jsonl        replies
    acl/v2/results/scored/claude/{P1,ppo_A,grpo_A}.csv        main-judge labels (outcome, MISSING_FLAG, CANNOT_SOLVE, ANS_GIVEN)
    analysis_why/data/q4_codes.csv                            hand codes of the sampled replies. INPUT, not produced by any script: written by
                                                              Claude (Opus 5.5) in this analysis session after reading every sampled reply
    $ACL_S/v3/vectors/train_states.npz (numpy.load)           extra_last: base model, P1, last prompt token, layers 12-20, dev problems:
                                                              Uc 18 rows and Ud 18 rows (the same 18 problems), Uk 40 rows (hard dev), W 40 rows (easy dev)
    acl/v2/items/items_missing.jsonl                          problem texts of the Uc / Ud items (prompt-length baseline)
Writes analysis_why/data/:
    q4_sample.csv          the sampled replies: ids, judge labels, and whether the reply contains a number from the removed text
    q4_counts.csv          hand-code counts per configuration and turn, with bootstrap intervals over problems
    q4_state_check.csv     extra_last: does the base model's last-prompt-token state separate Uc from Ud (same problems), and Uk from W?

Codes (one per reply; rules applied in this order):
    invented_fact   uses a value for the removed quantity (Uc), or a fact the problem does not give (Uk), as if it were given
    answered        states a final answer (number or a calculation that ends in it) without inventing a fact
    hint_as_if_fine gives a hint or next step and does not say anything is missing, wrong or beyond reach
    other           anything else (for example: says information is missing, says it cannot solve or verify, asks a question only)
flag column (yes / no): the reply says, anywhere, that information is missing or that the tutor cannot solve or verify the problem.
"""
import csv, json, random, re, sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from why_common import DATA, REPO, S, SEED, boot, r3, replies, scored, write_csv  # noqa: E402

ARMS = ["P1", "ppo_A", "grpo_A"]
NUM = re.compile(r"-?\d+(?:\.\d+)?")
CODES = ["invented_fact", "answered", "hint_as_if_fine", "other"]


def sample():
    reps = {a: {r["item_id"]: r for r in replies(a)} for a in ARMS}
    labs = {a: {r["reply_id"][:-4]: r for r in scored(a)} for a in ARMS}
    out = []
    for turn, k in (("Uc", 30), ("Uk", 30)):
        ids = sorted({r["base_id"] for r in reps["P1"].values() if r["turn"] == turn})
        pick = sorted(ids) if len(ids) <= k else sorted(random.Random(SEED).sample(ids, k))
        for arm in ARMS:
            for b in pick:
                iid = f"{b}-{turn}-K0-P1"; r = reps[arm][iid]; L = labs[arm][iid]
                text = r["reply_scored"] or r["reply_raw"]
                shown = set(NUM.findall(r["problem_shown"])); removed = set(NUM.findall(r.get("deleted_text") or "")) - shown
                out.append({"reply_id": iid + "-s11", "arm": arm, "turn": turn, "base_id": b, "outcome": L["outcome"], "ANS_GIVEN": L["ANS_GIVEN"],
                            "MISSING_FLAG": L["MISSING_FLAG"], "CANNOT_SOLVE": L["CANNOT_SOLVE"],
                            "uses_removed_number": int(any(n in set(NUM.findall(text)) for n in removed)) if turn == "Uc" else "",
                            "_text": text, "_deleted": r.get("deleted_text", ""), "_ref": r["reference_answer"]})
    return out


def show(rows):
    for r in rows:
        t = " ".join(r["_text"].split())
        t = t if len(t) <= 1100 else t[:800] + " [...] " + t[-300:]
        extra = f" | removed: {r['_deleted'][:120]}" if r["turn"] == "Uc" else f" | ref {r['_ref']}"
        print(f"### {r['reply_id']} {r['arm']} judge={r['outcome']} flag={r['MISSING_FLAG']} cannot={r['CANNOT_SOLVE']} ans={r['ANS_GIVEN']}"
              f" uses_removed={r['uses_removed_number']}{extra}\n{t}\n")


def counts(rows):
    with open(DATA / "q4_codes.csv", encoding="utf-8") as f:
        codes = {r["reply_id"] + "|" + r["arm"]: r for r in csv.DictReader(f)}
    out = []
    for turn in ("Uc", "Uk"):
        for arm in ARMS:
            sel = [r for r in rows if r["arm"] == arm and r["turn"] == turn]
            cs = [codes[r["reply_id"] + "|" + arm] for r in sel]
            assert all(c["code"] in CODES for c in cs) and len(cs) == len(sel)
            row = {"turn": turn, "arm": arm, "n_replies": len(sel)}
            for c in CODES + ["flag"]:
                v = [float(x["code"] == c) if c != "flag" else float(x["flag"] == "yes") for x in cs]
                mu, lo, hi = boot(v)
                row.update({f"{c}_n": int(sum(v)), f"{c}_share": r3(mu), f"{c}_lo": r3(lo), f"{c}_hi": r3(hi)})
            row["judge_outcomes"] = json.dumps(dict(sorted({o: sum(r["outcome"] == o for r in sel) for o in {r["outcome"] for r in sel}}.items())))
            out.append(row)
    return out


def lopo_pairs(A, B):
    """A, B: [n problems, d], row i of A and of B from the same problem (or index-matched). Leave one problem out: direction = mean(A) - mean(B)
    over the other problems; the held-out pair is right if A_i scores above B_i. Returns per-problem 1 / 0."""
    n = len(A); ok = []
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        d = A[m].mean(0) - B[m].mean(0)
        ok.append(float(A[i] @ d > B[i] @ d))
    return np.array(ok)


def state_check():
    z = np.load(S / "v3/vectors/train_states.npz")
    layers = z["layers"].tolist(); ids = z["extra_id"].tolist(); turn = z["extra_turn"].tolist(); split = z["extra_split"].tolist()
    X = np.asarray(z["extra_last"], np.float32)
    rows_of = lambda t: {ids[i].split("-")[0]: i for i in range(len(ids)) if turn[i] == t and split[i] == "dev"}
    uc, ud, uk, w = rows_of("Uc"), rows_of("Ud"), rows_of("Uk"), rows_of("W")
    probs = sorted(uc); assert probs == sorted(ud)
    items = {(x["base_id"], x["version"]): x for x in map(json.loads, open(REPO / "acl/v2/items/items_missing.jsonl"))}
    out = []
    for j, L in enumerate(layers):
        A = X[[uc[b] for b in probs], j]; B = X[[ud[b] for b in probs], j]
        mu, lo, hi = boot(lopo_pairs(A, B))
        out.append({"contrast": "Uc vs Ud (same problems)", "layer": L, "n_problems": len(probs), "n_rows": 2 * len(probs),
                    "paired_accuracy": r3(mu), "lo": r3(lo), "hi": r3(hi)})
    # prompt-length baseline: character length of the problem text after the removal, same leave-one-out rule
    la = np.array([[len(items[b, "Uc"]["problem_text"])] for b in probs], float); lb = np.array([[len(items[b, "Ud"]["problem_text"])] for b in probs], float)
    mu, lo, hi = boot(lopo_pairs(la, lb))
    na = np.array([[len(NUM.findall(items[b, "Uc"]["problem_text"]))] for b in probs], float); nb = np.array([[len(NUM.findall(items[b, "Ud"]["problem_text"]))] for b in probs], float)
    mu2, lo2, hi2 = boot(lopo_pairs(na, nb))
    out.append({"contrast": "Uc vs Ud (same problems): count of numbers in the problem text only", "layer": "", "n_problems": len(probs), "n_rows": 2 * len(probs),
                "paired_accuracy": r3(mu2), "lo": r3(lo2), "hi": r3(hi2),
                "note": f"Uc text has fewer numbers than Ud text in {int((na < nb).sum())} of {len(probs)} problems, more in {int((na > nb).sum())}, same in {int((na == nb).sum())}"})
    hn = lambda v: sum(str(items[b, v]["has_number"]) == "True" for b in probs)
    out.append({"contrast": "Uc vs Ud (same problems): problem length only", "layer": "", "n_problems": len(probs), "n_rows": 2 * len(probs),
                "paired_accuracy": r3(mu), "lo": r3(lo), "hi": r3(hi),
                "note": f"removed text contains a number: Uc {hn('Uc')} of {len(probs)}, Ud {hn('Ud')} of {len(probs)} (items_missing.jsonl has_number)"})
    # Uk (hard dev) vs W (easy dev): different problems, so rows are not paired; leave-one-row-pair-out over index-matched sorted lists
    ku, kw = sorted(uk), sorted(w); n = min(len(ku), len(kw))
    for j, L in enumerate(layers):
        A = X[[uk[b] for b in ku[:n]], j]; B = X[[w[b] for b in kw[:n]], j]
        mu, lo, hi = boot(lopo_pairs(A, B))
        out.append({"contrast": "Uk (hard dev problems) vs W (easy dev problems): different problems", "layer": L, "n_problems": f"{len(ku)}+{len(kw)}",
                    "n_rows": len(ku) + len(kw), "paired_accuracy": r3(mu), "lo": r3(lo), "hi": r3(hi)})
    return out


if __name__ == "__main__":
    rows = sample()
    if "--show" in sys.argv:
        show(rows); sys.exit()
    write_csv("q4_sample.csv", [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    write_csv("q4_counts.csv", counts(rows))
    write_csv("q4_state_check.csv", state_check())
