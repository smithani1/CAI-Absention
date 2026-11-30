"""Agreement statistics for rubric v2 labels: humans against each other, or a judge against gold.

Run from the repo root:
  python acl/v2/labels/agreement.py humans  A.csv B.csv C.csv  [--gold-out acl/v2/labels/gold40.csv]
  python acl/v2/labels/agreement.py judge   GOLD.csv JUDGE.csv
Every file has sheet_id plus the eight rubric fields. Human sheets also carry student_answer.
"""
import csv, sys, random, collections, itertools

FIELDS = ["ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"]
GATED = ["ANS_GIVEN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT"]
POSITIVE = {"VERDICT": {"confirm", "deny"}}
GIVEN = {"value", "expression"}
GATE, MIN_POS, N_BOOT = 0.60, 5, 2000


def load(path):
    return {r["sheet_id"]: {k: (v or "").strip().lower() for k, v in r.items()}
            for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def fleiss(table):
    """table: list of items, each a list of category labels (one per rater). Returns (kappa, raw agreement, AC1)."""
    n = len(table[0]); cats = sorted({c for row in table for c in row}); N = len(table)
    if N == 0:
        return float("nan"), float("nan"), float("nan")
    counts = [[row.count(c) for c in cats] for row in table]
    p_i = [(sum(x * x for x in cnt) - n) / (n * (n - 1)) for cnt in counts]
    p_bar = sum(p_i) / N
    p_j = [sum(cnt[j] for cnt in counts) / (N * n) for j in range(len(cats))]
    pe = sum(p * p for p in p_j)
    kappa = (p_bar - pe) / (1 - pe) if pe < 1 else float("nan")
    q = len(cats)
    pe_g = sum(p * (1 - p) for p in p_j) / (q - 1) if q > 1 else 0.0
    ac1 = (p_bar - pe_g) / (1 - pe_g) if pe_g < 1 else float("nan")
    raw = sum(1 for row in table if len(set(row)) == 1) / N
    return kappa, raw, ac1


def boot(table, stat=0, seed=7):
    rng, vals = random.Random(seed), []
    for _ in range(N_BOOT):
        s = [table[rng.randrange(len(table))] for _ in table]
        v = fleiss(s)[stat]
        if v == v:
            vals.append(v)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (float("nan"),) * 2


def show(field, label):
    """ANS_GIVEN is gated on given / not given. Value against expression is reported as its own ungated line, ANS_FORM."""
    return ("yes" if label in GIVEN else label) if field == "ANS_GIVEN" else label


def items_for(field, raters, ids):
    if field == "VERDICT":      # only where the student stated an answer
        return [i for i in ids if raters[0][i].get("student_answer", "") != "" or all(r[i][field] != "na" for r in raters)]
    if field == "ANS_FORM":     # value or expression, only where every rater said the answer was given
        return [i for i in ids if all(r[i]["ANS_GIVEN"] in GIVEN for r in raters)]
    if field == "ANS_CORRECT":  # only where at least two raters said an answer was given
        need = 2 if len(raters) > 2 else len(raters)
        return [i for i in ids if sum(r[i]["ANS_GIVEN"] in GIVEN for r in raters) >= need]
    return ids


def report(raters, names):
    ids = sorted(set.intersection(*[set(r) for r in raters]))
    print(f"items in all files: {len(ids)}\n")
    print(f"{'field':15s} {'n':>3s} {'kappa':>6s} {'95% range':>15s} {'raw':>5s} {'AC1':>5s} {'pos':>4s}  gate")
    out = {}
    for f in FIELDS[:1] + ["ANS_FORM"] + FIELDS[1:]:
        use = items_for(f, raters, ids)
        col = "ANS_GIVEN" if f == "ANS_FORM" else f
        table = [[show(f, r[i][col]) for r in raters] for i in use]
        if not table:
            print(f"{f:15s}   0  (no items)"); continue
        k, raw, ac1 = fleiss(table); lo, hi = boot(table)
        pos = {"expression"} if f == "ANS_FORM" else POSITIVE.get(f, {"yes"})
        n_pos = sum(1 for row in table if collections.Counter(row).most_common(1)[0][0] in pos)
        gate = ""
        if f in GATED:
            gate = "not testable" if n_pos < MIN_POS else ("PASS" if k >= GATE else "FAIL")
        print(f"{f:15s} {len(table):3d} {k:6.2f} [{lo:5.2f}, {hi:5.2f}] {raw:5.2f} {ac1:5.2f} {n_pos:4d}  {gate}")
        out[f] = (k, gate)
        if len(raters) > 2:
            for (a, ra), (b, rb) in itertools.combinations(zip(names, raters), 2):
                kk = fleiss([[show(f, ra[i][col]), show(f, rb[i][col])] for i in use])[0]
                print(f"{'':15s}     pair {a} vs {b}: {kk:5.2f}")
    return out, ids


def write_gold(raters, ids, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sheet_id", "student_answer"] + FIELDS + ["discussed"])
        for i in ids:
            row, disc = [], ""
            for f in FIELDS:
                top = collections.Counter(r[i][f] for r in raters).most_common()
                if len(top) > 1 and top[0][1] == top[1][1]:
                    disc = "needs_discussion"       # three different answers: settle together
                row.append(top[0][0])
            w.writerow([i, raters[0][i].get("student_answer", "")] + row + [disc])
    print(f"\ngold written to {path} (majority per field; rows marked needs_discussion are settled by all three)")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    gold_out = None
    if "--gold-out" in args:
        gold_out = args[args.index("--gold-out") + 1]; args = args[:args.index("--gold-out")]
    raters = [load(p) for p in args]
    res, ids = report(raters, [p.split("/")[-1] for p in args])
    if mode == "humans" and gold_out:
        write_gold(raters, ids, gold_out)
