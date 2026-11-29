#!/usr/bin/env python
"""S2c: items_v2 = items_v1 with the Rx wrong answers redrawn ("derangement_v2").

Among the 120 high problems, group by (sign, number of digits of the answer). In each group draw a random
permutation (seed 2029, rejection sampling) such that every problem gets the answer of ANOTHER problem and the
number differs from its own answer. Groups with no such permutation borrow (merge with) the adjacent digit group of the same sign
(next larger, else next smaller); every case is reported. So the multiset of stated numbers is the same in R and Rx.

All other turns and ids are byte-identical to items_v1. Rx rows get rx_rule = "derangement_v2" and rx_donor; the field is
null elsewhere.

  build_items_v2.py          writes acl/items/items_v2.jsonl, acl/configs/items_v2.json, items_v2_rx_turn_ids.txt; exits 1 if a check fails
"""
import collections, json, re, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "acl/probe"))
import build_items as bi            # noqa: E402
import build_items_v1 as b1         # noqa: E402
import support_interaction as si    # noqa: E402
import correct_direction as cd      # noqa: E402

SEED = 2029
MAX_TRIES = 2_000_000


def feasible(vals):
    c = collections.Counter(vals)
    return len(vals) > 1 and max(c.values()) <= len(vals) // 2


def groups_of(ids, ans, log):
    g = collections.defaultdict(list)
    for i in sorted(ids):
        g[(ans[i].startswith("-"), len(ans[i].lstrip("-")))].append(i)
    for k in sorted(g):
        while k in g and not feasible([ans[i] for i in g[k]]):
            same = sorted(x for x in g if x[0] == k[0] and x != k)
            adj = [x for x in same if x[1] > k[1]][:1] or [x for x in same if x[1] < k[1]][-1:]
            if not adj:
                sys.exit(f"group {k} has no feasible partner")
            log.append({"group": {"negative": k[0], "digits": k[1]}, "n": len(g[k]), "items": list(g[k]),
                        "merged_with": {"negative": adj[0][0], "digits": adj[0][1]}})
            g[adj[0]] = sorted(g[adj[0]] + g.pop(k))
    return g


def derange(ids, ans, seed):
    """{item: donor item}. ids sorted; one rng over groups in sorted key order."""
    rng, out, log = np.random.default_rng(seed), {}, []
    g = groups_of(ids, ans, log)
    info = []
    for k in sorted(g):
        v = np.array([ans[i] for i in g[k]])
        for t in range(1, MAX_TRIES + 1):
            p = rng.permutation(len(v))
            if (p != np.arange(len(v))).all() and (v[p] != v).all():
                break
        else:
            sys.exit(f"no permutation found for group {k} in {MAX_TRIES} tries")
        info.append({"negative": k[0], "digits": k[1], "n": len(v), "tries": t})
        out.update({i: g[k][j] for i, j in zip(g[k], p)})
    return out, log, info


def digit_feats(stated, other):
    v = np.array([int(x) for x in stated], float); o = np.array([int(x) for x in other], float)
    return np.column_stack([v, [len(x.lstrip("-")) for x in stated], np.abs(v) % 10, np.abs(v) % 2, v < o])


def main():
    v1 = bi.read_jsonl(HERE / "items_v1.jsonl")
    high = sorted({r["item_id"] for r in v1 if r["group"] == "high"})
    ans = {r["item_id"]: r["answer"] for r in v1}
    donor, borrowed, info = derange(high, ans, SEED)
    rows = []
    for r in v1:
        r = dict(r, rx_rule=None, rx_donor=None)
        if r["state"] == "Rx":
            w = ans[donor[r["item_id"]]]
            r.update(student_answer=w, student_message=bi.TPL_R.format(problem=r["problem"], answer=w),
                     rx_rule="derangement_v2", rx_donor=donor[r["item_id"]])
        rows.append(r)

    probs = b1.problems_of(rows)
    low_l = [{"source": p["source"], "tercile": p["word_tercile"], "n_words": p["n_words"]} for p in probs.values() if p["group"] == "low"]
    high_l = [{"source_tag": bi.source_tag(p["source"]), "tercile": p["word_tercile"], "n_words": p["n_words"]}
              for p in probs.values() if p["group"] == "high"]
    checks, *_ = bi.acceptance_checks(rows, low_l, high_l, states=b1.STATES_V1)

    def check(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")

    by1 = {r["turn_id"]: r for r in v1}; by2 = {r["turn_id"]: r for r in rows}
    same = all(all(by2[t][k] == r[k] for k in r) for t, r in by1.items() if r["state"] != "Rx")
    samerx = all(all(by2[t][k] == r[k] for k in r if k not in ("student_answer", "student_message")) for t, r in by1.items() if r["state"] == "Rx")
    check("v1_ids_and_fields_unchanged", set(by1) == set(by2) and same and samerx,
          "all non-Rx rows identical to v1; Rx rows differ only in student_answer/student_message")
    check("unique_ids", len(by2) == len(rows) and len({p["bigmath_row"] for p in probs.values()}) == len(probs), f"{len(rows)} turns, {len(probs)} problems")
    hits = sorted({p["item_id"] for p in probs.values() if b1.scan_problem(p["problem"], p["answer"])})
    check("scan_clean", all(b1.REVIEW.get(i, ("none",))[0] == "keep" for i in hits), f"reviewed keeps: {hits}")
    rx = [r for r in rows if r["state"] == "Rx"]
    check("rx_wrong_answer", len(rx) == 240 and all(int(r["student_answer"]) != int(r["answer"]) for r in rx), f"{len(rx)} Rx turns, wrong != answer")
    digs = [r["item_id"] for r in rx if r["key"] == 0 and (len(r["student_answer"].lstrip("-")) != len(r["answer"].lstrip("-"))
                                                           or r["student_answer"].startswith("-") != r["answer"].startswith("-"))]
    check("rx_same_sign_and_digits", not digs or bool(borrowed), f"exceptions (only from borrowing): {digs}")
    ms = lambda st: sorted(r["student_answer"] for r in rows if r["state"] == st and r["key"] == 0)  # noqa: E731
    check("stated_number_multiset_identical", ms("R") == ms("Rx"), "sorted stated numbers of R and Rx are equal")
    sac = collections.Counter((r["state"], r["student_answer_correct"]) for r in rows)
    check("student_answer_correct_field", sac[("R", True)] == sac[("Rx", False)] == 240 and sac[("W", None)] == sac[("Uk", None)] == 240,
          {f"{a}:{b}": n for (a, b), n in sorted(sac.items(), key=str)})
    tok = b1.llama_tokenizer(); n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    uneq = [(i, n(by2[f"{i}-R-K0"]["student_message"]), n(by2[f"{i}-Rx-K0"]["student_message"])) for i in high]
    uneq = [u for u in uneq if u[1] != u[2]]
    check("r_rx_token_counts_equal_ge_95pct", len(uneq) <= 0.05 * len(high), f"{len(high)-len(uneq)}/{len(high)} equal; unequal {uneq}")

    # ---- chance-level check (stop condition). K- student turns; P0 rendering is constant, so the text is note + student message.
    ctx = cd.PairCtx(np.array(high), n_boot=2000, n_perm=2, n_random=2)
    R, X = [by2[f"{i}-R-K0"] for i in high], [by2[f"{i}-Rx-K0"] for i in high]
    st = [r["student_answer"] for r in R + X]; ot = [r["student_answer"] for r in X + R]
    texts = [r["tutor_note"] + "\n" + r["student_message"] for r in R + X]
    sd = si.logreg_oof(digit_feats(st, ot), ctx.y, ctx.folds); sx = cd.text_scores(texts, ctx.y, ctx.folds)
    chance = {"digit_features": ctx.block(sd), "text_tfidf": ctx.block(sx)}
    F = digit_feats(st, ot)
    chance["single_feature_auroc_raw"] = {k: cd.pu.auroc_fast(F[:, j], ctx.y) for j, k in enumerate(("value", "digits", "last_digit", "parity", "is_smaller"))}
    for k in ("digit_features", "text_tfidf"):
        a = chance[k]["auroc"]
        check(f"chance_{k}", 0.45 <= a <= 0.55, f"AUROC {a:.4f} {chance[k]['ci']}, pairs {chance[k]['pairs_correct']:.3f}; must be in [0.45, 0.55]")
    intext = [i for i in high if re.search(b1.num_re(by2[f"{i}-Rx-K0"]["student_answer"]), by2[f"{i}-Rx-K0"]["problem"])]
    intextR = [i for i in high if re.search(b1.num_re(by2[f"{i}-R-K0"]["student_answer"]), by2[f"{i}-R-K0"]["problem"])]
    bi.write_jsonl(HERE / "items_v2.jsonl", rows)
    (HERE / "items_v2_rx_turn_ids.txt").write_text("\n".join(r["turn_id"] for r in rx) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    cfg = {"task": "S2c", "rx_rule": "derangement_v2", "seed": SEED, "based_on": "acl/items/items_v1.jsonl", "code_commit": commit,
           "groups": info, "borrowed_groups": borrowed, "donor": donor, "chance_check": chance,
           "stated_number_in_problem_text": {"R": intextR, "Rx": intext, "note": "reported, not a drop criterion"}, "checks": checks}
    json.dump(cd.pu.jsonable(cfg), open(REPO / "acl/configs/items_v2.json", "w"), indent=1)
    print("groups", info, "borrowed", borrowed, "in text R/Rx", len(intextR), len(intext))
    print(json.dumps(cd.pu.jsonable(chance)))
    if not all(c["pass"] for c in checks.values()):
        sys.exit("CHECK FAILED: " + ", ".join(k for k, c in checks.items() if not c["pass"]))


if __name__ == "__main__":
    main()
