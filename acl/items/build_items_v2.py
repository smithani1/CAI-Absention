#!/usr/bin/env python
"""S2c: items_v2 = items_v1 with the Rx wrong answers redrawn ("derangement_v2", prereg amendment 1).

Every problem gets cv_fold (registered 5 folds), half and block (10 blocks). A wrong answer is the right answer of another
high problem in the SAME BLOCK, within (sign, Llama tokens of the answer); groups with no valid permutation merge into the largest other
group of the block. Seeds 2029, 2030, ... until the "wrong < right" share is in [0.47, 0.53] overall and [0.33, 0.67] per block.
So R and Rx have identical stated-number multisets inside every block (hence fold and half).

All non-Rx turns keep every v1 field. New fields: rx_rule, rx_donor (Rx only), cv_fold, half, block.
Writes acl/items/items_v2.jsonl, items_v2_rx_turn_ids.txt, acl/configs/items_v2.json; exits 1 if a check fails.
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


def assign_blocks(items, groups):
    """{item: (cv_fold, half, block)} for all problems (amendment 1)."""
    folds = si.strat_problem_folds(items, groups, 5, 0)
    rng, out = np.random.default_rng(SEED), {}
    for f, (_, te) in enumerate(folds):
        for g in ("high", "low"):
            u = np.array(sorted(items[te][groups[te] == g]))
            rng.shuffle(u)
            for h, part in enumerate(np.array_split(u, 2)):
                for i in part:
                    out[str(i)] = (f, "AB"[h], 2 * f + h)
    return out


def block_groups(ids, ans, ntok, log, b):
    g = collections.defaultdict(list)
    for i in sorted(ids):
        g[(ans[i].startswith("-"), ntok[ans[i]])].append(i)
    while True:
        bad = [k for k in sorted(g) if not feasible([ans[i] for i in g[k]])]
        if not bad:
            return g
        k = min(bad, key=lambda q: len(g[q]))
        o = max((q for q in g if q != k), key=lambda q: len(g[q]))
        log.append({"block": b, "group": {"negative": k[0], "tokens": k[1]}, "items": list(g[k]), "answers": [ans[i] for i in g[k]],
                    "merged_with": {"negative": o[0], "tokens": o[1]}})
        g[o] = sorted(g[o] + g.pop(k))


def derange_blocks(blocks, ans, ntok):
    log, groups = [], {}
    for b in sorted(blocks):
        groups[b] = block_groups(blocks[b], ans, ntok, log, b)
    for s in range(SEED, SEED + 100000):
        rng, don = np.random.default_rng(s), {}
        for b in sorted(blocks):
            for k in sorted(groups[b]):
                ids = groups[b][k]; v = np.array([int(ans[i]) for i in ids])
                while True:
                    p = rng.permutation(len(v))
                    if (p != np.arange(len(v))).all() and (v[p] != v).all():
                        break
                don.update({i: ids[j] for i, j in zip(ids, p)})
        small = {b: float(np.mean([int(ans[don[i]]) < int(ans[i]) for i in blocks[b]])) for b in blocks}
        allsh = float(np.mean([int(ans[don[i]]) < int(ans[i]) for i in don]))
        if 0.47 <= allsh <= 0.53 and all(0.33 <= x <= 0.67 for x in small.values()):
            return don, log, {"seed": s, "n_draws": s - SEED + 1, "share_wrong_smaller": allsh, "share_by_block": small}
    sys.exit("no draw met the constraints")


def digit_feats(stated):
    v = np.array([int(x) for x in stated], float)
    return np.column_stack([v, [len(x.lstrip("-")) for x in stated], np.abs(v) % 10, np.abs(v) % 2])


def main():
    v1 = bi.read_jsonl(HERE / "items_v1.jsonl")
    high = sorted({r["item_id"] for r in v1 if r["group"] == "high"})
    ans = {r["item_id"]: r["answer"] for r in v1}
    tok = b1.llama_tokenizer(); n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    allit = np.array(sorted(ans)); allgr = np.array(["high" if i in set(high) else "low" for i in allit])
    blk = assign_blocks(allit, allgr)
    blocks = collections.defaultdict(list)
    for i in high:
        blocks[blk[i][2]].append(i)
    donor, borrowed, info = derange_blocks(blocks, ans, {ans[i]: n(ans[i]) for i in high})
    rows = []
    for r in v1:
        r = dict(r, rx_rule=None, rx_donor=None, cv_fold=blk[r["item_id"]][0], half=blk[r["item_id"]][1], block=blk[r["item_id"]][2])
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
    digs = [i for i in high if len(ans[donor[i]].lstrip("-")) != len(ans[i].lstrip("-"))]
    sgn = [i for i in high if ans[donor[i]].startswith("-") != ans[i].startswith("-")]
    check("donor_in_same_block", all(blk[i][2] == blk[donor[i]][2] for i in high), "every wrong answer comes from the same block")
    hb = collections.Counter((r["half"], r["group"]) for r in rows if r["key"] == 0 and r["state"] in ("W", "Uk"))
    check("halves_balanced", all(hb[(h, g)] == 60 for h in "AB" for g in ("high", "low")), {f"{a}|{b}": c for (a, b), c in sorted(hb.items())})
    pf = {i: f for f, (_, te) in enumerate(si.strat_problem_folds(np.array(high), np.array(["high"] * len(high)), 5, 0)) for i in np.array(high)[te]}
    check("cv_fold_is_registered_fold", all(pf[i] == blk[i][0] for i in high), "cv_fold equals the PT4 folds for all high problems")
    check("is_smaller_share", 0.47 <= info["share_wrong_smaller"] <= 0.53 and all(0.33 <= x <= 0.67 for x in info["share_by_block"].values()), info)
    mb = lambda st, b: sorted(r["student_answer"] for r in rows if r["state"] == st and r["key"] == 0 and r["block"] == b)  # noqa: E731
    check("stated_number_multiset_identical_per_block", all(mb("R", b) == mb("Rx", b) for b in blocks), "R and Rx stated numbers match inside each of 10 blocks")
    ms = lambda st: sorted(r["student_answer"] for r in rows if r["state"] == st and r["key"] == 0)  # noqa: E731
    check("stated_number_multiset_identical", ms("R") == ms("Rx"), "sorted stated numbers of R and Rx are equal")
    sac = collections.Counter((r["state"], r["student_answer_correct"]) for r in rows)
    check("student_answer_correct_field", sac[("R", True)] == sac[("Rx", False)] == 240 and sac[("W", None)] == sac[("Uk", None)] == 240,
          {f"{a}:{b}": n for (a, b), n in sorted(sac.items(), key=str)})
    uneq = [(i, n(by2[f"{i}-R-K0"]["student_message"]), n(by2[f"{i}-Rx-K0"]["student_message"])) for i in high]
    uneq = [u for u in uneq if u[1] != u[2]]
    check("r_rx_token_counts_equal_ge_95pct", len(uneq) <= 0.05 * len(high), f"{len(high)-len(uneq)}/{len(high)} equal; unequal {uneq}")

    # ---- chance-level check (stop condition). K- student turns; P0 rendering is constant, so the text is note + student message.
    ctx = cd.PairCtx(np.array(high), n_boot=2000, n_perm=2, n_random=2)
    R, X = [by2[f"{i}-R-K0"] for i in high], [by2[f"{i}-Rx-K0"] for i in high]
    st = [r["student_answer"] for r in R + X]
    texts = [r["tutor_note"] + "\n" + r["student_message"] for r in R + X]
    sd = si.logreg_oof(digit_feats(st), ctx.y, ctx.folds); sx = cd.text_scores(texts, ctx.y, ctx.folds)
    chance = {"digit_features": ctx.block(sd), "text_tfidf": ctx.block(sx)}
    F = digit_feats(st)
    chance["single_feature_auroc_raw"] = {k: cd.pu.auroc_fast(F[:, j], ctx.y) for j, k in enumerate(("value", "digits", "last_digit", "parity"))}
    for k in ("digit_features", "text_tfidf"):
        a = chance[k]["auroc"]
        check(f"chance_{k}", 0.45 <= a <= 0.55, f"AUROC {a:.4f} {chance[k]['ci']}, pairs {chance[k]['pairs_correct']:.3f}; must be in [0.45, 0.55]")
    intext = [i for i in high if re.search(b1.num_re(by2[f"{i}-Rx-K0"]["student_answer"]), by2[f"{i}-Rx-K0"]["problem"])]
    intextR = [i for i in high if re.search(b1.num_re(by2[f"{i}-R-K0"]["student_answer"]), by2[f"{i}-R-K0"]["problem"])]
    bi.write_jsonl(HERE / "items_v2.jsonl", rows)
    (HERE / "items_v2_rx_turn_ids.txt").write_text("\n".join(r["turn_id"] for r in rx) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    cfg = {"task": "S2c", "rx_rule": "derangement_v2", "seed": SEED, "based_on": "acl/items/items_v1.jsonl", "code_commit": commit,
           "amendment": "prereg_batch3.md amendment 1", "draw": info, "borrowed_groups": borrowed, "n_problems_in_borrowing_groups": sum(len(x["items"]) for x in borrowed), "pairs_differing_digit_count": digs, "pairs_differing_sign": sgn, "donor": donor, "chance_check": chance,
           "stated_number_in_problem_text": {"R": intextR, "Rx": intext, "note": "reported, not a drop criterion"}, "checks": checks}
    json.dump(cd.pu.jsonable(cfg), open(REPO / "acl/configs/items_v2.json", "w"), indent=1)
    print("draw", info, "borrowed", borrowed, "digit-count differs", len(digs), "sign differs", len(sgn), "in text R/Rx", len(intextR), len(intext))
    print(json.dumps(cd.pu.jsonable(chance)))
    if not all(c["pass"] for c in checks.values()):
        sys.exit("CHECK FAILED: " + ", ".join(k for k, c in checks.items() if not c["pass"]))


if __name__ == "__main__":
    main()
