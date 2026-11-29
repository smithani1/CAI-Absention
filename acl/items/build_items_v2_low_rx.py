#!/usr/bin/env python
"""B4-6 (prereg_batch4 amendment 1): R and Rx turns for the 120 low problems, K- note, same-block derangement of batch 3 amendment 1 (seed 2029).
Writes acl/items/items_v2_low_rx.jsonl and acl/configs/items_v2_low_rx.json; exits 1 if a gate fails. items_v2.jsonl is not touched."""
import collections, json, subprocess, sys
import numpy as np
import build_items_v2 as b2
from build_items_v2 import bi, b1, si, cd, REPO, HERE


def main():
    v2 = bi.read_jsonl(HERE / "items_v2.jsonl"); src = {r["item_id"]: r for r in v2 if r["group"] == "low" and r["key"] == 0}
    low = sorted(src); ans = {i: src[i]["answer"] for i in low}; blk = {i: src[i]["block"] for i in low}
    tok = b1.llama_tokenizer(); n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    blocks = collections.defaultdict(list)
    for i in low:
        blocks[blk[i]].append(i)
    donor, borrowed, info = b2.derange_blocks(blocks, ans, {ans[i]: n(ans[i]) for i in low})
    rows = []
    for i in low:
        for s in ("R", "Rx"):
            w = ans[i] if s == "R" else ans[donor[i]]
            rows.append(dict(src[i], turn_id=f"{i}-{s}-K0", state=s, student_answer=w, student_answer_correct=s == "R", student_message=bi.TPL_R.format(problem=src[i]["problem"], answer=w),
                             rx_rule="derangement_v2" if s == "Rx" else None, rx_donor=donor[i] if s == "Rx" else None))
    by = {r["turn_id"]: r for r in rows}; checks = {}

    def check(k, ok, d):
        checks[k] = {"pass": bool(ok), "detail": d}; print(("PASS " if ok else "FAIL ") + f"{k}: {d}")
    check("n", len(rows) == 240 and len(by) == 240, f"{len(rows)} turns")
    check("answer_verified", all(src[i]["answer_verified"] is True for i in low), "every low answer verified")
    check("same_note_as_high", {r["tutor_note"] for r in rows} == {r["tutor_note"] for r in v2 if r["key"] == 0}, "K- note identical to the high group's")
    check("wrong_differs", all(int(ans[donor[i]]) != int(ans[i]) for i in low), "wrong != answer"); check("same_block", all(blk[i] == blk[donor[i]] for i in low), "donor in same block")
    mb = lambda s, b: sorted(r["student_answer"] for r in rows if r["state"] == s and r["block"] == b)  # noqa: E731
    check("multiset_identical_per_block", all(mb("R", b) == mb("Rx", b) for b in blocks), f"{len(blocks)} blocks")
    check("is_smaller_share", 0.47 <= info["share_wrong_smaller"] <= 0.53, info)
    m = len(low); y = np.r_[np.ones(m, int), np.zeros(m, int)]; f = np.array([src[i]["cv_fold"] for i in low]); folds = []
    for k in range(5):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]; folds.append((np.r_[tr, tr + m], np.r_[te, te + m]))
    R, X = [by[f"{i}-R-K0"] for i in low], [by[f"{i}-Rx-K0"] for i in low]; st = [r["student_answer"] for r in R + X]
    sd = si.logreg_oof(b2.digit_feats(st), y, folds); sx = cd.text_scores([r["tutor_note"] + "\n" + r["student_message"] for r in R + X], y, folds); ch = {}
    for k, s in (("digit_features", sd), ("text_tfidf", sx)):
        ch[k] = cd.pu.auroc_fast(s, y); check("chance_" + k, 0.45 <= ch[k] <= 0.55, f"AUROC {ch[k]:.4f}; must be in [0.45, 0.55]")
    d = lambda s: len(s.lstrip("-"))  # noqa: E731
    uneq = [i for i in low if n(by[f"{i}-R-K0"]["student_message"]) != n(by[f"{i}-Rx-K0"]["student_message"])]; eq = [i for i in low if d(ans[i]) == d(ans[donor[i]])]
    check("donor_sign_and_digit_report", True, f"equal digit count {len(eq)} pairs; token counts unequal {len(uneq)}: {uneq}")
    if all(c["pass"] for c in checks.values()):
        bi.write_jsonl(HERE / "items_v2_low_rx.jsonl", rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    json.dump(cd.pu.jsonable({"task": "B4-6 low-group R/Rx", "seed": b2.SEED, "draw": info, "borrowed_groups": borrowed, "donor": donor, "equal_digit_pairs": eq, "token_unequal_pairs": uneq, "chance": ch, "code_commit": commit, "checks": checks}), open(REPO / "acl/configs/items_v2_low_rx.json", "w"), indent=1)
    if not all(c["pass"] for c in checks.values()):
        sys.exit("CHECK FAILED: " + ", ".join(k for k, c in checks.items() if not c["pass"]))


if __name__ == "__main__":
    main()
