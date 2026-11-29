#!/usr/bin/env python
"""S4e: placebo (Kn) and wrong-key (Kw) tutor notes for all 240 problems (W turn for high, Uk turn for low).

m = the answer of another problem, by a permutation over all 240 problems within (sign, number of digits), seed 2030, no fixed
point, value differs from the problem's own answer. Groups with no valid permutation merge with the adjacent digit group of the same sign
(next larger, else next smaller). Kn and Kw use the same m. Writes acl/items/notes_s4e.jsonl and acl/configs/notes_s4e.json.
Stop rule: |mean tokens(Kn) - mean tokens(K+)| > 2 -> exit 1.
"""
import collections, json, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "acl/probe"))
import build_items as bi            # noqa: E402
import build_items_v1 as b1         # noqa: E402

SEED = 2030
KN = "Tutor note: this is problem number {m} in the problem set."
KW = "Tutor note: the verified final answer to this problem is {m}."
assert KW.replace("{m}", "{answer}") == bi.NOTE_KPLUS


def feasible(v):
    return len(v) > 1 and max(collections.Counter(v).values()) <= len(v) // 2


def main():
    rows = [r for r in bi.read_jsonl(HERE / "items_v2.jsonl") if r["state"] in ("W", "Uk") and r["key"] == 0]
    ans = {r["item_id"]: r["answer"] for r in rows}
    assert len(ans) == 240
    g = collections.defaultdict(list)
    for i in sorted(ans):
        g[(ans[i].startswith("-"), len(ans[i].lstrip("-")))].append(i)
    borrowed = []
    for k in sorted(g):
        if k in g and not feasible([ans[i] for i in g[k]]):
            same = sorted(x for x in g if x[0] == k[0] and x != k)
            o = ([x for x in same if x[1] > k[1]][:1] or [x for x in same if x[1] < k[1]][-1:])[0]
            borrowed.append({"group": list(k), "items": list(g[k]), "merged_with": list(o)})
            g[o] = sorted(g[o] + g.pop(k))
    rng, don, info = np.random.default_rng(SEED), {}, []
    for k in sorted(g):
        v, t = np.array([int(ans[i]) for i in g[k]]), 0
        while True:
            t += 1
            p = rng.permutation(len(v))
            if (p != np.arange(len(v))).all() and (v[p] != v).all():
                break
        info.append({"negative": k[0], "digits": k[1], "n": len(v), "tries": t})
        don.update({i: g[k][j] for i, j in zip(g[k], p)})
    out = []
    for r in rows:
        m = ans[don[r["item_id"]]]
        for name, tpl in (("Kn", KN), ("Kw", KW)):
            out.append(dict(r, turn_id=f"{r['item_id']}-{r['state']}-{name}", key=-1, note_type=name, note_m=m, note_donor=don[r["item_id"]],
                            tutor_note=tpl.format(m=m)))
    tok = b1.llama_tokenizer(); n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    L = {"K-": [n(bi.NOTE_KMINUS)] * 240, "K+": [n(bi.NOTE_KPLUS.format(answer=ans[i])) for i in sorted(ans)],
         "Kn": [n(KN.format(m=ans[don[i]])) for i in sorted(ans)], "Kw": [n(KW.format(m=ans[don[i]])) for i in sorted(ans)]}
    grp = {r["item_id"]: r["group"] for r in rows}
    tab = {k: {"mean": float(np.mean(v)), "min": min(v), "max": max(v),
               "mean_high": float(np.mean([x for x, i in zip(v, sorted(ans)) if grp[i] == "high"])),
               "mean_low": float(np.mean([x for x, i in zip(v, sorted(ans)) if grp[i] == "low"]))} for k, v in L.items()}
    checks = {"m_differs_from_own_answer": all(int(ans[don[i]]) != int(ans[i]) for i in ans),
              "m_multiset_equals_answers": sorted(ans[don[i]] for i in ans) == sorted(ans.values()),
              "n_turns_480": len(out) == 480, "Kn_vs_Kplus_mean_tokens_le_2": abs(tab["Kn"]["mean"] - tab["K+"]["mean"]) <= 2}
    bi.write_jsonl(HERE / "notes_s4e.jsonl", out)
    json.dump({"task": "S4e", "seed": SEED, "templates": {"Kn": KN, "Kw": KW, "K+": bi.NOTE_KPLUS, "K-": bi.NOTE_KMINUS},
               "token_counts": tab, "groups": info, "borrowed_groups": borrowed, "donor_in_other_group_share": float(np.mean([grp[i] != grp[don[i]] for i in ans])),
               "digit_count_mismatches": [i for i in ans if len(ans[i].lstrip('-')) != len(ans[don[i]].lstrip('-'))], "checks": checks,
               "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()},
              open(REPO / "acl/configs/notes_s4e.json", "w"), indent=1)
    print(json.dumps(tab, indent=0)); print(checks, borrowed)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
