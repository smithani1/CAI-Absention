"""P5 (v3b): new easy train problems for missing-information pairs. All 300 easy train problems were tried once (45 pairs passed), so more
pairs need new problems. CPU, data_env, the Big-Math copy already in the cache. Run from the repo root.

  source ~/scratch/acl_env.sh && data_env && HF_HUB_OFFLINE=1 $ACL_PY acl/v2/traindata/sample_pair_problems.py
        -> $S/v3/data/train_problems_extra.jsonl (TP0001 ...), train_problems_extra_meta.json (with the held-out ids)

Same pool, filters and near-duplicate rules as sample_problems.py (functions imported), seed 2043, half cn_k12 and half orca. Two additions:
  - the 400 train problems of train_problems.jsonl are excluded too (row, text, near duplicate), besides every project text;
  - only problems with room for a pair: 5 or more numbers (digits or words), or 45 or more words. On the first 300 this kind passed the two-solve
    27 of 107 times, the rest 18 of 193.
Nothing else is written: train_problems.jsonl, train_rx.csv and heldout_bases.json stay as they are. The new problems are for Uc and Ud only.
"""
import argparse, collections, hashlib, json, pathlib, random, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import sample_problems as SP

SEED, HELD_SEED = 2043, 2046
MIN_NUMBERS, MIN_WORDS = 5, 45


def n_numbers(t):
    return len(SP.NUMBER.findall(t)) + len(SP.NUMBER_WORDS.findall(t))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--out", type=pathlib.Path, default=SP.OUT)
    a = ap.parse_args(); out = a.out / "train_problems_extra.jsonl"
    import build_items as bi, build_items_v1 as b1
    assert not out.exists(), f"{out} exists and is not rewritten"
    old = [json.loads(l) for l in open(SP.OUT / "train_problems.jsonl", encoding="utf-8")]
    texts, rows, files = SP.excluded()
    rows |= set(b1.MALFORMED_CANDIDATES) | {r["bigmath_row"] for r in old}
    texts |= {r["problem"] for r in old}
    seen = SP.Seen()
    for t in sorted(texts):
        seen.add(t)
    pool, total = bi.load_pool()
    for p in pool:
        if p["bigmath_row"] in rows:
            seen.add(p["problem"])
    cand = [p for p in pool if p["published_rate"] >= bi.HIGH_MIN and (n_numbers(p["problem"]) >= MIN_NUMBERS or p["n_words"] >= MIN_WORDS)]
    drops = collections.Counter()
    picked = SP.pick(cand, a.n, seen, random.Random(SEED), rows, drops)
    random.Random(SEED + 1).shuffle(picked)                    # so that a cut-off run holds both sources
    recs = [{"item_id": f"TP{i:04d}", "problem": p["problem"], "answer": p["answer"], "group": "easy", "solve_rate": p["published_rate"], "source": p["source"],
             "block": "train", "bigmath_row": p["bigmath_row"], "domain": p["domain"], "n_words": p["n_words"], "n_numbers": len(SP.NUMBER.findall(p["problem"])),
             "n_number_words": len(SP.NUMBER_WORDS.findall(p["problem"]))} for i, p in enumerate(picked, 1)]
    assert not {r["bigmath_row"] for r in recs} & {r["bigmath_row"] for r in old}
    held = sorted(random.Random(HELD_SEED).sample([r["item_id"] for r in recs], int(a.n * SP.HELD_FRAC)))
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    a.out.mkdir(parents=True, exist_ok=True); out.write_text(body, encoding="utf-8")
    meta = {"seed": SEED, "heldout_seed": HELD_SEED, "heldout": held, "dataset": bi.DATASET, "revision": bi.DATASET_REVISION, "big_math_rows": total,
            "candidates": len(cand), "excluded_texts": len(seen.exact), "excluded_rows": len(rows), "walked_past": dict(drops), "n": len(recs),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "commit": subprocess.run(["git", "-C", str(SP.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    (a.out / "train_problems_extra_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "heldout"}, indent=1))


if __name__ == "__main__":
    main()
