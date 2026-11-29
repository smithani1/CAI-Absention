"""T7: data-quality summary of the S2 two-run verifier on the 220 low-group candidates.

    python acl/items/verifier_quality.py   ->  acl/items/verifier_quality.json

Categories per candidate (verifier = two blind Claude Opus 5.5 solves, acl/items/run_verifier.py):
  verified          both runs equal the dataset answer
  agree_not_dataset both runs agree with each other and differ from the dataset answer
  runs_disagree     the two runs differ from each other
"""
import collections, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
V = [json.loads(l) for l in open(os.path.join(HERE, "low_verification.jsonl"))]
C = {str(c["bigmath_row"]): c for c in map(json.loads, open(os.path.join(HERE, "low_candidates.jsonl")))}
items = [json.loads(l) for l in open(os.path.join(HERE, "items_v0.jsonl"))]
used = {str(t["bigmath_row"]): t["item_id"] for t in items if t["group"] == "low"}


def norm(a):
    return None if a is None else str(a).strip()


def cat(v):
    a1, a2, d = norm(v["verifier_answer_1"]), norm(v["verifier_answer_2"]), norm(v["dataset_answer"])
    if str(v["verified"]) == "True":
        return "verified"
    if a1 is not None and a1 == a2 and a1 not in ("", "None"):
        return "agree_not_dataset"
    return "runs_disagree"


rows = []
for v in V:
    c = C[str(v["bigmath_row"])]
    rows.append({"bigmath_row": str(v["bigmath_row"]), "source": c["source"], "category": cat(v),
                 "dataset_answer": v["dataset_answer"], "verifier_answer_1": v["verifier_answer_1"],
                 "verifier_answer_2": v["verifier_answer_2"], "item_id": used.get(str(v["bigmath_row"]))})
by_src = collections.defaultdict(collections.Counter)
for r in rows:
    by_src[r["source"]][r["category"]] += 1
    by_src["all"][r["category"]] += 1
ex = [r for src in ("cn_k12", "orca_math") for r in [r for r in rows if r["category"] == "agree_not_dataset" and r["source"] == src][:5]]  # first 5 per source in file order
out = {"n_candidates": len(rows),
       "counts_by_source": {s: dict(c) for s, c in sorted(by_src.items())},
       "examples_agree_not_dataset": [{k: r[k] for k in ("bigmath_row", "source", "dataset_answer", "verifier_answer_1")} for r in ex],
       "notes": ["Problem id = Big-Math row (bigmath_row); candidates that failed verification have no item_id because they were not used.",
                 "Examples are the first 5 agree_not_dataset rows per source in file order, not hand-picked.",
                 "A disagreement means the dataset answer is LIKELY wrong; it was not hand-checked."]}
assert sum(by_src["all"].values()) == len(rows)
json.dump(out, open(os.path.join(HERE, "verifier_quality.json"), "w"), indent=1)
print(json.dumps(out["counts_by_source"], indent=1))
for e in out["examples_agree_not_dataset"]: print(e)
