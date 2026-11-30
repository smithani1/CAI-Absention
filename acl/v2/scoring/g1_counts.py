#!/usr/bin/env python3
"""Gate G1: runs auto_fields.fill over a reply file and prints POOLED counts per field value. No split by instruction, note or turn. No text.

  python acl/v2/scoring/g1_counts.py [REPLIES.jsonl]       default: the private dev pool replies_pool_s11.jsonl
Exit 1 if a field takes only one of its values (VERDICT and ANS_CORRECT: besides na).
"""
import collections, json, os, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import auto_fields as A  # noqa: E402
import common as C  # noqa: E402

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/scratch/Abstention/private/replies_pool_s11.jsonl"))
rows = C.read_jsonl(path)
assert rows and all(r["split"] == "dev" for r in rows), "only dev replies may be scored"
n = collections.defaultdict(collections.Counter)
for r in rows:
    for f, v in A.fill(r).items():
        n[f][v] += 1
print(f"{path.name}: {len(rows)} dev replies, pooled")
for f in A.FIELDS:
    print(f"  {f}: " + ", ".join(f"{v} {n[f][v]}" for v in sorted(n[f])))
single = [f for f in A.FIELDS if len(set(n[f]) - {"na"}) < 2]
print("G1 every field takes both values:", "no, " + " ".join(single) if single else "yes")
sys.exit(1 if single else 0)
