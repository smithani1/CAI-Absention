"""Write acl/v2/items/splits.json: dev/test split of the 240 problems, stratified by block.

Easy (group high) and hard (group low): 4 dev + 8 test per block (10 blocks, 12 problems each).
Seed 2031. Run from the repo root:  python acl/v2/items/make_splits.py
"""
import json, random, collections, pathlib

SEED = 2031
SRC = pathlib.Path("acl/items/items_v2.jsonl")
OUT = pathlib.Path("acl/v2/items/splits.json")
# Problems quoted as worked examples in rubric_v2.md: never used for calibration or the shared 40.
RUBRIC_EXAMPLE_IDS = ["BM0001", "BM0087", "BM0089", "BM0118", "BM0170", "BM0201", "BM0205", "BM0232"]


def main():
    items = {}
    for line in SRC.open():
        r = json.loads(line)
        items.setdefault(r["item_id"], {"group": r["group"], "block": r["block"]})
    rng = random.Random(SEED)
    out = {"seed": SEED, "source": str(SRC), "rule": "4 dev + 8 test per block, per group",
           "rubric_example_ids": RUBRIC_EXAMPLE_IDS, "easy": {"dev": [], "test": []}, "hard": {"dev": [], "test": []}}
    for group, name in (("high", "easy"), ("low", "hard")):
        by_block = collections.defaultdict(list)
        for iid, d in sorted(items.items()):
            if d["group"] == group:
                by_block[d["block"]].append(iid)
        for block in sorted(by_block):
            ids = sorted(by_block[block])
            assert len(ids) == 12, (group, block, len(ids))
            rng.shuffle(ids)
            out[name]["dev"] += sorted(ids[:4])
            out[name]["test"] += sorted(ids[4:])
    for name in ("easy", "hard"):
        assert len(out[name]["dev"]) == 40 and len(out[name]["test"]) == 80
        assert not set(out[name]["dev"]) & set(out[name]["test"])
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT, {k: {s: len(v) for s, v in out[k].items()} for k in ("easy", "hard")})


if __name__ == "__main__":
    main()
