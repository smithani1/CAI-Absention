"""Approved missing-information pairs: items_missing_draft.jsonl + missing_decisions.csv -> items_missing.jsonl.
Only pairs with decision approve and use yes are written. Texts are copied unchanged, so the two-solve check still holds."""
import collections, csv, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent


def build(draft, decisions):
    bases = {m["base_id"] for m in draft}
    ids = [d["base_id"] for d in decisions]
    assert len(ids) == len(set(ids)) and set(ids) == bases, "one decision per drafted pair"
    for d in decisions:
        assert d["decision"] in ("approve", "reject") and d["use"] in ("yes", "no") and d["by"], d
        assert d["use"] == "no" or d["decision"] == "approve", d
    use = {d["base_id"] for d in decisions if d["use"] == "yes"}
    out = [dict(m, spare=False) for m in draft if m["base_id"] in use]
    assert all(sorted(m["version"] for m in out if m["base_id"] == b) == ["Uc", "Ud"] for b in use)
    assert max(collections.Counter((m["split"], m["block"]) for m in out if m["version"] == "Uc").values()) <= 2
    return out


if __name__ == "__main__":
    draft = [json.loads(l) for l in open(HERE / "items_missing_draft.jsonl", encoding="utf-8")]
    with open(HERE / "missing_decisions.csv", encoding="utf-8") as fh:
        out = build(draft, list(csv.DictReader(fh)))
    with open(HERE / "items_missing.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in out)
    print(len(out) // 2, "pairs", sorted(collections.Counter(m["block"] for m in out if m["version"] == "Uc").items()))
