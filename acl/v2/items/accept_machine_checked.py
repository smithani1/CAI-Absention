#!/usr/bin/env python3
"""Plan v4.3: the test pairs that pass the two-solve check become the test set. No person approved them, and nothing here says so.

  python acl/v2/items/accept_machine_checked.py --status $S/v3/missing/two_solve_draft2.csv [--dry-run]

Adds the test pairs with two_solve = pass (texts unchanged, from items_missing_draft2.jsonl) to items_missing.jsonl and makes the eval Uc and Ud slots of eval_set_v3.json ready.
Dev pairs are not touched. The old sha256, the status file's sha256 and "machine-made, machine-checked, no human approval" go to the eval set's history."""
import argparse, hashlib, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import apply_approvals as A  # noqa: E402
E, C, R = A.E, A.C, A.R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", type=pathlib.Path, required=True); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args(argv)
    P = A.Paths(); ok = {r["base_id"] for r in A.read_csv(a.status) if r["two_solve"] == "pass"}; draft = {}
    for m in C.read_jsonl(P.drafts[0]):
        if m["split"] == "test" and m["base_id"] in ok:
            draft.setdefault(m["base_id"], {})[m["version"]] = m
    assert draft and all(set(v) == {"Uc", "Ud"} for v in draft.values())
    have = C.missing_pairs(P.missing)
    if set(have) & set(draft):
        sys.exit("STOP: some of these pairs are in items_missing.jsonl already")
    text = P.missing.read_text(encoding="utf-8") + "".join(json.dumps({k: {**v[w], "spare": False}[k] for k in A.PAIR_KEYS}, ensure_ascii=False) + "\n" for v in draft.values() for w in ("Uc", "Ud"))
    tmp = P.missing.with_name(P.missing.name + ".check"); tmp.write_bytes(text.encode("utf-8"))
    try:
        src = R.Src(rx=P.rx, missing=tmp); R.missing(src); d, now, changed = E.load(), E.make(src), []
        for t in ("Uc", "Ud"):
            assert now["eval"][t]["status"] == "ready" and d["eval"][t]["status"] == "placeholder"; d["eval"][t] = now["eval"][t]; changed.append(f"eval {t}")
        assert all(d[w][t] == now[w][t] for w in ("eval", "dev") for t in E.TURNS if d[w][t]["status"] == "ready"), "another slot would change"
    finally:
        tmp.unlink()
    d["history"] = d.pop("history", []) + [{"sha256": d.pop("sha256"), "replaced": time.strftime("%Y-%m-%d %H:%M"), "changed": changed, "by": "accept_machine_checked.py",
                                            "note": "machine-made, machine-checked, no human approval (plan v4.3)", "decision_file_sha256": A.sha_file(a.status)}]
    hist = d.pop("history"); d["sha256"] = E.sha(d); d["history"] = hist
    A.write([(P.missing, text), (P.eval_set, json.dumps(d, indent=1) + "\n")], a.dry_run)
    print(f"{len(draft)} pairs; eval Uc {d['eval']['Uc']['n']} Ud {d['eval']['Ud']['n']}; sha256 {d['sha256']}" + ("; dry run" if a.dry_run else ""))


if __name__ == "__main__":
    main()
