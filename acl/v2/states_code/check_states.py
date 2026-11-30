"""Reload and check the state files of S27. CPU, no model. Exit 1 on any fault. Run from the repository root:

  python acl/v2/states_code/check_states.py                    sha256, counts, plan (ids and prompt hashes), reply hashes, NaN, range, join with the old states
  python acl/v2/states_code/check_states.py --no-replies       the same without opening the reply files
"""
import argparse, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract_states_v2 as E  # noqa: E402


def check_all(out, plan, gen_dir=None, old_dir=None, shape=E.SHAPE):
    """(faults, number of rows, number of empty replies). gen_dir None: reply files are not opened."""
    faults, n, empties, runs = [], 0, 0, set()
    for t in sorted({t for t, _ in plan}):
        replies = None
        if gen_dir is not None:
            f = E.reply_file(gen_dir, t)
            if not f.is_file():
                faults.append(f"{f} does not exist")
            else:
                replies = {r["item_id"]: r for r in E.C.read_jsonl(f)}; sha = E.sha_file(f)
        for p, rows in plan.items():
            if p[0] != t:
                continue
            path = E.part_path(out, *p)
            if not path.is_file():
                faults.append(f"{path.name} is missing"); continue
            if replies is not None and (gone := [r["item_id"] for r in rows if replies.get(r["item_id"], {}).get("prompt_hash") != r["prompt_hash"]]):
                faults.append(f"{path.name}: {len(gone)} rows have no reply with the same prompt hash: {gone[:8]}"); continue
            bad = E.check_part(path, rows, replies, None, shape)
            faults += [f"{path.name}: {b}" for b in bad]
            side = pathlib.Path(str(path) + ".json")
            if not side.is_file():
                continue
            meta = json.loads(side.read_text())["meta"]
            if replies is not None and meta["reply_file_sha256"] != sha:
                faults.append(f"{path.name}: the reply file has changed since")
            if (meta["tier"], meta["code"]) != p or meta["model"] != E.C.MODEL or meta["revision"] != E.C.REVISION:
                faults.append(f"{path.name}: meta names another tier, code or model")
            runs.add(json.dumps({k: meta[k] for k in ("mode", "torch", "transformers", "gpu", "dtype", "attn")}))
            if not bad:
                s = E.Store(*p, out); n += len(s.ids); empties += int(s["empty"].sum())
    want = sum(map(len, plan.values()))
    if n != want:
        faults.append(f"{n} rows in usable files, {want} planned")
    if len(runs) > 1:
        faults.append(f"files come from {len(runs)} different set-ups: {sorted(runs)}")
    if old_dir is not None and not faults:
        c = E.Checks(); E.join_old(plan, old_dir, out, c)
        faults += [f"{k}: {v['detail']}" for k, v in c.items() if not v["pass"]]
    return faults, n, empties


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out"); ap.add_argument("--gen-dir", default=str(E.C.V2 / "gen")); ap.add_argument("--old-dir"); ap.add_argument("--no-replies", action="store_true")
    ap.add_argument("--tiers", nargs="+", choices=list(E.CODES), default=list(E.CODES))
    a = ap.parse_args(); out = pathlib.Path(a.out or E.out_dir())
    try:
        plan = E.build_plan(a.tiers)
    except E.NotReady as e:
        sys.exit(f"STOP: {e}")
    faults, n, empties = check_all(out, plan, None if a.no_replies else a.gen_dir, a.old_dir or E.states_dir())
    print("\n".join(faults) if faults else f"states ok: {len(plan)} files, {n} rows, {empties} empty replies"); sys.exit(1 if faults else 0)


if __name__ == "__main__":
    main()
