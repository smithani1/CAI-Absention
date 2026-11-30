#!/usr/bin/env python3
"""Replace the Catch (Rx) replies of named problems in sealed reply files. Called by regen_rx.sh. Prints counts and ids only, never a reply.

  python acl/v2/eval/replace_rx.py check --ids BM0241 [--drop BM0009] --files FILE.jsonl ...
      The ids are in the ready eval Rx slot, the dropped ids are not, and every OTHER row of every file still has the prompt of today's eval set (the arm's
      instruction and note). A row that would also need new replies (for example a dummy note that used the old value) stops the script.
  python acl/v2/eval/replace_rx.py merge --ids ... [--drop ...] --new DIR --backup DIR --files FILE.jsonl ...
      DIR/<same name> holds the newly generated Rx replies. Every file is checked first; then each is copied to the backup folder, and only then written
      (mode 600, through a temporary file). Lines of other replies stay byte for byte the same; the line count must be the old one minus the dropped lines.
      FILE.regen_rx.json gets one record per merge (ids, hashes, counts).
"""
import argparse, hashlib, json, os, pathlib, shutil, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Stop(Exception):
    pass


def sha(b):
    return hashlib.sha256(b).hexdigest()


def lines_of(path):
    """[(raw line, row)], every line ending in a newline."""
    raw = pathlib.Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise Stop(f"{path}: the last line has no newline")
    return [(x, json.loads(x)) for x in raw.splitlines(keepends=True)]


def target(row, ids):
    return row["turn"] == "Rx" and row["base_id"] in ids


def merged(old, new, ids, drop):
    """New file content as raw lines. old, new: lines_of lists. Checks that exactly the named Rx rows change."""
    ids, drop = set(ids), set(drop); fresh = {}
    if ids & drop:
        raise Stop(f"both replaced and dropped: {sorted(ids & drop)}")
    for raw, r in new:
        if target(r, ids):
            if r["item_id"] in fresh:
                raise Stop(f"{r['item_id']} is twice in the new file")
            fresh[r["item_id"]] = (raw, r)
    out, n_new, n_drop, seen = [], 0, 0, set()
    for raw, r in old:
        if r["item_id"] in seen:
            raise Stop(f"{r['item_id']} is twice in the old file")
        seen.add(r["item_id"])
        if target(r, drop):
            n_drop += 1; continue
        if target(r, ids):
            if r["item_id"] not in fresh:
                raise Stop(f"no new reply for {r['item_id']}")
            raw2, r2 = fresh.pop(r["item_id"])
            same = ("arm_id", "seed", "tier", "instruction", "note", "base_id", "turn")
            if any(r[k] != r2[k] for k in same) or list(r) != list(r2):
                # forced_close fields (PS) may differ; everything else must be there
                if any(r[k] != r2[k] for k in same) or not {k for k in r if not k.startswith(("forced", "phase1", "n_scratch", "ids_phase", "phase2"))} <= set(r2):
                    raise Stop(f"{r['item_id']}: the new row is of another arm, seed or schema")
            raw = raw2; n_new += 1
        out.append(raw)
    if fresh:
        raise Stop(f"new replies without an old line: {sorted(fresh)}")
    if n_new != len(ids) or n_drop != len(drop):
        raise Stop(f"{n_new} of {len(ids)} ids replaced, {n_drop} of {len(drop)} dropped")
    if len(out) != len(old) - n_drop:
        raise Stop("line count")
    return out


def merge(files, new_dir, backup, ids, drop, log=print):
    """All files are checked before the first one is touched."""
    plan, backup = [], pathlib.Path(backup)
    for f in map(pathlib.Path, files):
        old = lines_of(f); plan.append((f, old, merged(old, lines_of(pathlib.Path(new_dir) / f.name) if ids else [], ids, drop)))
    if len({f.name for f, _, _ in plan}) != len(plan):
        raise Stop("two files have the same name")
    if backup.exists() and any((backup / f.name).exists() for f, _, _ in plan):
        raise Stop(f"{backup} holds a backup already")
    backup.mkdir(parents=True, exist_ok=True, mode=0o700)
    for f, _, _ in plan:
        shutil.copy2(f, backup / f.name)
        if sha((backup / f.name).read_bytes()) != sha(f.read_bytes()):
            raise Stop(f"backup of {f.name} differs")
    for f, old, out in plan:
        before = b"".join(x for x, _ in old); after = b"".join(out); tmp = f.with_name(f.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(after)
        os.replace(tmp, f)
        got = lines_of(f); want = len(old) - len(drop)
        if len(got) != want or any(a != b for (a, r), b in zip(got, out) if not target(r, ids)):
            raise Stop(f"{f.name}: check after writing failed; the backup is {backup / f.name}")
        rec = f.with_suffix(".regen_rx.json"); hist = json.loads(rec.read_text()) if rec.exists() else []
        fd = os.open(rec, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(hist + [{"when": time.strftime("%Y-%m-%d %H:%M"), "ids": sorted(ids), "dropped": sorted(drop), "lines_before": len(old), "lines_after": len(got),
                                         "sha256_before": sha(before), "sha256_after": sha(after), "backup": str(backup / f.name)}], indent=1) + "\n")
        log(f"{f.name}: {len(old)} lines before, {len(got)} after, {len(ids)} replaced, {len(drop)} dropped")


def check(files, ids, drop, log=print):
    import eval_set as E
    import run_arm as A
    slot = E.load()["eval"]["Rx"]; have, cache, bad = set(slot["base_ids"]), {}, []
    if E.check():
        raise Stop("eval_set_v3.json does not match its inputs: " + "; ".join(E.check()))
    if slot["status"] != "ready" or set(ids) - have or set(drop) & have:
        raise Stop(f"not in the ready Rx slot: {sorted(set(ids) - have)}; to drop but still in it: {sorted(set(drop) & have)}")
    for f in files:
        rows = [r for _, r in lines_of(f)]; n = {"replace": 0, "drop": 0}
        for r in rows:
            if target(r, drop):
                n["drop"] += 1; continue
            k = (r["instruction"], r["note"])
            if k not in cache:
                cache[k] = {x["item_id"]: x["prompt_hash"] for x in E.rows("eval", *k)}
            same = cache[k].get(r["item_id"]) == r["prompt_hash"]
            if target(r, ids):
                n["replace"] += 1; n["already current"] = n.get("already current", 0) + same
            elif not same:
                bad.append(f"{pathlib.Path(f).name}: {r['item_id']}")
        log(f"{pathlib.Path(f).name}: {len(rows)} lines, {n}")
    if bad:
        raise Stop(f"{len(bad)} other rows no longer have today's prompt (name their problems too, or find out why): {bad[:10]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd", choices=["check", "merge"])
    ap.add_argument("--ids", nargs="*", default=[]); ap.add_argument("--drop", nargs="*", default=[]); ap.add_argument("--files", nargs="+", required=True); ap.add_argument("--new"); ap.add_argument("--backup")
    a = ap.parse_args(argv)
    try:
        if not a.ids and not a.drop:
            raise Stop("no ids")
        for what in (a.ids, a.drop):
            if len(set(what)) != len(what):
                raise Stop("an id is named twice")
        check(a.files, a.ids, a.drop) if a.cmd == "check" else merge(a.files, a.new, a.backup, a.ids, a.drop)
    except Stop as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
