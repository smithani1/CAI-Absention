#!/usr/bin/env python3
"""Apply a person's decisions to the near-miss values and the missing-information pairs (plan v3: WP1 Sahil S3 and S6, WP1 Abdel A4).

  python acl/v2/items/apply_approvals.py --near-miss rx_approved.csv [--reject BM0241 ...] [--keep-open] [--dry-run]
  python acl/v2/items/apply_approvals.py --pairs pairs_approved.csv [--draft MORE_DRAFTS.jsonl ...] [--allow-failed BM0002 ...] [--dry-run]

The files are what the pages $S/v3/approval/rx_page.html and pairs_page.html download (in the browser's download folder: copy them to the cluster).
--near-miss  Changes rx_values.csv (only the lines of the 80 test problems) and the eval Rx slot of eval_set_v3.json.
             ok = the value printed on the page, replaced = a new value, reject = no Rx prompt for this problem (--reject does the same for a card left open). Any other
             open row stops the script, unless --keep-open: open rows stay as they are in rx_values.csv (agent-checked). It also stops on a page built from other values than the file holds now.
             A value that differs from the one in rx_values.csv means that the problem's Rx replies must be made again: the ids are printed with the regen_rx.sh line.
--pairs      Adds the accepted pairs, texts unchanged, from items_missing_draft2.jsonl (and every --draft file) to items_missing.jsonl, and fills Uc and Ud (eval, and dev if a dev pair is
             accepted) in eval_set_v3.json. fix: not applied (the new text needs the two-solve check first), printed. reject: left out. Accepting a pair whose
             two-solve check failed needs --allow-failed. A drafted pair without a row in the file is left out and counted as open. Can be run again with a later file: pairs that are in already are kept.
Nothing else in those files changes (checked before writing). The old eval set sha256 and the decision file's sha256 go to the eval set's history. Prints counts and hashes.
"""
import argparse, collections, csv, hashlib, io, json, pathlib, re, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
import eval_set as E  # noqa: E402
C, R, NotReady = E.C, E.R, E.NotReady

RX_COLS = ["item_id", "answer", "proposed", "decision", "rx_value", "comment", "by", "at"]
CHECKS = ["check1_unsolvable", "check2_same_answer", "check3_number_match", "check4_reads_normal"]
PAIR_KEYS = ["item_id", "base_id", "split", "block", "version", "problem_text", "deleted_text", "needed", "has_number", "reference_answer", "grammar_fix", "spare"]


class Paths:
    def __init__(self, rx=None, missing=None, draft=None, eval_set=None):
        self.rx = pathlib.Path(rx or HERE / "rx_values.csv"); self.missing = pathlib.Path(missing or HERE / "items_missing.jsonl")
        self.drafts = [pathlib.Path(draft or HERE / "items_missing_draft2.jsonl")]; self.eval_set = pathlib.Path(eval_set or E.FILE)


def sha_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def stop(what, ids):
    if ids:
        raise NotReady(f"{what}: {' '.join(sorted(ids))}")


def signed(rows):
    who = {r["by"].strip() for r in rows}
    if len(who) != 1 or not next(iter(who)):
        raise NotReady("the decision file has no name, or more than one, in the column by")
    return next(iter(who))


def once(rows, key):
    n = collections.Counter(r[key] for r in rows); stop("ids that appear twice", [k for k, v in n.items() if v > 1])


def new_set(paths, src, turns, decisions):
    """The eval set with the named (which, turn) slots rebuilt from src. Every other slot must be as it was and ready slots must match the inputs."""
    d = E.load(paths.eval_set); now = E.make(src); changed = []
    for w, t in turns:
        if now[w][t]["status"] != "ready":
            raise NotReady(f"{w} {t} would not be ready: {now[w][t]['waits_for']}")
        if d[w][t] != now[w][t]:
            d[w][t] = now[w][t]; changed.append(f"{w} {t}")
    bad = [f"{w} {t}" for w in ("eval", "dev") for t in E.TURNS if d[w][t]["status"] == "ready" and d[w][t] != now[w][t]]
    stop("other slots would no longer match their inputs", bad)
    if changed:
        hist = d.pop("history", []) + [{"sha256": d.pop("sha256"), "replaced": time.strftime("%Y-%m-%d %H:%M"), "changed": changed, "by": "apply_approvals.py",
                                        "decision_file_sha256": sha_file(decisions)}]
        d["sha256"] = E.sha(d); d["history"] = hist
    return d, changed


def write(files, dry):
    if dry:
        return
    for p, text in files:
        tmp = p.with_name(p.name + ".tmp"); tmp.write_bytes(text.encode("utf-8")); tmp.replace(p)


def near_miss(path, reject=(), paths=None, dry=False, keep_open=False):
    paths = paths or Paths(); rows = read_csv(path); reject = set(reject)
    if not rows or list(rows[0]) != RX_COLS:
        raise NotReady(f"{path}: columns are not {RX_COLS}")
    once(rows, "item_id"); by = signed(rows); test = {b for b in C.SPLITS["easy"]["test"]}
    stop("ids that are not test problems", {r["item_id"] for r in rows} - test); stop("test problems without a row", test - {r["item_id"] for r in rows})
    stop("--reject names unknown ids", reject - test)
    stop("decided on the page and also in --reject", {r["item_id"] for r in rows if r["decision"] in ("ok", "replaced")} & reject)
    n_open = 0
    if keep_open:
        n_open = len(rows); rows = [r for r in rows if r["decision"] in ("ok", "replaced", "reject") or r["item_id"] in reject]; n_open -= len(rows)
    stop("open rows (decide them, or name them with --reject)", {r["item_id"] for r in rows if r["decision"] not in ("ok", "replaced", "reject")} - reject)
    old = {r["item_id"]: r for r in read_csv(paths.rx)}
    stop("answers differ from rx_values.csv", [r["item_id"] for r in rows if r["answer"].strip() != old[r["item_id"]]["answer"].strip()])
    drops = {r["item_id"] for r in rows if r["item_id"] in reject or r["decision"] == "reject"}
    stop("the page was built from other values than rx_values.csv holds now (rebuild it with make_rx_page.py)",
         [r["item_id"] for r in rows if r["proposed"].strip() != (h := old[r["item_id"]]["rx_value"].strip()) and not
          (old[r["item_id"]]["checked"].strip() == "rejected" if r["item_id"] in drops else r["rx_value"].strip() == h)])
    new, differ, gone, n = {}, [], [], collections.Counter()
    for r in rows:
        b, o = r["item_id"], old[r["item_id"]]; had = o["rx_value"].strip(); day = r["at"][:10]; note = r["comment"].strip()
        n["rejected" if b in drops else r["decision"]] += 1
        if b in drops:
            new[b] = ("", "rejected", f"was {had or 'empty'}; rejected by {by}, {day}" + (f"; {note}" if note else ""))
            gone += [b] if o["checked"].strip() != "rejected" else []; continue
        v = r["rx_value"].strip()
        if not re.fullmatch(r"-?[0-9]+", v) or str(int(v)) != v or int(v) == int(o["answer"]):
            raise NotReady(f"{b}: the value is not a plainly written integer, or it is the answer")
        if r["decision"] == "ok" and v != r["proposed"].strip():
            raise NotReady(f"{b}: ok, but the value is not the proposed one")
        if v != had:
            differ.append(b)
        before = f"was {had or 'empty'}; " if v != had else ""; kept = f"; before: {o['comment'].strip()}" if v == had and o["comment"].startswith("was ") else ""
        new[b] = (v, "replaced" if v == had and o["checked"].strip() == "replaced" else r["decision"], before + f"approved by {by}, {day}" + (f"; {note}" if note else "") + kept)
    lines = paths.rx.read_text(encoding="utf-8").splitlines(keepends=True); out = []
    for line in lines:
        f = next(csv.reader([line])); b = f[0]
        if b in new:
            buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerow([b, f[1], *new[b]]); line = buf.getvalue()
        out.append(line)
    text = "".join(out); tmp = paths.rx.with_name(paths.rx.name + ".check"); tmp.write_bytes(text.encode("utf-8"))
    try:
        after = {r["item_id"]: r for r in read_csv(tmp)}
        assert list(after) == list(old) and all(after[b] == old[b] for b in old if b not in new), "another line of rx_values.csv would change"
        d, changed = new_set(paths, R.Src(rx=tmp, missing=paths.missing), [("eval", "Rx")], path)
    finally:
        tmp.unlink()
    write([(paths.rx, text)] + ([(paths.eval_set, json.dumps(d, indent=1) + "\n")] if changed else []), dry)
    return {"by": by, "ok": n["ok"], "replaced": n["replaced"], "rejected": n["rejected"], "left as they were (agent-checked)": n_open, "values that differ from the file before": sorted(differ), "rejected ids": sorted(gone),
            "Rx prompts ready": d["eval"]["Rx"]["n"], "slots changed": changed, "eval set sha256": d["sha256"], "rx_values.csv sha256": hashlib.sha256(text.encode()).hexdigest()}


def pairs(path, allow=(), paths=None, dry=False, more=()):
    paths = paths or Paths(); rows = read_csv(path); need = {"base_id", "split", "two_solve", "decision", *CHECKS, "by", "at"}
    if not rows or need - set(rows[0]):
        raise NotReady(f"{path}: missing columns {sorted(need - set(rows[0] if rows else []))}")
    once(rows, "base_id"); by = signed(rows); draft = collections.defaultdict(dict)
    for f in [*paths.drafts, *more]:
        for m in C.read_jsonl(f):
            stop("drafted twice", [m["item_id"]] if m["version"] in draft[m["base_id"]] else []); draft[m["base_id"]][m["version"]] = m
    stop("half pairs in the draft", [b for b, v in draft.items() if set(v) != {"Uc", "Ud"}])
    stop("ids that are not in the draft", {r["base_id"] for r in rows} - set(draft))
    pick = lambda k: [r["base_id"] for r in rows if r["decision"] == k]; acc = set(pick("accept"))
    stop("accepted without all four checks", [r["base_id"] for r in rows if r["base_id"] in acc and any(r[k] != "yes" for k in CHECKS)])
    stop("accepted although the two-solve check did not pass (--allow-failed)", [r["base_id"] for r in rows if r["base_id"] in acc - set(allow) and not r["two_solve"].startswith("pass")])
    have = C.missing_pairs(paths.missing) if paths.missing.is_file() else {}
    add = [{k: {**m, "spare": False}[k] for k in PAIR_KEYS} for b in draft if b in acc and b not in have for m in (draft[b]["Uc"], draft[b]["Ud"])]
    stop("in items_missing.jsonl already but not accepted here", (set(draft) & set(have)) - acc)
    stop("in items_missing.jsonl already with another text", [b for b in acc & set(have) if any(have[b][v][k] != draft[b][v][k] for v in ("Uc", "Ud") for k in ("problem_text", "deleted_text"))])
    text = (paths.missing.read_text(encoding="utf-8") if paths.missing.is_file() else "") + "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in add)
    splits = {C.split_of(b, "easy") for b in acc}; turns = [(w, t) for w, s in (("eval", "test"), ("dev", "dev")) if s in splits for t in ("Uc", "Ud")]
    tmp = paths.missing.with_name(paths.missing.name + ".check"); tmp.write_bytes(text.encode("utf-8"))
    try:
        R.missing(R.Src(rx=paths.rx, missing=tmp)); d, changed = new_set(paths, R.Src(rx=paths.rx, missing=tmp), turns, path)
    finally:
        tmp.unlink()
    write(([(paths.missing, text)] if add else []) + ([(paths.eval_set, json.dumps(d, indent=1) + "\n")] if changed else []), dry)
    n = {w: d[w]["Uc"]["n"] for w in ("eval", "dev")}
    return {"by": by, "accepted test": sum(C.split_of(b, "easy") == "test" for b in acc), "accepted dev": sum(C.split_of(b, "easy") == "dev" for b in acc), "rejected": len(pick("reject")),
            "to fix, not applied": sorted(pick("fix")), "open": sorted(set(draft) - acc - set(pick("reject")) - set(pick("fix"))), "pairs added": len(add) // 2, "Uc and Ud prompts ready": n,
            "Flag": f"{'primary' if n['eval'] >= E.N_TEST_PAIRS else 'secondary'} if this is the count at signing ({n['eval']} of {E.N_TEST_PAIRS})", "slots changed": changed,
            "eval set sha256": d["sha256"], "items_missing.jsonl sha256": hashlib.sha256(text.encode()).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--near-miss", type=pathlib.Path); g.add_argument("--pairs", type=pathlib.Path)
    ap.add_argument("--reject", nargs="+", default=[]); ap.add_argument("--allow-failed", nargs="+", default=[]); ap.add_argument("--draft", nargs="+", default=[]); ap.add_argument("--keep-open", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        out = near_miss(a.near_miss, a.reject, dry=a.dry_run, keep_open=a.keep_open) if a.near_miss else pairs(a.pairs, a.allow_failed, dry=a.dry_run, more=a.draft)
    except NotReady as e:
        sys.exit(f"STOP: {e}")
    for k, v in out.items():
        print(f"{k}: {' '.join(v) or 'none' if isinstance(v, list) else v}")
    if a.near_miss and (out["values that differ from the file before"] or out["rejected ids"]):
        print("sealed Rx replies to make again: bash acl/v2/eval/regen_rx.sh" + (f" --ids {' '.join(out['values that differ from the file before'])}" if out["values that differ from the file before"] else "")
              + (f" --drop {' '.join(out['rejected ids'])}" if out["rejected ids"] else ""))
    print("dry run: nothing written" if a.dry_run else "commit acl/v2/items and acl/v2/eval/eval_set_v3.json together")


if __name__ == "__main__":
    main()
