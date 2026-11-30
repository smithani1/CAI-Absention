"""replace_rx.py on invented sealed files. No real file is opened. Run from the repo root: $ACL_PY acl/v2/tests/test_replace_rx.py"""
import json, os, pathlib, stat, sys, tempfile
sys.path.insert(0, "acl/v2/eval")
import replace_rx as X
N, FAILS = [0], []


def ok(cond, msg):
    N[0] += 1; print(("PASS " if cond else "FAIL ") + msg)
    if not cond: FAILS.append(msg)


def stops(f, msg, word):
    try:
        f(); ok(False, msg)
    except X.Stop as e:
        ok(word in str(e), msg + ("" if word in str(e) else f" (said: {e})"))


T = pathlib.Path(tempfile.mkdtemp())
def row(b, t="Rx", text="old", **k): return {"item_id": f"{b}-{t}-K0-P1", "base_id": b, "turn": t, "instruction": "P1", "note": "K0", "seed": 11, "tier": "v3eval", "reply_raw": text + " é", "arm_id": "P1", **k}
def put(d, name, rows): d.mkdir(parents=True, exist_ok=True); p = d / name; p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"); os.chmod(p, 0o600); return p
B = [f"BM{i:04d}" for i in range(1, 9)]; say = []
def world(k):
    d = T / k; fs = [put(d / "sealed", f"{a}_s11.jsonl", [row(b, "W") for b in B] + [row(b) for b in B]) for a in ("P0", "P1")]
    for f in fs: put(d / "new", f.name, [row(b, text="new") for b in B])
    return d, fs


d, fs = world("a"); old = [f.read_bytes() for f in fs]; X.merge(fs, d / "new", d / "backup", [B[2], B[5]], [], say.append)
for f, o in zip(fs, old):
    a, b = o.splitlines(), f.read_bytes().splitlines(); diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    ok(len(a) == len(b) == 16 and diff == [10, 13] and all(json.loads(b[i])["reply_raw"].startswith("new") for i in diff) and (d / "backup" / f.name).read_bytes() == o and stat.S_IMODE(os.stat(f).st_mode) == 0o600, f"{f.name}: only the named Rx lines change, W of the same problem stays, backup equal, mode 600")
r = json.loads(fs[0].with_suffix(".regen_rx.json").read_text()); ok(len(r) == 1 and r[0]["lines_before"] == r[0]["lines_after"] == 16 and r[0]["sha256_before"] == X.sha(old[0]) and not list((d / "sealed").glob("*.tmp")), "a record is kept, no temporary file"); ok(all("new" not in s for s in say), "the log holds no reply")
stops(lambda: X.merge(fs, d / "new", d / "backup", [B[2]], []), "a backup is never overwritten", "backup already"); X.merge(fs, d / "new", d / "backup2", [], [B[0]], say.append); ok(len(fs[0].read_bytes().splitlines()) == 15 and B[0] + "-W" in fs[0].read_text() and B[0] + "-Rx" not in fs[0].read_text() and len(json.loads(fs[0].with_suffix(".regen_rx.json").read_text())) == 2, "a dropped problem loses its Rx line only")
def untouched(d, fs, o, f, msg, word): stops(f, msg, word); ok([x.read_bytes() for x in fs] == o and not (d / "backup").exists(), "  nothing was written")
for k, (name, change, word) in enumerate((("a missing new reply stops", lambda rows: rows[:2] + rows[3:], "no new reply"), ("a new row of another arm stops", lambda rows: [{**r, "arm_id": "P2x"} for r in rows], "another arm"), ("a new row of another seed stops", lambda rows: [{**r, "seed": 23} for r in rows], "another arm"),
                                  ("a repeated new row stops", lambda rows: rows + rows[2:3], "twice"), ("a new row without a field stops", lambda rows: [{k: v for k, v in r.items() if k != "reply_raw"} for r in rows], "schema"))):
    d, fs = world(f"b{k}"); o = [f.read_bytes() for f in fs]; put(d / "new", "P1_s11.jsonl", change([row(b, text="new") for b in B])); untouched(d, fs, o, lambda: X.merge(fs, d / "new", d / "backup", [B[2]], []), name, word)      # the second file is bad: the first must stay too
d, fs = world("c"); o = [f.read_bytes() for f in fs]; untouched(d, fs, o, lambda: X.merge(fs, d / "new", d / "backup", ["BM9999"], []), "an unknown id stops", "ids replaced"); untouched(d, fs, o, lambda: X.merge(fs, d / "new", d / "backup", [B[1]], [B[1]]), "replaced and dropped at once stops", "both")
put(d / "sealed", "P0_s11.jsonl", [row(b) for b in B] + [row(B[0])]); stops(lambda: X.merge(fs, d / "new", d / "backup", [B[1]], []), "a repeated old row stops", "twice"); (d / "sealed/P0_s11.jsonl").write_bytes(o[0][:-1]); stops(lambda: X.merge(fs, d / "new", d / "backup", [B[1]], []), "a file cut in the last line stops", "newline")
# PS: the forced-close fields may come or go
ps = put(T / "ps", "PS_s11.jsonl", [row(b, forced_close=True) for b in B]); put(T / "ps/new", "PS_s11.jsonl", [row(b, text="new") for b in B]); X.merge([ps], T / "ps/new", T / "ps/backup", [B[3]], [], say.append); ok("forced_close" not in json.loads(ps.read_text().splitlines()[3]), "a PS row without a forced close replaces one with it")
# ---- check, on invented rows against the real eval set (prompts only)
E = __import__("eval_set"); slot = E.load()["eval"]["Rx"]["base_ids"]; rows = [{k: r[k] for k in ("item_id", "base_id", "turn", "instruction", "note", "prompt_hash")} for r in E.rows("eval", "P1", turns=["W", "Rx"])]
f = put(T / "chk", "P1_s11.jsonl", rows); X.check([f], [slot[0]], [], say.append); ok("already current" in say[-1], "check passes where the other prompts are today's"); t = next(i for i, r in enumerate(rows) if r["turn"] == "Rx" and r["base_id"] == slot[1]); rows[t]["prompt_hash"] = "0" * 16; f = put(T / "chk", "P1_s11.jsonl", rows)
stops(lambda: X.check([f], [slot[0]], [], say.append), "check stops on another stale row", "other rows"); X.check([f], [slot[1]], [], say.append); stops(lambda: X.check([f], ["BM9999"], [], say.append), "an id outside the slot stops", "not in the ready"); stops(lambda: X.check([f], [], [slot[0]], say.append), "a drop that is still in the slot stops", "still in it")
print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)
