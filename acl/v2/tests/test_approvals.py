"""apply_approvals.py on copies of the real input files with invented decisions (no reply is read).
Run from the repo root: $ACL_PY acl/v2/tests/test_approvals.py"""
import csv, json, pathlib, shutil, sys, tempfile
sys.path[:0] = ["acl/v2/items", "acl/v2/eval"]
import apply_approvals as P
E, C, R, NotReady = P.E, P.C, P.R, P.NotReady
N, FAILS = [0], []


def ok(cond, msg):
    N[0] += 1; print(("PASS " if cond else "FAIL ") + msg)
    if not cond: FAILS.append(msg)


def stops(f, msg, word=""):
    try:
        f(); ok(False, msg)
    except NotReady as e:
        ok(word in str(e), msg + ("" if word in str(e) else f" (said: {e})"))


T = pathlib.Path(tempfile.mkdtemp()); V2 = pathlib.Path("acl/v2")
SRC = {"rx": V2 / "items/rx_values.csv", "missing": V2 / "items/items_missing.jsonl", "draft": V2 / "items/items_missing_draft2.jsonl", "eval_set": E.FILE}
# the state before any pair of the second draft was approved, so that this test also passes afterwards
DRAFTED = {m["base_id"] for m in C.read_jsonl(SRC["draft"])}; BASE = T / "base"; BASE.mkdir()
(BASE / "items_missing.jsonl").write_text("".join(l for l in open(SRC["missing"], encoding="utf-8") if json.loads(l)["base_id"] not in DRAFTED), encoding="utf-8"); SRC["missing"] = BASE / "items_missing.jsonl"
(BASE / "eval_set_v3.json").write_text(json.dumps(E.make(R.Src(missing=SRC["missing"])), indent=1) + "\n"); SRC["eval_set"] = BASE / "eval_set_v3.json"


def fresh():
    d = pathlib.Path(tempfile.mkdtemp(dir=T)); return P.Paths(**{k: shutil.copy(v, d / v.name) for k, v in SRC.items()})


def table(name, rows):
    p = T / name
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return p


# ---- near-miss values. The inputs of today are the starting point, whatever has been decided since
cur = {r["item_id"]: r for r in P.read_csv(SRC["rx"])}; TEST = sorted(C.SPLITS["easy"]["test"])
val = lambda b: cur[b]["rx_value"].strip() or str(int(cur[b]["answer"]) + 1)
page = lambda **k: [{"item_id": b, "answer": cur[b]["answer"], "proposed": val(b), "decision": "ok", "rx_value": val(b), "comment": "", "by": "Tester One", "at": "2026-12-01T08:00:00Z", **k.get(b, {})} for b in TEST]
p = fresh(); before = p.rx.read_bytes(), json.loads(p.eval_set.read_text())
a, b, c = TEST[0], TEST[1], TEST[2]; newv = str(int(cur[b]["answer"]) + 7) if str(int(cur[b]["answer"]) + 7) != val(b) else str(int(cur[b]["answer"]) + 8)
f = table("rx_approved.csv", page(**{b: {"decision": "replaced", "rx_value": newv, "comment": "off by one"}}))
out = P.near_miss(f, paths=p, dry=True); ok(p.rx.read_bytes() == before[0] and json.loads(p.eval_set.read_text()) == before[1], "a dry run writes nothing")
out = P.near_miss(f, paths=p); now = {r["item_id"]: r for r in P.read_csv(p.rx)}; d = E.load(p.eval_set)
ok((out["ok"], out["replaced"], out["rejected"], out["Rx prompts ready"]) == (79, 1, 0, 80) and out["values that differ from the file before"] == sorted(x for x in TEST if now[x]["rx_value"] != cur[x]["rx_value"]) and b in out["values that differ from the file before"], "counts, and the changed values are named")
ok(now[b]["rx_value"] == newv and now[b]["checked"] == "replaced" and "approved by Tester One, 2026-12-01" in now[b]["comment"] and now[a]["checked"] == "ok", "the csv holds the decision")
ok(all(now[x] == cur[x] for x in cur if x not in TEST) and [l for l in before[0].splitlines() if l[:6].decode() not in TEST] == [l for l in p.rx.read_bytes().splitlines() if l[:6].decode() not in TEST], "other lines are unchanged, byte for byte")
ok(out["slots changed"] == ["eval Rx"] and all(d[w][t] == before[1][w][t] for w in ("eval", "dev") for t in E.TURNS if (w, t) != ("eval", "Rx")) and d["history"][-1]["sha256"] == before[1]["sha256"], "only the eval Rx slot changes; the old sha256 is kept")
src = R.Src(rx=p.rx, missing=p.missing); ok(E.check(p.eval_set, src) == [] and {r["base_id"]: r["student_answer"] for r in E.rows("eval", "P1", turns=["Rx"], path=p.eval_set, src=src)}[b] == newv, "the new set passes its own check and gives the new prompt")
sha = p.eval_set.read_bytes(); ok(P.near_miss(f, paths=p)["slots changed"] == [] and p.eval_set.read_bytes() == sha, "a second run with the same file changes nothing in the set")
# reject
p = fresh(); g = table("rx_approved_partial.csv", page(**{c: {"decision": "", "rx_value": ""}}))
stops(lambda: P.near_miss(g, paths=p), "an open row stops", "open rows"); out = P.near_miss(g, [c], paths=p); d = E.load(p.eval_set); src = R.Src(rx=p.rx, missing=p.missing)
ok(out["rejected ids"] == [c] and d["eval"]["Rx"]["n"] == 79 and c not in d["eval"]["Rx"]["base_ids"] and E.check(p.eval_set, src) == [] and len(E.rows("eval", "P1", turns=["Rx"], path=p.eval_set, src=src)) == 79, "a rejected problem has no Rx prompt")
ok(d["eval"]["R"]["n"] == 80 and len(E.rows("eval", "P1", "Kn", path=p.eval_set, src=src)) == 80 + 80 + 79, "it stays in W and R, and the dummy note still builds")
p = fresh(); out = P.near_miss(table("rej.csv", page(**{c: {"decision": "reject", "rx_value": "", "comment": "no value"}})), paths=p); ok(out["rejected ids"] == [c] and out["rejected"] == 1 and out["ok"] == 79 and {r["item_id"]: r for r in P.read_csv(p.rx)}[c]["checked"] == "rejected", "reject in the file works without --reject")
sha = p.rx.read_bytes(), p.eval_set.read_bytes(); P.near_miss(table("rej.csv", page(**{c: {"decision": "reject", "rx_value": ""}})), paths=p, dry=True); ok((p.rx.read_bytes(), p.eval_set.read_bytes()) == sha, "a rejected row can be read again")
p = fresh(); half = [{**r, "decision": "", "rx_value": ""} if r["item_id"] not in (a, c) else r for r in page(**{c: {"decision": "reject", "rx_value": ""}})]; out = P.near_miss(table("ko.csv", half), paths=p, keep_open=True); now = {r["item_id"]: r for r in P.read_csv(p.rx)}
ok(out["left as they were (agent-checked)"] == 78 and all(now[x] == cur[x] for x in cur if x not in (a, c)) and now[c]["checked"] == "rejected" and out["Rx prompts ready"] == 79, "--keep-open leaves open rows untouched")
r0 = next((x for x in TEST if cur[x]["comment"].startswith("was ")), None); p = fresh(); P.near_miss(table("k.csv", page()), paths=p); ok(r0 is None or {r["item_id"]: r for r in P.read_csv(p.rx)}[r0]["checked"] == cur[r0]["checked"] and "before: was " in {r["item_id"]: r for r in P.read_csv(p.rx)}[r0]["comment"], "an accepted agent value keeps its history")
p = fresh()
for rows, why, word in ((page(**{a: {"decision": "replaced", "rx_value": cur[a]["answer"]}}), "a value equal to the answer stops", "it is the answer"), (page(**{a: {"rx_value": "1.5", "decision": "replaced"}}), "a value that is no integer stops", "integer"),
                        (page(**{a: {"rx_value": "99991"}}), "ok with another value stops", "proposed"), (page(**{a: {"proposed": "99991", "rx_value": "99991"}}), "a page built from other values stops", "other values"), (page(**{a: {"by": ""}}), "two names stop", "name"), (page()[1:], "a missing row stops", "without a row"),
                        (page() + page()[:1], "a repeated row stops", "twice"), (page(**{a: {"answer": "99992"}}), "another answer stops", "answers differ"), ([{**r, "by": ""} for r in page()], "no name stops", "name")):
    stops(lambda: P.near_miss(table("bad.csv", rows), paths=p), why, word)
stops(lambda: P.near_miss(f, [a], paths=p), "decided and rejected at once stops", "also in --reject"); ok(p.rx.read_bytes() == SRC["rx"].read_bytes() and p.eval_set.read_bytes() == SRC["eval_set"].read_bytes() and not list(p.rx.parent.glob("*.check")) and not list(p.rx.parent.glob("*.tmp")), "a refused file leaves nothing behind")

# ---- pairs
dr = {}
for m in C.read_jsonl(SRC["draft"]): dr.setdefault(m["base_id"], {})[m["version"]] = m
TP = sorted(x for x in dr if dr[x]["Uc"]["split"] == "test"); DP = sorted(x for x in dr if dr[x]["Uc"]["split"] == "dev")
yes = {k: "yes" for k in P.CHECKS}
row = lambda x, **k: {"base_id": x, "split": dr[x]["Uc"]["split"], "block": dr[x]["Uc"]["block"], "question_rule": "sentence", "two_solve": "pass", "decision": "accept", **yes, "uc_text": "", "ud_text": "", "comment": "", "by": "Tester Two", "at": "2026-12-01T13:00:00Z", **k}
dec = [row(TP[0]), row(TP[1], decision="reject"), row(TP[2], decision="fix", uc_text="x")] + [row(x) for x in TP[3:]] + [row(x, decision="reject") for x in DP]
p = fresh(); out = P.pairs(table("pairs_approved.csv", dec), paths=p); d = E.load(p.eval_set); src = R.Src(rx=p.rx, missing=p.missing); want = len(TP) - 2
ok(out["accepted test"] == out["pairs added"] == want and d["eval"]["Uc"]["n"] == d["eval"]["Ud"]["n"] == want and d["eval"]["Uc"]["status"] == "ready" and out["to fix, not applied"] == [TP[2]] and "secondary" in out["Flag"], "fewer than 40 accepted pairs are ready; fix is not applied; Flag is secondary")
ok(p.missing.read_bytes().startswith(SRC["missing"].read_bytes()) and all(d[w][t] == json.loads(SRC["eval_set"].read_text())[w][t] for w in ("eval", "dev") for t in E.TURNS if (w, t) not in (("eval", "Uc"), ("eval", "Ud"))), "existing pairs and every other slot are unchanged")
rs = E.rows("eval", "P1", turns=["Uc", "Ud"], path=p.eval_set, src=src); ok(len(rs) == 2 * want and all(r["problem_shown"] == dr[r["base_id"]][r["turn"]]["problem_text"] for r in rs) and E.check(p.eval_set, src) == [], "the prompts show the drafted texts")
out = P.pairs(table("later.csv", [{**r, "decision": "accept"} if r["base_id"] == TP[1] else r for r in dec]), paths=p); ok(out["pairs added"] == 1 and E.load(p.eval_set)["eval"]["Uc"]["n"] == want + 1, "a later file adds a pair")
p = fresh(); out = P.pairs(table("dev.csv", [row(x) for x in TP + DP]), paths=p); ok(out["Uc and Ud prompts ready"] == {"eval": len(TP), "dev": json.loads(SRC["eval_set"].read_text())["dev"]["Uc"]["n"] + len(DP)} and sorted(out["slots changed"]) == ["dev Uc", "dev Ud", "eval Uc", "eval Ud"], "accepted dev pairs join dev")
p = fresh()
for rows, why, word in (([row(TP[0], check3_number_match="no")] + dec[1:], "accept without a check stops", "four checks"), ([row(TP[0], two_solve="fail")] + dec[1:], "accept after a failed two-solve stops", "two-solve"), (dec + dec[:1], "a repeated pair stops", "twice")):
    stops(lambda: P.pairs(table("badp.csv", rows), paths=p), why, word)
out = P.pairs(table("part.csv", dec[3:]), paths=p, dry=True); ok(out["pairs added"] == want - 1 and out["open"] == sorted([TP[0], TP[1], TP[2]]), "drafted pairs without a row are left out and counted as open")
half = T / "more.jsonl"; m3 = [m for m in C.read_jsonl(SRC["draft"]) if m["base_id"] == TP[0]]; half.write_text("".join(json.dumps(m) + "\n" for m in m3)); stops(lambda: P.pairs(table("g.csv", dec), paths=p, more=[half]), "a pair in two drafts stops", "drafted twice")
q = fresh(); rest = T / "draft_a.jsonl"; rest.write_text("".join(json.dumps(m) + "\n" for m in C.read_jsonl(SRC["draft"]) if m["base_id"] != TP[0])); q.drafts = [rest]; ok(P.pairs(table("h.csv", dec), paths=q, more=[half], dry=True)["pairs added"] == want, "a second draft file is read")
ok(P.pairs(table("f.csv", [row(TP[0], two_solve="fail")] + dec[1:]), [TP[0]], paths=p, dry=True)["pairs added"] == want, "--allow-failed names the pair"); ok(p.missing.read_bytes() == SRC["missing"].read_bytes(), "nothing written")
print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)
