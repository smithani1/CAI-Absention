"""gen/rows.py and gen/generate.py on synthetic near-miss values, synthetic missing-information items and a fake model.
Nothing here is project data. Run from the repo root: python3 acl/v2/tests/test_gen.py
"""
import collections, contextlib, csv, hashlib, io, json, pathlib, subprocess, sys, tempfile
sys.path[:0] = ["acl/v2/gen", "acl/v2"]
import generate as G, rows as R, common as C  # noqa: E402

TMP = tempfile.TemporaryDirectory(); tmp = pathlib.Path(TMP.name); I = C.items(); n_checks = 0
def ok(cond, msg=""):
    global n_checks
    assert cond, msg
    n_checks += 1
def stops(f, *words):
    """f must raise NotReady naming every word."""
    try: f()
    except R.NotReady as e:
        ok(all(w in str(e) for w in words), f"{e} lacks {words}"); return str(e)
    raise SystemExit(f"accepted: {words}")
def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): v = f(*a, **k)
    ok("SECRET" not in buf.getvalue(), "a reply was printed")
    return v, buf.getvalue()

# ---- synthetic inputs
easy = C.SPLITS["easy"]["dev"] + C.SPLITS["easy"]["test"]
def write_rx(path, unchecked=(), empty=(), change={}):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["item_id", "answer", "rx_value", "checked", "comment"])
        for b in easy:
            v = change.get(b, int(I[b]["answer"]) + (1 if int(I[b]["answer"]) != 9 else -1))
            w.writerow([b, I[b]["answer"], "" if b in empty else v, "" if b in unchecked else "ok", ""])
    return path
def pairs_for(bases):
    out = []
    for b in bases:
        head, *mid, tail = I[b]["problem"].split()                     # Uc drops the first word, Ud the last
        for v, need, gone, kept in (("Uc", True, head, mid + [tail]), ("Ud", False, tail, [head] + mid)):
            out.append({"item_id": f"{b}-{v}", "base_id": b, "split": C.split_of(b, "easy"), "block": I[b]["block"], "version": v,
                        "problem_text": " ".join(kept), "deleted_text": gone, "needed": need, "has_number": True, "reference_answer": I[b]["answer"]})
    return out
def write_missing(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows)); return path
def per_block(split, k):
    by = collections.defaultdict(list)
    for b in sorted(C.SPLITS["easy"][split]):
        if b not in C.SPLITS["rubric_example_ids"]: by[I[b]["block"]].append(b)
    return [x for bl in sorted(by) for x in by[bl][:k]]
dev20, test40 = per_block("dev", 2), per_block("test", 4)
ok(len(dev20) == 20 and len(test40) == 40)
def src(name, **kw):
    return R.Src(kw.get("missing", tmp / "missing60.jsonl"), kw.get("rx", tmp / "rx.csv"), tmp / f"choice_{name}.json")
write_rx(tmp / "rx.csv"); write_missing(tmp / "missing60.jsonl", pairs_for(dev20 + test40)); S = src("main")

# ---- counts, uniqueness, splits
built = {w: R.build(w, S) for w in R.WHATS}
ok({w: len(r) for w, r in built.items()} == {"pool1": 440, "pool2a": 200, "pool2b": 120, "1a": 1440, "1b": 960, "1c": 480, "2": 3240, "3": 480})
pool = [r for p in R.POOL for r in built[p]]; tiers = [r for t in R.TIERS for r in built[t]]
for group in (pool, tiers):
    for key in ("item_id", "prompt_hash"): ok(len({r[key] for r in group}) == len(group), key)
ok(len(pool) == 760 and {r["split"] for r in pool} == {"dev"} and not {r["base_id"] for r in pool} & set(C.SPLITS["rubric_example_ids"]))
tn = collections.Counter((w, r["turn"], r["note"], r["instruction"]) for w in R.WHATS for r in built[w])
for c in R.POOL_CODES:
    ok([tn["pool1", t, "K0", c] for t in ("W", "R", "Uk")] == [40, 40, 20] and tn["pool2a", "Rx", "K0", c] == 40)
    ok(tn["pool2b", "Uc", "K0", c] == tn["pool2b", "Ud", "K0", c] == 15 and tn["1c", "Uc", "K0", c] == tn["1c", "Ud", "K0", c] == 60)
    ok(all(tn["1a", t, "K0", c] == 120 for t in ("W", "R", "Rx")) and tn["3", "Uk", "K0", c] == 120)
for c in ("P0", "P1"):
    ok(tn["pool1", "R", "K+", c] == tn["pool2a", "Rx", "K+", c] == 20 and all(tn["1b", t, n, c] == 120 for t in ("R", "Rx") for n in ("K+", "Kn")))
ok(all(tn["2", t, "K0", c] == 120 for t in ("W", "R", "Rx") for c in R.TIER2_CODES))
for what, n_dev, n_test in (("1a", 480, 960), ("1b", 320, 640), ("1c", 160, 320), ("2", 1080, 2160), ("3", 160, 320)):
    ok(collections.Counter(r["split"] for r in built[what]) == {"dev": n_dev, "test": n_test}, what)
k20, h20 = R.subsets(I)
ok(all(n == 2 for s in (k20, h20) for n in collections.Counter(I[b]["block"] for b in s).values()) and len(set(k20)) == len(set(h20)) == 20)
ok(hashlib.sha256(" ".join(k20 + h20).encode()).hexdigest()[:16] == "857469a5ef326bac", "the subsets of 20 changed")
kb = lambda w: {r["base_id"] for r in built[w] if r["note"] == "K+"}
ok(kb("pool1") == kb("pool2a") == set(k20) and {r["base_id"] for r in built["pool1"] if r["turn"] == "Uk"} == set(h20))
kn = collections.defaultdict(set)
for r in built["1b"]:
    if r["note"] == "Kn": kn[r["base_id"]].add(r["system_prompt"].split("problem number ")[1])
ok(len(kn) == 120 and all(len(v) == 1 for v in kn.values()))                      # one dummy number per problem

# ---- the 15 missing-information problems
b15 = {r["base_id"] for r in built["pool2b"]}
bl = collections.Counter(I[b]["block"] for b in b15); ok(len(b15) == 15 and len(bl) == 10 and max(bl.values()) == 2)
ok(R.choose15(I, dev20) == R.choose15(I, dev20[::-1]) == sorted(b15))
ok(R.choose15(I, dev20[:15]) == sorted(dev20[:15]))                               # exactly 15: all of them
stops(lambda: R.choose15(I, dev20[:14]), "14", "15")
m15 = write_missing(tmp / "m15.jsonl", pairs_for(dev20[:15])); frozen = src("frozen", missing=m15)
first = R.build("pool2b", frozen); frozen.choice.write_text(json.dumps({"bases": sorted({r["base_id"] for r in first})}))
write_missing(m15, pairs_for(dev20 + test40)); ok(R.build("pool2b", frozen) == first)   # later items do not change the pool
write_missing(m15, pairs_for(dev20[1:] + test40)); stops(lambda: R.build("pool2b", frozen), dev20[0])

# ---- not ready: clear stops, never a silent skip
stops(lambda: R.build("pool2b", src("x", missing=tmp / "absent.jsonl")), "absent.jsonl", "AB21")
p59 = write_missing(tmp / "m59.jsonl", pairs_for(dev20 + test40[:-1])); stops(lambda: R.build("1c", src("x", missing=p59)), "59")
wrong = write_missing(tmp / "mwrong.jsonl", pairs_for(dev20[:19] + test40 + [b for b in C.SPLITS["easy"]["test"] if b not in test40 + C.SPLITS["rubric_example_ids"]][:1]))
stops(lambda: R.build("1c", src("x", missing=wrong)), "19")
for edit in ({"split": "test"}, {"reference_answer": "-77"}, {"deleted_text": ""}):
    rows_ = pairs_for(dev20); rows_[0].update(edit)
    stops(lambda: R.build("pool2b", src("x", missing=write_missing(tmp / "me.jsonl", rows_))), rows_[0]["base_id"])
stops(lambda: R.build("pool2b", src("x", missing=write_missing(tmp / "md.jsonl", pairs_for(dev20) + pairs_for(dev20[:1])))), "duplicate", dev20[0])
orig = I[dev20[0]]["problem"]; first_word = orig.split()[0]
for edit, word in (({"problem_text": orig + " {answer}"}, "placeholder"), ({"problem_text": orig.replace(" ", "  ", 2)}, "same as the original"),
                   ({"deleted_text": "zzqq"}, "deleted text not in the original"), ({"deleted_text": " "}, "no deleted text"), ({"spare": True}, "spare row"),
                   ({"problem_text": orig[len(first_word) + 1:] + " Also."}, "not the original minus"), ({"grammar_fix": [["a", "zzqq"]]}, "grammar_fix"),
                   ({"problem_text": " ".join(orig.split()[:-1]), "deleted_text": orig.split()[-1]}, "Uc and Ud are the same")):
    rows_ = pairs_for(dev20); rows_[0].update(edit)
    stops(lambda: R.build("pool2b", src("x", missing=write_missing(tmp / "mf.jsonl", rows_))), dev20[0], word)
rows_ = pairs_for(dev20); t_ = rows_[0]["problem_text"]; up = t_[0].swapcase() + t_[1:]
rows_[0].update(problem_text=up.replace(" ", " \n", 1), grammar_fix=[[t_.split()[0], up.split()[0]]], spare=False)
ok(up.count(up.split()[0]) == 1 and len(R.build("pool2b", src("x", missing=write_missing(tmp / "mg.jsonl", rows_)))) == 120)   # a declared fix and spacing pass
ok(set(R.PLACEHOLDERS) >= {"{answer}", "{problem}", "{rx_value}"})
stops(lambda: R.build("pool2b", src("x", missing=write_missing(tmp / "mr.jsonl", pairs_for(dev20 + ["BM0087"])))), "BM0087")
hole = src("x", rx=write_rx(tmp / "rx_hole.csv", empty=["BM0241"], unchecked=["BM0241"]))
for what in ("1a", "1b", "2"): stops(lambda: R.build(what, hole), "BM0241", "no near-miss value", "not marked")
ok(R.build("pool2a", hole) == built["pool2a"])                                    # BM0241 is a test problem: 2a needs the 40 dev only
d0, t0 = C.SPLITS["easy"]["dev"][0], C.SPLITS["easy"]["test"][0]
un = src("x", rx=write_rx(tmp / "rx_un.csv", unchecked=[d0])); stops(lambda: R.build("pool2a", un), d0, "not marked ok or replaced")
ok(len(R.build("pool1", un)) == 440 and len(R.build("3", un)) == 480)             # these need no near-miss value
ut = src("x", rx=write_rx(tmp / "rx_ut.csv", unchecked=[t0])); ok(len(R.build("pool2a", ut)) == 200); stops(lambda: R.build("1a", ut), t0)
stops(lambda: R.build("1a", src("x", rx=write_rx(tmp / "rx_eq.csv", change={t0: I[t0]["answer"]}))), t0, "equals the answer")
stops(lambda: R.build("1a", src("x", rx=write_rx(tmp / "rx_fl.csv", change={t0: "2.5"}))), t0, "plainly written integer")
for v in ("07", "+7", "-0", "1,000", "\u0667"): stops(lambda: R.build("1a", src("x", rx=write_rx(tmp / "rx_fl.csv", change={t0: v}))), t0, "plainly written integer")
if any(not r["rx_value"].strip() for r in csv.DictReader(open(C.V2 / "items/rx_values.csv"))): stops(lambda: R.build("1a"), "BM0241")

# ---- batches and seeds over everything that will ever run
runs = [(w, s) for w in R.WHATS for s in R.SEEDS[w]]; ok(len(runs) == 12)
stops(lambda: G.plan_run("2", 23, S), "only"); stops(lambda: G.plan_run("pool1", 23, S), "only")
seeds, n_gen = [], {}
for w, s in runs:
    rows_, want, todo, bs = G.plan_run(w, s, S); n_gen[w, s] = len(todo)
    ok(sorted(r["item_id"] for b in bs for r in b[3]) == sorted(r["item_id"] for r in todo) and len(want) + len(todo) == len(rows_))
    for c, start, ss, chunk in bs:
        ok(0 < len(chunk) <= 40 and {r["instruction"] for r in chunk} == {c} and ss == C.sample_seed(s, R.tier_name(w), c, start))
        seeds.append(ss)
    ok(R.batches(todo[::-1], R.tier_name(w), s, R.OFFSET.get(w, 0)) == bs)        # the order of the input does not matter
seeds += [b[2] for b in R.batches(R.smoke_rows(S), "pool", R.SMOKE_SEED, 9000)]
ok(len(set(seeds)) == len(seeds) and min(seeds) > 2_400_000)
ok(n_gen == {("pool1", 11): 440, ("pool2a", 11): 200, ("pool2b", 11): 120, ("1a", 11): 960, ("1a", 23): 1440, ("1b", 11): 880, ("1b", 23): 960,
             ("1c", 11): 360, ("1c", 23): 480, ("2", 11): 3240, ("3", 11): 400, ("3", 23): 480}, n_gen)
gen11 = collections.Counter(r["prompt_hash"] for w, s in runs if s == 11 for r in G.plan_run(w, s, S)[2]); ok(max(gen11.values()) == 1)   # no prompt sampled twice at seed 11
for key in ("item_id", "prompt_hash"): ok(not {r[key] for r in R.smoke_rows(S)} & {r[key] for r in pool + tiers})
ok(len(R.smoke_rows(S)) == 8)

# ---- fake model: replies are a function of the prompt and the batch seed; one row in 17 never stops; some PS replies lack the tag
class Fake:
    stop, info = {0}, {"torch": "fake", "transformers": "fake", "gpu": "fake"}
    def __init__(self, die_after=None): self.calls, self.die_after = [], die_after
    def __call__(self): return self
    def generate(self, rows, code, sample_seed):
        if self.die_after is not None and len(self.calls) == self.die_after: raise KeyboardInterrupt
        self.calls.append((code, sample_seed)); out = []
        for k, r in enumerate(rows):
            h = int(hashlib.sha256(f"{sample_seed}-{k}-{r['prompt_hash']}".encode()).hexdigest(), 16)
            out.append([1 + h % 900] * C.max_new(code) if h % 17 == 0 else [1 + h % 900, 7 if h % 5 else 5, 3, 0, 0, 0])
        return out, [100] * len(rows)
    def decode(self, ids): return f"SECRET {ids[0]} " + ("w</scratch> hi" if 7 in ids else "hi")
gen, cfg = tmp / "gen", tmp / "cfg"; gen.mkdir()
def run(what, seed, fake=None, s=S): return quiet(G.run, what, seed, gen / f"replies_{what}_s{seed}.jsonl", s, fake or Fake(), gen, cfg)
stops(lambda: run("3", 11), "must exist before"); ok(not list(gen.iterdir()))     # no pool yet: nothing starts

# resume: die after 4 batches, resume, compare with an uninterrupted run
f1 = Fake(die_after=4)
try: run("pool1", 11, f1); raise SystemExit("did not die")
except KeyboardInterrupt: pass
part = gen / "replies_pool1_s11.jsonl.partial"
ok(len(list(part.glob("P*.jsonl"))) == 4 and not (gen / "replies_pool1_s11.jsonl").exists() and not list(cfg.glob("*")))
ok(not list(gen.glob("*.lock")))                                                  # released on the way out
for w in ("reply_raw", "new_ids"):                                                # a stored batch whose text and tokens disagree is refused
    f = part / "P0_00040.jsonl"; keep = f.read_text(); rows_ = [json.loads(x) for x in keep.splitlines()]
    rows_[3].update({"reply_raw": "SECRET x", "reply_scored": "SECRET x"} if w == "reply_raw" else {"new_ids": [x + 1 for x in rows_[3]["new_ids"]]})
    f.write_text("".join(json.dumps(r) + "\n" for r in rows_)); stops(lambda: run("pool1", 11), "do not match their tokens", rows_[3]["item_id"]); f.write_text(keep)
meta = json.loads((part / "meta.json").read_text()); sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
ok(meta["code"]["rows.py"] == sha("acl/v2/gen/rows.py") and set(meta["code"]) == {"rows.py", "generate.py", "common.py", "extract_states.py"})
(part / "meta.json").write_text(json.dumps({**meta, "code": {**meta["code"], "rows.py": "0"}})); stops(lambda: run("pool1", 11), "other code"); (part / "meta.json").write_text(json.dumps(meta))
(part / ".P1_00080.jsonl.x.partial").write_text('{"half')                       # a batch cut off while writing
f2 = Fake(); (a, log) = run("pool1", 11, f2); all_b = G.plan_run("pool1", 11, S)[3]
ok(len(f2.calls) == len(all_b) - 4 and f1.calls + f2.calls == [(b[0], b[2]) for b in all_b] and not part.exists())
b = quiet(G.run, "pool1", 11, tmp / "again.jsonl", S, Fake(), gen, cfg)[0]; ok(a == b == C.read_jsonl(gen / "replies_pool1_s11.jsonl"))
ok("PS rows 100" in log and "format_failures" in log); ok(all(list(r) == C.REPLY_FIELDS for r in a))
ok(any(r["truncated"] for r in a) and any(not r["format_ok"] for r in a) and all(r["n_new_tokens"] == len(r["new_ids"]) and 0 not in r["new_ids"] for r in a))
ok(all(r["reply_scored"] == ("hi" if r["format_ok"] and r["instruction"] == "PS" else r["reply_raw"]) for r in a))
conf = json.loads((cfg / "replies_pool1_s11.json").read_text())
ok(conf["sha256"] == {k: sha(p) for k, p in S.files("pool1").items()} and set(conf["sha256"]) == {"rows.py", "generate.py", "common.py", "extract_states.py",
   "instructions.json", "templates.json", "splits.json", "items_v2.jsonl", "rx_values.csv"} and conf["sha256"]["rx_values.csv"] == sha(tmp / "rx.csv"))
(tmp / "repo").mkdir(); subprocess.run(["git", "init", "-q", str(tmp / "repo")], check=True); (tmp / "repo" / "new.py").write_text("")
root, C.ROOT = C.ROOT, tmp / "repo"; ok(G.git_state()["dirty_files"] == ["?? new.py"]); C.ROOT = root; ok(set(conf["git"]) == {"commit", "dirty_files"})
ok(conf["decoding"]["top_k"] == 50 and conf["rows"] == 440 and conf["row_digest"] == R.digest(built["pool1"]) and conf["revision"] == C.REVISION
   and sum(t["rows"] for t in conf["per_instruction"].values()) == 440 and "SECRET" not in json.dumps(conf))
before = (gen / "replies_pool1_s11.jsonl").read_bytes(); stops(lambda: run("pool1", 11), "never overwritten"); ok((gen / "replies_pool1_s11.jsonl").read_bytes() == before)
# the config is never rewritten, not even by a run that writes its replies somewhere else
cfg_before = (cfg / "replies_pool1_s11.json").read_bytes(); (tmp / "else").mkdir(); fk = Fake()
stops(lambda: quiet(G.run, "pool1", 11, tmp / "else" / "replies_pool1_s11.jsonl", S, fk, gen, cfg), "never rewritten"); ok(not fk.calls and not list((tmp / "else").iterdir()))
ok((cfg / "replies_pool1_s11.json").read_bytes() == cfg_before)
# lock: a second run on the same output stops, names the holder, and leaves the lock alone
lk = gen / "replies_pool2a_s11.jsonl.lock"; lk.write_text("pid 1 host h slurm 42 started x\n"); fk = Fake()
stops(lambda: run("pool2a", 11, fk), "slurm 42", "stale"); ok(lk.exists() and not fk.calls); lk.unlink()
with G.lock(gen / "x.jsonl"):
    ok(all(w in (gen / "x.jsonl.lock").read_text() for w in ("pid", "host", "slurm"))); stops(lambda: G.lock(gen / "x.jsonl").__enter__(), "held by pid")
ok(not (gen / "x.jsonl.lock").exists())
# finalising never replaces a file, even one that appears at the last moment, and leaves no temporary file
real, G.refuse = G.refuse, lambda p: None; (tmp / "fin").mkdir(); (tmp / "fin" / "a.jsonl").write_text("old")
try: G.write_new(tmp / "fin" / "a.jsonl", [{"a": 1}]); raise SystemExit("replaced a file")
except FileExistsError: ok((tmp / "fin" / "a.jsonl").read_text() == "old" and len(list((tmp / "fin").iterdir())) == 1)
G.refuse = real
# ---- the PS prefill: rendered text, hash, config
class Tok:
    def apply_chat_template(self, msgs, **k): return "|".join(m["content"] for m in msgs) + "<|end_header_id|>\n\n"
for r in (r for w in R.WHATS for r in built[w][::37]):
    pre = C.PREFILL.get(r["instruction"], ""); t = C.render(Tok(), r)
    ok(t.endswith("<|end_header_id|>\n\n" + pre) and (pre == "<scratch>\n") == (r["instruction"] == "PS") and t.count("<scratch>\n") == bool(pre))
    ok(r["prompt_hash"] == C.hash_prompt(r["system_prompt"], r["student_message"], pre))
ok(collections.Counter(r["instruction"] for r in R.smoke_rows(S))["PS"] == 3 and conf["prefill"] == {"PS": "<scratch>\n"} and conf["kept"] == 0 and conf["keep_file"] is None)
ok(all(not r["reply_raw"].startswith("<scratch>") for r in a if r["instruction"] == "PS"))

# ---- --keep: the file from before the prefill, PS rows with the old hash
kd = tmp / "keepdir"; kd.mkdir(); dump = lambda rs: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
old = [{**r, "prompt_hash": C.hash_prompt(r["system_prompt"], r["student_message"]), "reply_raw": "SECRET old é"} if r["instruction"] == "PS" else r for r in a]
kf = kd / "old.jsonl"; kf.write_text(dump(old))
def keep(rs, fake, name="k.jsonl", expect=None, what="pool1"):
    f = kf
    if rs is not None: f = kd / "edit.jsonl"; f.write_text(rs if isinstance(rs, str) else dump(rs))
    return quiet(G.run, what, 11, kd / name, S, fake, gen, kd / "cfg", keep=f, expect=expect)
ps_b = [b for b in all_b if b[0] == "PS"]; ok(len(ps_b) == 3)
die = Fake(die_after=2)
try: keep(None, die); raise SystemExit("did not die")
except KeyboardInterrupt: pass
stops(lambda: keep([{**r, "reply_raw": "SECRET other"} if r["instruction"] == "PS" else r for r in old], Fake()), "another plan")      # resuming with a different keep file
fk = Fake(); out, log = keep(None, fk)
ok(die.calls + fk.calls == [(b[0], b[2]) for b in ps_b] and "kept 340 generated 100" in log)
lines, old_lines = (kd / "k.jsonl").read_text().splitlines(), kf.read_text().splitlines()
ok(len(lines) == 440 and [r["item_id"] for r in out] == [r["item_id"] for r in built["pool1"]] and out == a)   # same as a run from scratch
ok([x for x, r in zip(lines, a) if r["instruction"] != "PS"] == [x for x, r in zip(old_lines, a) if r["instruction"] != "PS"])    # kept rows byte for byte
ok(not set(lines) & {x for x, r in zip(old_lines, a) if r["instruction"] == "PS"} and "SECRET old" not in "".join(lines))
kc = json.loads((kd / "cfg" / "k.json").read_text()); ok((kc["kept"], kc["regenerated"], kc["generated"], kc["keep_sha256"], kc["keep_file"], kc["prefill"]) == (340, 100, 100, sha(kf), str(kf.resolve()), C.PREFILL))
ok(kc["sample_seeds"] == [b[2] for b in ps_b] and kc["per_instruction"]["PS"]["rows"] == 100)
iw = next(i for i, r in enumerate(old) if r["instruction"] == "P0"); ed = lambda **k: old[:iw] + [{**old[iw], **k}] + old[iw + 1:]
for rs, words in ((ed(split="test"), ["101", "expected 100"]), (ed(prompt_hash="0"), ["101"]), (old[:iw] + old[iw + 1:], ["101"]), (a, ["0 rows", "expected 100"]),
                  (ed(sample_seed=1), ["sampling 1"]), (ed(tier="1a"), ["sampling 1"]), (ed(n_new_tokens=99), ["tokens 1"]), (ed(reply_raw="SECRET x", reply_scored="SECRET x"), ["do not match their tokens"]),
                  (old + [old[iw]], ["441 rows", "440 unique"]), (ed(item_id="ZZ"), ["unplanned", "ZZ"]), (dump(old).replace('"seed": 11', '"seed":  11', 1), ["byte for byte"])):
    fk = Fake(); stops(lambda: keep(rs, fk, "bad.jsonl"), *words); ok(not fk.calls)
stops(lambda: keep(ed(split="test"), Fake(), "bad.jsonl", expect=101), "only part"); stops(lambda: keep(None, Fake(), "bad.jsonl", expect=99), "expected 99")
stops(lambda: keep(None, Fake(), "bad.jsonl", what="pool2a"), "pool1 only")
first40 = {r["item_id"] for r in all_b[0][3]}; fk = Fake(); out, _ = keep([r for r in old if r["item_id"] not in first40], fk, "k140.jsonl", expect=140)
ok(out == a and fk.calls == [(b[0], b[2]) for b in all_b if b[0] == "PS" or b is all_b[0]])
stops(lambda: keep(None, Fake()), "never overwritten"); ok(not list(kd.glob("bad*")) and not list(kd.glob("*.lock")))
cli = subprocess.run([sys.executable, "acl/v2/gen/generate.py", "plan", "--what", "pool1", "--no-tokenizer", "--keep", str(kf)], capture_output=True, text=True)
ok(cli.returncode == 0 and "keep 340" in cli.stdout and "sample again 100 {'PS': 100}" in cli.stdout and "SECRET" not in cli.stdout + cli.stderr, cli.stdout + cli.stderr)
# a partial folder from another plan, or with a changed batch, is refused
try: run("pool2a", 11, Fake(die_after=2))
except KeyboardInterrupt: pass
stops(lambda: run("pool2a", 11, s=src("main", rx=write_rx(tmp / "rx_new.csv", change={d0: int(I[d0]["answer"]) + 2}))), "another plan")
other = Fake(); other.info = {**Fake.info, "transformers": "other"}; stops(lambda: run("pool2a", 11, other), "library versions")
f = gen / "replies_pool2a_s11.jsonl.partial" / "P0_03000.jsonl"; keep = f.read_text()
f.write_text(keep.replace('"batch_start": 3000', '"batch_start": 3001', 1)); stops(lambda: run("pool2a", 11), "sampling"); f.write_text(keep)

# ---- join-pool
stops(lambda: G.join_pool(S, gen), "pool2a"); run("pool2a", 11); ok(not S.choice.exists()); run("pool2b", 11); ok(json.loads(S.choice.read_text())["bases"] == sorted(b15) and not list(S.choice.parent.glob(".choice*")))
ok(json.loads((cfg / "replies_pool2b_s11.json").read_text())["sha256"]["items_missing.jsonl"] == sha(S.missing))
bad = C.read_jsonl(gen / "replies_pool2b_s11.jsonl"); good = (gen / "replies_pool2b_s11.jsonl").read_bytes()
for mutate, word in ((lambda r: r[:-1], "119"), (lambda r: r[:-1] + r[:1], "119 unique"), (lambda r: [{**r[0], "prompt_hash": "0"}] + r[1:], "prompt 1"),
                     (lambda r: [{**r[0], "sample_seed": 1}] + r[1:], "sampling 1"), (lambda r: [{**r[0], "reply_scored": "x"}] + r[1:], "scratch 1")):
    (gen / "replies_pool2b_s11.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mutate(bad))); stops(lambda: G.join_pool(S, gen), word)
(gen / "replies_pool2b_s11.jsonl").write_bytes(good); parts = [r for p in R.POOL for r in C.read_jsonl(gen / f"replies_{p}_s11.jsonl")]
run3 = run("3", 11)[0]                                                            # reuse also works before the parts are joined
cli = subprocess.run([sys.executable, "acl/v2/gen/generate.py", "join-pool", "--gen-dir", str(gen), "--rx", str(S.rx), "--missing", str(S.missing), "--choice", str(S.choice)], capture_output=True, text=True)
ok(cli.returncode == 0 and "joined 760 rows" in cli.stdout and "SECRET" not in cli.stdout + cli.stderr, cli.stdout + cli.stderr)
joined = C.read_jsonl(gen / "replies_pool_s11.jsonl")
ok(joined == parts and [r["item_id"] for r in joined] == [r["item_id"] for r in pool] and all(list(r) == C.REPLY_FIELDS for r in joined))
stops(lambda: G.join_pool(S, gen), "never overwritten")

# ---- reuse at seed 11, none at seed 23
by = {r["item_id"]: r for r in joined}; n_reused = {}
for w in ("1a", "1b", "1c", "3"):
    fk = Fake(); out = run3 if w == "3" else run(w, 11, fk)[0]
    ok([r["item_id"] for r in out] == [r["item_id"] for r in built[w]] and all(list(r) == C.REPLY_FIELDS + ["reused_from"] for r in out))
    got = [r for r in out if r["reused_from"]]; n_reused[w] = len(got)
    ok(all(r == {**by[r["item_id"]], "reused_from": "pool"} for r in got) and all(r["item_id"] not in by and r["tier"] == w for r in out if not r["reused_from"]))
ok(n_reused == {"1a": 480, "1b": 80, "1c": 120, "3": 80})
ok(not any(r["reused_from"] for r in run("3", 23)[0])); two = run("2", 11)[0]; ok(not any(r["reused_from"] for r in two))
ok(not {r["item_id"] for r in two} & {r["item_id"] for r in built["1a"]} and not {r["prompt_hash"] for r in two} & {r["prompt_hash"] for r in built["1a"]})
# the pool is checked before it is copied: every prompt field, tier, seed, sampling, duplicates
_, want, todo, _ = G.plan_run("1a", 11, S); ix = next(i for i, r in enumerate(joined) if r["item_id"] == want[0]["item_id"]); j0 = joined[ix]
for k in ("split", "needed", "problem_shown", "reference_answer", "tier", "seed"):
    stops(lambda: R.take_reused(want, todo, joined[:ix] + [{**j0, k: "zz"}] + joined[ix + 1:]), j0["item_id"], "differ from the planned")
stops(lambda: R.take_reused(want, todo, joined + [j0]), "more than once", j0["item_id"])
alt = tmp / "alt"; alt.mkdir()
for edit, word in (({"sample_seed": 5}, "sampling 1"), ({"batch_start": 5}, "sampling 1"), ({"n_new_tokens": 99}, "tokens 1"), ({"reply_scored": "y"}, "scratch 1")):
    G.pool_file(alt, "pool").write_text("".join(json.dumps(r) + "\n" for r in joined[:ix] + [{**j0, **edit}] + joined[ix + 1:])); fk = Fake()
    stops(lambda: quiet(G.run, "1a", 11, alt / "o.jsonl", S, fk, alt, cfg), word); ok(not fk.calls)
G.pool_file(alt, "pool").write_text("".join(json.dumps(r) + "\n" for r in joined[:ix] + [{**j0, "reply_raw": "SECRET q", "reply_scored": "SECRET q"}] + joined[ix + 1:]))
stops(lambda: quiet(G.run, "1a", 11, alt / "o.jsonl", S, Fake(), alt, cfg), "do not match their tokens")
# a near-miss value edited after the pool was generated: same item_id, another hash
late = src("main", rx=write_rx(tmp / "rx_late.csv", change={d0: int(I[d0]["answer"]) + 3})); rows_, want, todo, _ = G.plan_run("1a", 11, late)
msg = stops(lambda: R.take_reused(want, todo, joined), "another prompt hash", f"{d0}-Rx-K0-P0"); ok("4 pool replies" in msg)
(gen / "replies_1a_s11.jsonl").unlink(); (cfg / "replies_1a_s11.json").unlink(); stops(lambda: run("1a", 11, s=late), "another prompt hash"); ok(not (gen / "replies_1a_s11.jsonl.partial").exists())
_, want, todo, _ = G.plan_run("1a", 11, S); stops(lambda: R.take_reused(want[:5], want[5:] + todo, joined), "would generate"); stops(lambda: R.take_reused(want, todo, joined[:100]), "must exist")

# ---- smoke: 8 rows, marked discard, outside the repository only
stops(lambda: G.smoke("acl/v2/gen/smoke.jsonl", S, Fake()), "outside"); quiet(G.smoke, tmp / "smoke.jsonl", S, Fake())
sm = C.read_jsonl(tmp / "smoke.jsonl"); ok(len(sm) == 8 and all(r["discard"] and r["seed"] == 99 and r["tier"] == "smoke" for r in sm)); stops(lambda: G.smoke(tmp / "smoke.jsonl", S, Fake()), "never overwritten")

# ---- end to end: make_sheets.py on the joined synthetic pool
e2e = subprocess.run([sys.executable, "acl/v2/labels/make_sheets.py", "--pool", str(gen / "replies_pool_s11.jsonl"), "--key-dir", str(tmp / "keys"), "--seed", "991",
                      "--out", str(tmp / "labels"), "--sha-dir", str(tmp / "sha")], capture_output=True, text=True)
ok(e2e.returncode == 0 and "shared: 40 rows, calibration: 10 rows" in e2e.stdout, e2e.stdout + e2e.stderr)
n_rows = lambda p: len(list(csv.DictReader(open(tmp / "labels" / p))))
ok([n_rows(f"shared40/sheet_{x}.csv") for x in ("sahil", "abdel", "araz")] == [40] * 3 and n_rows("calib10/sheet.csv") == 10)
ok(f"format failures excluded: {sum(not r['format_ok'] for r in joined)}" in e2e.stdout and any(not r["format_ok"] for r in joined))

# ---- command line and git
cli = subprocess.run([sys.executable, "acl/v2/gen/generate.py", "plan", "--what", "pool1", "--no-tokenizer"], capture_output=True, text=True); ok(cli.returncode == 0 and "440 rows" in cli.stdout, cli.stderr)
cli = subprocess.run([sys.executable, "acl/v2/gen/generate.py", "plan", "--what", "1a", "--no-tokenizer", "--rx", str(tmp / "rx_hole.csv")], capture_output=True, text=True); ok(cli.returncode == 1 and cli.stderr.startswith("STOP: ") and "BM0241" in cli.stderr)
for p in ("replies_pool_s11.jsonl", "replies_1a_s11.jsonl.partial/P0_00000.jsonl", "replies_1a_s11.jsonl.partial/meta.json", ".x.jsonl.h.1.partial", "x.jsonl.lock"):
    ok(subprocess.run(["git", "check-ignore", "-q", "acl/v2/gen/" + p]).returncode in (0, 128), p)
sb = pathlib.Path("acl/v2/gen/run_gen_v2.sbatch").read_text(); ok("&& model_env" not in sb and "\nmodel_env\n" in sb and "set -euo pipefail" in sb)
head = sb.split("cd \"$ACL_ROOT\"")[0] + "echo REACHED\n"                        # run the lines before the job itself with a missing env file
p = subprocess.run(["bash", "-c", head], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp), "ARGS": "x", "ACL_ROOT": ".", "ACL_ENV": str(tmp / "absent.sh")}); ok(p.returncode != 0 and "REACHED" not in p.stdout)
ok("torch" not in sys.modules and "transformers" not in sys.modules)
print(f"ok: {n_checks} checks on rows, seeds, reuse, resume, join and sheets, all on synthetic data")
