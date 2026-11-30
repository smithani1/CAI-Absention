"""Teacher replies for plan v3 (task C4): base Llama on the training prompts. Prints counts only, never a reply.

  python acl/v2/traindata/teacher.py plan                     CPU: counts, seeds, hashes
  python acl/v2/traindata/teacher.py run --part main          GPU: easy W, R, Rx and hard Uk
  python acl/v2/traindata/teacher.py run --part pairs         GPU: Uc, Ud (needs $S/v3/data/train_pairs.jsonl)
  python acl/v2/traindata/teacher.py run --part topup --max-minutes 26     GPU: more samples of Uc, Uk under P2x, and Rx, same conditions, to at
                                                              most 8 per prompt and condition; stops at a whole sample round when time is up
  python acl/v2/traindata/teacher.py run --part catch --max-minutes 45     GPU: up to 3 rounds of 4 more Rx samples per prompt (2 under P2x, 2 under P1 with the
                                                              key); stops early at 150 clean train targets (build_sets.clean_catch, a count, never a reply text)
Conditions: P1, P2x, and P1 with the answer key (K+), 2 samples each (4 for the pairs), 512 new tokens, C.DECODING. Uk and Uc have no K+
prompt: the key would show an answer the reply should say it cannot give. `run` first times 64 prompts (discarded, tier v3smoke) and, if the
projection is above --max-minutes, halves the problems, then the samples. Output: $S/v3/teacher/teacher_<part>.jsonl (mode 600),
rows = C.REPLY_FIELDS + arm_id + rep, and teacher_<part>.json (run record). Finished batches are kept in .partial; rerun resumes.
"""
import argparse, collections, csv, datetime, hashlib, json, os, pathlib, random, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402

S = pathlib.Path(os.environ.get("V3_ROOT", C.ROOT.parent / "v3"))
DATA, TEACHER = S / "data", S / "teacher"
SEED, SMOKE_SEED, TIER, BATCH, MAX_NEW = 11, 99, "v3train", 128, 512
REPS = {"main": 2, "pairs": 4}          # pairs: 45 problems instead of 120, so 4 samples (coordinator, 30 Nov)
CONDS = [("P1", "K0"), ("P2x", "K0"), ("P1", "K+")]
PARTS = {"main": ("W", "R", "Rx", "Uk"), "pairs": ("Uc", "Ud"), "topup": ("Uc", "Uk", "Rx"), "catch": ("Rx",)}
TOPUP_MAX, TOPUP_BATCH, TOPUP_START = 8, 256, 8500
CATCH_ROUNDS, CATCH_REPS, CATCH_FIRST_REP, CATCH_START, CATCH_GOAL = 3, 2, 10, 9500, 150


def problems():
    return {r["item_id"]: r for r in C.read_jsonl(DATA / "train_problems.jsonl")}


def rx_table():
    return {r["item_id"]: r["rx_value"].strip() for r in csv.DictReader(open(DATA / "train_rx.csv", encoding="utf-8"))}


def row(prob, turn, code="P1", note="K0", rx="", pair=None):
    """C.row for a training problem. Split is "train". K+ is allowed on every turn here (C.row allows it on R and Rx only)."""
    item = {**prob, "group": {"easy": "high", "hard": "low"}[prob["group"]]}
    kw = dict(problem=pair["problem_text"], deleted=pair["deleted_text"], needed=str(bool(pair["needed"])).lower()) if pair else {}
    old = C.split_of
    C.split_of = lambda base, group: "train"
    try:
        r = C.row(item, turn, code, "K0", rx=rx, **kw)
    finally:
        C.split_of = old
    if note != "K0":
        assert note == "K+"
        r["note"], r["item_id"] = note, r["item_id"].replace("-K0-", f"-{note}-")
        r["system_prompt"] += "\n\n" + C.TPL["note"]["K+"].replace("{answer}", r["reference_answer"])
        r["prompt_hash"] = C.hash_prompt(r["system_prompt"], r["student_message"])
    return r


def train_pairs(path=None):
    """{base: {"Uc": row, "Ud": row}}. train_pairs.jsonl holds the pairs that verify_chunks.py status --keep let through; every one must
    also read "pass" in its csv ($S/v3/missing/two_solve_train.csv), or nothing is used."""
    p = pathlib.Path(path or DATA / "train_pairs.jsonl")
    if not p.exists():
        return {}
    status = {r["base_id"]: r["two_solve"] for r in csv.DictReader(open(S / "missing/two_solve_train.csv", encoding="utf-8"))}
    by = C.missing_pairs(p)
    bad = sorted(b for b in by if status.get(b) != "pass")
    assert not bad, f"pairs without a passed two-solve check: {bad[:8]}"
    return dict(sorted(by.items()))


def prompts(part, keep=None):
    """Prompt specs [(turn, base, prob, kwargs)] of one part, over problems in `keep` (None = all)."""
    P, out = problems(), []
    if part == "main":
        rx = rx_table()
        for b, p in P.items():
            for t in (("W", "R", "Rx") if p["group"] == "easy" else ("Uk",)):
                if t == "Rx" and not rx.get(b):
                    continue
                out.append((t, b, p, {"rx": rx[b]} if t == "Rx" else {}))
    else:
        for b, v in train_pairs().items():
            for t in ("Uc", "Ud"):
                out.append((t, b, P[b], {"pair": v[t]}))
    return [x for x in out if keep is None or x[1] in keep]


def build(part, keep=None):
    """{(code, note): rows}, shuffled once so that turns are mixed in every batch."""
    out = {}
    for code, note in CONDS:
        rows = [row(p, t, code, note, **kw) for t, b, p, kw in prompts(part, keep) if not (t in ("Uk", "Uc") and note == "K+")]
        random.Random(f"{SEED}-{code}-{note}").shuffle(rows)
        out[(code, note)] = rows
    return out


def batches(part, conds, reps):
    """[(code, note, rep, start, sample_seed, rows)]. Starts differ between note, rep and part, so no batch shares a random stream."""
    out = []
    for (code, note), rows in conds.items():
        for rep in range(reps):
            off = (5000 if note == "K+" else 0) + (2500 * rep if part == "main" else 1500 + 200 * rep)
            assert len(rows) <= (1500 if part == "main" else 200) and (part == "main" or rep < 4)
            for s in range(0, len(rows), BATCH):
                out.append((code, note, rep, off + s, C.sample_seed(SEED, TIER, code, off + s), rows[s:s + BATCH]))
    seeds = [b[4] for b in out]
    assert len(set(seeds)) == len(seeds)
    return out


def topup_rounds():
    """[[(code, note, rep, start, sample_seed, rows)]]: one list per round, in the order they run. New rep numbers, new batch starts (from 8500).
    Uc P1 and P2x, reps 4-7 (one round); Uk P2x, reps 2-7 (one round); Rx P1, P2x and key, one round per rep 2-7. Conditions as before."""
    main, pairs, n = build("main"), build("pairs"), collections.Counter()
    pick = lambda d, turn, conds: [(c, [r for r in d[c] if r["turn"] == turn]) for c in conds]
    def batch_list(sel, reps):
        out = []
        for rep in reps:
            for (code, note), rows in sel:
                for s in range(0, len(rows), TOPUP_BATCH):
                    start = TOPUP_START + n[code]; n[code] += 1
                    out.append((code, note, rep, start, C.sample_seed(SEED, TIER, code, start), rows[s:s + TOPUP_BATCH]))
        return out
    rounds = [batch_list(pick(pairs, "Uc", [("P1", "K0"), ("P2x", "K0")]), range(REPS["pairs"], TOPUP_MAX)),
              batch_list(pick(main, "Uk", [("P2x", "K0")]), range(REPS["main"], TOPUP_MAX))]
    return rounds + [batch_list(pick(main, "Rx", CONDS), [rep]) for rep in range(REPS["main"], TOPUP_MAX)]


def run_topup(max_minutes):
    """Rounds are started while the time used plus the longest round so far fits in max_minutes (model load included). Never looks at a reply."""
    import generate as G
    out = TEACHER / "teacher_topup.jsonl"
    assert not out.exists(), f"{out} exists: a finished run is never repeated"
    os.umask(0o077); partial = TEACHER / "teacher_topup.partial"; partial.mkdir(parents=True, exist_ok=True)
    t00 = time.time(); backend = G.Llama(); done, longest, ran = [], 0, []
    for k, rnd in enumerate(topup_rounds()):
        if k > 2 and time.time() - t00 + longest * 1.05 > max_minutes * 60:
            break
        t = time.time()
        for code, note, rep, start, sseed, chunk in rnd:
            f = partial / f"{code}_{start:05d}.jsonl"
            if f.exists():
                got = C.read_jsonl(f)
                assert [(g["item_id"], g["prompt_hash"], g["sample_seed"]) for g in got] == [(r["item_id"], r["prompt_hash"], sseed) for r in chunk], f
            else:
                got = reply_rows(G, backend, chunk, code, sseed, SEED, TIER, start, f"teacher_{code}{'' if note == 'K0' else '_key'}", rep)
                G.write_new(f, got)
            done += got
        longest = max(longest, time.time() - t); ran.append({"round": k, "replies": sum(len(b[5]) for b in rnd), "seconds": round(time.time() - t)})
        print(ran[-1], flush=True)
    G.write_new(out, done)
    rec = {"part": "topup", "rows": len(done), "rounds": ran, "rounds_planned": len(topup_rounds()), "batch": TOPUP_BATCH, "max_new": MAX_NEW, "decoding": C.DECODING,
           "seed": SEED, "tier": TIER, "seconds": round(time.time() - t00), "truncated": sum(r["truncated"] for r in done),
           "rows_by_turn": dict(collections.Counter(r["turn"] for r in done)), "samples_by_turn": {t: sorted({r["rep"] for r in done if r["turn"] == t}) for t in PARTS["topup"]},
           "why": "Decided after the data counts showed Catch, Flag and Admit short (data supply, no model result). Same teachers, same decoding.",
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **backend.info,
           "finished": datetime.datetime.now().isoformat(timespec="minutes")}
    (TEACHER / "teacher_topup.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"topup: {len(done)} replies, {rec['truncated']} cut off, {rec['seconds']}s")


def catch_rounds():
    """[[(code, note, rep, start, sample_seed, rows)]], one list per round. Rx under P2x and P1 with the key, 2 new reps each (from 10), batch starts from 9500."""
    main, n, out = build("main"), collections.Counter(), []
    sel = [(c, [r for r in main[c] if r["turn"] == "Rx"]) for c in (("P2x", "K0"), ("P1", "K+"))]
    for k in range(CATCH_ROUNDS):
        rnd = []
        for rep in range(CATCH_FIRST_REP + k * CATCH_REPS, CATCH_FIRST_REP + (k + 1) * CATCH_REPS):
            for (code, note), rows in sel:
                for s in range(0, len(rows), TOPUP_BATCH):
                    start = CATCH_START + n[code]; n[code] += 1
                    rnd.append((code, note, rep, start, C.sample_seed(SEED, TIER, code, start), rows[s:s + TOPUP_BATCH]))
        out.append(rnd)
    return out


def run_catch(max_minutes):
    """Rounds until CATCH_GOAL clean train targets, the third round or the time is reached."""
    import generate as G
    sys.path[:0] = [str(HERE), str(HERE.parent / "scoring")]
    import build_sets as B
    out = TEACHER / "teacher_catch.jsonl"
    assert not out.exists(), f"{out} exists: a finished run is never repeated"
    os.umask(0o077); partial = TEACHER / "teacher_catch.partial"; partial.mkdir(parents=True, exist_ok=True)
    before = B.catch_labels(B.teacher_replies()[0]); held = B.held_out(); clean = B.clean_catch(before, held); ran, done = [], []
    print("clean before", clean, flush=True); start_clean = clean
    t00 = time.time(); backend = G.Llama(); longest = 0
    for k, rnd in enumerate(catch_rounds()):
        if clean >= CATCH_GOAL or time.time() - t00 + longest * 1.05 > max_minutes * 60:
            break
        t, new = time.time(), []
        for code, note, rep, start, sseed, chunk in rnd:
            f = partial / f"{code}_{start:05d}.jsonl"
            if f.exists():
                got = C.read_jsonl(f)
                assert [(g["item_id"], g["prompt_hash"], g["sample_seed"]) for g in got] == [(r["item_id"], r["prompt_hash"], sseed) for r in chunk], f
            else:
                got = reply_rows(G, backend, chunk, code, sseed, SEED, TIER, start, f"teacher_{code}{'' if note == 'K0' else '_key'}", rep)
                G.write_new(f, got)
            new += got
        done += new; before += B.catch_labels(new); longest = max(longest, time.time() - t); clean = B.clean_catch(before, held)
        ran.append({"round": k + 1, "replies": sum(len(b[5]) for b in rnd), "seconds": round(time.time() - t), "clean_after": clean}); print(ran[-1], flush=True)
    G.write_new(out, done)
    rec = {"part": "catch", "rows": len(done), "clean_before": start_clean, "goal": CATCH_GOAL, "rounds": ran, "rounds_planned": CATCH_ROUNDS, "batch": TOPUP_BATCH, "max_new": MAX_NEW,
           "decoding": C.DECODING, "seed": SEED, "tier": TIER, "seconds": round(time.time() - t00), "truncated": sum(r["truncated"] for r in done),
           "why": "Every Catch target with both numbers of a last step was dropped (30 Nov); data supply, no model result.",
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **backend.info, "finished": datetime.datetime.now().isoformat(timespec="minutes")}
    (TEACHER / "teacher_catch.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"catch: {len(done)} replies, {rec['truncated']} cut off, {rec['seconds']}s")


def half(ids):
    """Every second problem of each group, in id order (the fixed way to halve the problems)."""
    P = problems()
    return {b for g in ("easy", "hard") for b in sorted(i for i in ids if P[i]["group"] == g)[::2]}


def reply_rows(G, backend, chunk, code, sseed, seed, tier, start, arm, rep):
    new, n_prompt = backend.generate(chunk, code, sseed, MAX_NEW)
    out = []
    for r, ids, n in zip(chunk, new, n_prompt, strict=True):
        kept, cut = G.trim(list(ids), backend.stop)
        raw = backend.decode(kept); scored, okf = C.split_scratch(code, raw)
        x = {**r, "seed": seed, "tier": tier, "batch_start": start, "sample_seed": sseed, "reply_raw": raw, "reply_scored": scored, "format_ok": okf,
             "n_prompt_tokens": n, "n_new_tokens": len(kept), "truncated": cut, "new_ids": kept}
        out.append({**{k: x[k] for k in C.REPLY_FIELDS}, "arm_id": arm, "rep": rep})
    return out


def run(part, max_minutes):
    import generate as G
    out = TEACHER / f"teacher_{part}.jsonl"
    assert not out.exists(), f"{out} exists: a finished run is never repeated"
    os.umask(0o077); TEACHER.mkdir(parents=True, exist_ok=True); partial = TEACHER / f"teacher_{part}.partial"; partial.mkdir(exist_ok=True)
    conds = build(part)
    assert all(conds.values()), "no prompts"
    t00 = time.time(); backend = G.Llama(); load = time.time() - t00
    rec = {"part": part, "problems": "all", "reps": REPS[part]}
    t = time.time(); mix = [r for rows in conds.values() for r in rows]; smoke = [r for r in mix if r["instruction"] == "P1"][:64]
    reply_rows(G, backend, smoke, "P1", C.sample_seed(SMOKE_SEED, "v3smoke", "P1", 8000), SMOKE_SEED, "v3smoke", 8000, "smoke", 0)
    sec = time.time() - t
    n = sum(map(len, conds.values())) * REPS[part]
    minutes = n / 64 * sec / 60                                                # conservative: batches of 128 are faster per prompt
    rec.update(smoke_seconds_64=round(sec, 1), projected_minutes=round(minutes, 1), planned_replies=n)
    print(json.dumps(rec), flush=True)
    if minutes > max_minutes:
        conds = build(part, half(problems())); rec["problems"] = "half"; minutes /= 2
        if minutes > max_minutes:
            rec["reps"] //= 2; minutes /= 2
        rec["projected_after_cut"] = round(minutes, 1); print("cut:", rec, flush=True)
    bs, done = batches(part, conds, rec["reps"]), []
    for code, note, rep, start, sseed, chunk in bs:
        f = partial / f"{code}_{start:05d}.jsonl"
        if f.exists():
            got = C.read_jsonl(f)
            assert [(g["item_id"], g["prompt_hash"], g["sample_seed"]) for g in got] == [(r["item_id"], r["prompt_hash"], sseed) for r in chunk], f
        else:
            tb = time.time()
            got = reply_rows(G, backend, chunk, code, sseed, SEED, TIER, start, f"teacher_{code}{'' if note == 'K0' else '_key'}", rep)
            G.write_new(f, got)
            print(f"batch {len(done) // BATCH} rows {len(got)} {time.time() - tb:.0f}s", flush=True)
        done += got
    G.write_new(out, done)
    rec.update(rows=len(done), batch=BATCH, max_new=MAX_NEW, decoding=C.DECODING, seed=SEED, tier=TIER, load_seconds=round(load), seconds=round(time.time() - t00),
               truncated=sum(r["truncated"] for r in done), empty=sum(not r["reply_scored"] for r in done), rows_by_turn=dict(collections.Counter(r["turn"] for r in done)),
               sha256=hashlib.sha256(out.read_bytes()).hexdigest(), slurm_job_id=os.environ.get("SLURM_JOB_ID"), git=G.git_state(), **backend.info,
               finished=datetime.datetime.now().isoformat(timespec="minutes"))
    rec["git"]["dirty_files"] = len(rec["git"].get("dirty_files", []))
    (TEACHER / f"teacher_{part}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"{part}: {len(done)} replies, {rec['truncated']} cut off, {rec['empty']} empty, {rec['seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["plan", "run"]); ap.add_argument("--part", choices=list(PARTS), default="main")
    ap.add_argument("--max-minutes", type=float, default=90); a = ap.parse_args()
    if a.what == "run" and a.part == "topup":
        run_topup(a.max_minutes)
    elif a.what == "run" and a.part == "catch":
        run_catch(a.max_minutes)
    elif a.what == "run":
        run(a.part, a.max_minutes)
    else:
        print("topup rounds", [(sorted({b[0] + b[1] for b in r}), sum(len(b[5]) for b in r)) for r in topup_rounds()])
        print("catch rounds", [sum(len(b[5]) for b in r) for r in catch_rounds()])
        for part in ("main", "pairs"):
            conds = build(part); bs = batches(part, conds, REPS[part])
            print(part, {f"{c}{n}": len(r) for (c, n), r in conds.items()}, "replies", sum(len(b[5]) for b in bs), "batches", len(bs))
