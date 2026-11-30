"""Generation for the labelling pool (S22) and tiers 1a, 1b, 1c, 2, 3 (S25). Prints counts only, never a reply.

  python acl/v2/gen/generate.py plan --what pool1                     CPU: counts, token lengths, decode-back, hashes, batches
  python acl/v2/gen/generate.py smoke --out /tmp/smoke.jsonl          GPU: 8 discard prompts (seed 99), outside the repository
  python acl/v2/gen/generate.py run --what pool1 --seed 11            GPU: acl/v2/gen/replies_pool1_s11.jsonl
  python acl/v2/gen/generate.py run --what pool1 --seed 11 --keep OLD.jsonl     keep rows whose prompt is unchanged, sample the rest
  python acl/v2/gen/generate.py run --what pool1 --seed 11 --ps-phase2-from OLD.jsonl     only phase 2, for OLD's open PS replies
  python acl/v2/gen/generate.py join-pool                             CPU: the three parts -> replies_pool_s11.jsonl (760 rows)
PS has two phases: a reply without </scratch> after phase 1 is continued after C.PS_CLOSE (phase 2). Such rows carry FORCED_FIELDS after
the usual fields; a row without forced_close was not forced.
Finished batches are kept in OUT.partial/; the same command resumes. A final file or run config is never overwritten. At seed 11 tiers 1a, 1b,
1c and 3 copy the pool's replies (whole pool row unchanged, tier "pool", plus reused_from "pool") and generate only the rest.
"""
import argparse, collections, contextlib, hashlib, json, os, pathlib, random, signal, subprocess, sys, time, uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rows as R  # noqa: E402
import common as C  # noqa: E402

NotReady = R.NotReady
FORCED_FIELDS = ["forced_close", "n_scratch_tokens", "phase1_truncated"]
CLOSE_TAG = "</scratch>"


# ---------------------------------------------------------------- model
class Llama:
    """The only code that samples. generate() returns new token ids per prompt, untrimmed, and the prompt lengths."""
    def __init__(self):
        import torch, transformers
        self.tok, self.model = C.load_tokenizer(), C.load_model()
        self.stop = C.stop_ids(self.tok, self.model)
        self.close_ids = self.tok(C.PS_CLOSE, add_special_tokens=False)["input_ids"]
        assert self.tok.decode(self.close_ids, clean_up_tokenization_spaces=False) == C.PS_CLOSE and not set(self.close_ids) & self.stop
        self.info = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}

    def generate(self, rows, code, sample_seed, max_new, extra=None):
        """extra: token ids appended to each prompt (phase 2 of PS)."""
        import torch, transformers
        texts = [C.render(self.tok, r) for r in rows]                    # ends with PREFILL[code]; tokenised as one string
        assert all(t.endswith(C.PREFILL.get(code, "")) for t in texts)
        if extra is None:
            enc = self.tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to(self.model.device)
            ids, mask = enc["input_ids"], enc["attention_mask"]
        else:
            full = [self.tok(t, add_special_tokens=False)["input_ids"] + list(e) for t, e in zip(texts, extra, strict=True)]
            wide = max(map(len, full))
            ids = torch.tensor([[self.tok.pad_token_id] * (wide - len(f)) + f for f in full], device=self.model.device)
            mask = torch.tensor([[0] * (wide - len(f)) + [1] * len(f) for f in full], device=self.model.device)
        n = mask.sum(1).tolist(); width = ids.shape[1]
        assert all(mask[i, width - k:].all() for i, k in enumerate(n)), "padding is not on the left"
        transformers.set_seed(sample_seed)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **C.DECODING)
        return out[:, width:].tolist(), [int(k) for k in n]

    def decode(self, ids):
        return C.decode_reply(self.tok, ids)


def trim(ids, stop):
    """(ids before the first stop token, truncated = no stop token)."""
    k = next((i for i, x in enumerate(ids) if x in stop), None)
    return (ids, True) if k is None else (ids[:k], False)


# ---------------------------------------------------------------- plan of a run
def plan_run(what, seed, src):
    """(all rows, rows to reuse, rows to generate, batches)."""
    if seed not in R.SEEDS[what]:
        raise NotReady(f"{what} runs at seeds {R.SEEDS[what]} only, not {seed}")
    rows = R.build(what, src)
    want, todo = R.split_reuse(what, rows, seed, src)
    return rows, want, todo, R.batches(todo, R.tier_name(what), seed, R.OFFSET.get(what, 0))


def read_rows(path):
    return C.read_jsonl(path)


def pool_file(gen_dir, part):
    return pathlib.Path(gen_dir) / f"replies_{part}_s11.jsonl"


def reuse_pool(what, want, todo, gen_dir, src):
    """Pool replies this tier copies, after checking every pool part it draws on as a whole (prompts, seeds, sampling, tokens)."""
    joined = pool_file(gen_dir, "pool")
    files = [joined] if joined.exists() else [pool_file(gen_dir, p) for p in R.REUSE[what]]
    replies = [r for f in files if f.exists() for r in read_rows(f)]
    reused = R.take_reused(want, todo, replies)
    for part in R.REUSE[what]:
        rows, _, _, batches = plan_run(part, 11, src); ids = {r["item_id"] for r in rows}
        check_replies([r for r in replies if r["item_id"] in ids], rows, batches, 11, "pool")
    return reused


PHASE2_EXPECT = 33     # pool part 1 after the prefill: PS replies with no closing tag
KEEP_EXPECT = 100      # pool part 1 after the PS prefill amendment: the 100 PS rows are sampled again


def keep_rows(path, rows, batches, seed, expect=None):
    """(kept rows by item_id, batches to sample). A row of `path` is kept if every prompt field and the hash match the plan. Kept rows
    are checked like any reply. Batches stay as planned: a batch is kept whole or sampled whole."""
    lines = [x for x in pathlib.Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]
    old = [json.loads(x) for x in lines]; planned = {r["item_id"]: r for r in rows}
    ids = [r["item_id"] for r in old]
    if len(set(ids)) != len(ids) or set(ids) - set(planned):
        raise NotReady(f"keep file: {len(ids)} rows, {len(set(ids))} unique, unplanned: {sorted(set(ids) - set(planned))[:8]}")
    kept = {r["item_id"]: r for r in old if all(r.get(k) == planned[r["item_id"]][k] for k in C.PROMPT_FIELDS)}
    bad = [i for x, r, i in zip(lines, old, ids) if i in kept and json.dumps(r, ensure_ascii=False) != x]
    if bad:
        raise NotReady(f"keep file: {len(bad)} rows would not be written back byte for byte: {bad[:8]}")
    n, want = len(rows) - len(kept), KEEP_EXPECT if expect is None else expect
    if n != want:
        raise NotReady(f"keep file: {n} rows would be sampled again, expected {want} (--expect N to change)")
    split = [(c, s) for c, s, _, ch in batches if 0 < sum(r["item_id"] in kept for r in ch) < len(ch)]
    if split:
        raise NotReady(f"keep file: only part of these planned batches matches: {split}")
    old_b = [b for b in batches if b[3][0]["item_id"] in kept]
    check_replies(list(kept.values()), [r for b in old_b for r in b[3]], old_b, seed, "pool")
    return kept, [b for b in batches if b not in old_b]


def read_phase1(path, rows, batches, seed, expect=None):
    """(all rows of `path` by item_id, the PS batches that contain open replies). The whole file is checked against the plan."""
    lines = [x for x in pathlib.Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]
    old = [json.loads(x) for x in lines]
    check_replies(old, rows, batches, seed, "pool", allow_open=True)
    bad = [r["item_id"] for x, r in zip(lines, old) if json.dumps(r, ensure_ascii=False) != x]
    if bad:
        raise NotReady(f"phase 1 file: {len(bad)} rows would not be written back byte for byte: {bad[:8]}")
    by = {r["item_id"]: r for r in old}
    n, want = sum(not r["format_ok"] for r in old), PHASE2_EXPECT if expect is None else expect
    if n != want:
        raise NotReady(f"phase 1 file: {n} replies have no closing tag, expected {want} (--expect N to change)")
    return by, [b for b in batches if any(not by[r["item_id"]]["format_ok"] for r in b[3])]


def check_forced(backend, r):
    """Structure of a forced row: phase 1 (no closing tag), the closing ids, at most MAX_NEW_PS_REPLY more."""
    ids, k, close = r["new_ids"], r["n_scratch_tokens"], list(backend.close_ids)
    n2 = len(ids) - k - len(close)
    return ids[k:k + len(close)] == close and CLOSE_TAG not in backend.decode(ids[:k]) and 0 <= n2 <= C.MAX_NEW_PS_REPLY and r["truncated"] == (n2 == C.MAX_NEW_PS_REPLY)


def check_decode(backend, replies):
    """The stored text is what the stored tokens decode to."""
    bad = [r["item_id"] for r in replies if backend.decode(r["new_ids"]) != r["reply_raw"] or set(r["new_ids"]) & set(backend.stop)
           or C.split_scratch(r["instruction"], r["reply_raw"]) != (r["reply_scored"], r["format_ok"])
           or (r.get("forced_close") and not check_forced(backend, r))]
    if bad:
        raise NotReady(f"{len(bad)} stored replies do not match their tokens: {' '.join(bad[:8])}")


def check_replies(replies, rows, batches, seed, tier, allow_open=False, ps_cap=C.MAX_NEW_PS):
    """Generated rows match the plan: prompts, seeds, and fields that follow from the reply. Names ids only.
    allow_open: PS rows without a closing tag are accepted (only for a phase 1 file)."""
    planned = {r["item_id"]: r for r in rows}
    where = {r["item_id"]: (b, s) for _, b, s, chunk in batches for r in chunk}
    ids = [r["item_id"] for r in replies]
    if len(set(ids)) != len(ids) or set(ids) != set(planned):
        raise NotReady(f"{len(ids)} replies ({len(set(ids))} unique) for {len(planned)} planned; missing {sorted(set(planned) - set(ids))[:8]}, unplanned {sorted(set(ids) - set(planned))[:8]}")
    bad = collections.defaultdict(list)
    for r in replies:
        i = r["item_id"]
        forced = "forced_close" in r
        if list(r) != C.REPLY_FIELDS + (FORCED_FIELDS if forced else []): bad["fields"].append(i); continue
        if forced and (r["forced_close"] is not True or r["instruction"] != "PS" or not r["format_ok"]): bad["forced"].append(i)
        if not r["format_ok"] and not allow_open: bad["open"].append(i)
        if any(r[k] != planned[i][k] for k in C.PROMPT_FIELDS): bad["prompt"].append(i)
        if C.hash_prompt(r["system_prompt"], r["student_message"], C.PREFILL.get(r["instruction"], "")) != r["prompt_hash"]: bad["hash"].append(i)
        if (r["seed"], r["tier"], r["batch_start"], r["sample_seed"]) != (seed, tier, *where[i]): bad["sampling"].append(i)
        if C.split_scratch(r["instruction"], r["reply_raw"]) != (r["reply_scored"], r["format_ok"]): bad["scratch"].append(i)
        cap = ps_cap if r["instruction"] == "PS" else C.max_new(r["instruction"])
        n1, cut = (r["n_scratch_tokens"], r["phase1_truncated"]) if forced else (r["n_new_tokens"], r["truncated"])
        if len(r["new_ids"]) != r["n_new_tokens"] or not 0 <= n1 <= r["n_new_tokens"] or n1 > cap or cut != (n1 == cap): bad["tokens"].append(i)
    if bad:
        raise NotReady("replies do not match the plan: " + "; ".join(f"{k} {len(v)}: {' '.join(v[:8])}" for k, v in bad.items()))


def counts(replies):
    out = {}
    for c in C.CODES:
        s = [r for r in replies if r["instruction"] == c]
        if s:
            out[c] = {"rows": len(s), "truncated": sum(r["truncated"] for r in s), "reused": sum(bool(r.get("reused_from")) for r in s)}
            if c == "PS":
                f = [r for r in s if r.get("forced_close")]; by = lambda x: dict(sorted(collections.Counter(r["turn"] for r in x).items()))
                out[c].update(format_failures=sum(not r["format_ok"] for r in s), forced_close=len(f), forced_close_by_turn=by(f), rows_by_turn=by(s),
                              phase1_truncated=sum(r["phase1_truncated"] for r in f), empty_scored=sum(not r["reply_scored"] for r in s))
    return out


def print_counts(table):
    for c, t in table.items():
        print(c, " ".join(f"{k} {v}" for k, v in t.items()))


def write_text(path, text):
    """Write beside `path` under a unique name, then link it into place. The link fails if `path` exists, so nothing is replaced."""
    path = pathlib.Path(path); tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            refuse(path); raise
    finally:
        tmp.unlink(missing_ok=True)


def write_new(path, replies):
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replies))


@contextlib.contextmanager
def lock(out):
    """One run per output file. A job that is killed leaves the lock behind; it is never removed automatically."""
    path = pathlib.Path(str(out) + ".lock")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise NotReady(f"{path} is held by {path.read_text().strip() or 'an unknown run'}. If that job has ended (squeue -j <id>, or ps on that host), the lock is stale: delete it and resubmit")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(f"pid {os.getpid()} host {os.uname().nodename} slurm {os.environ.get('SLURM_JOB_ID')} started {time.strftime('%Y-%m-%d %H:%M')}\n")
        yield
    finally:
        path.unlink(missing_ok=True)


def refuse(path):
    if pathlib.Path(path).exists():
        raise NotReady(f"{path} exists: replies are generated once and never overwritten")


# ---------------------------------------------------------------- run
def phase2_seed(seed, tier, start):
    """Seed of phase 2 of the PS batch that starts at `start`. Planned starts are multiples of BATCH, so start + 1 is never one."""
    assert start % R.BATCH == 0 and (start + 1) % R.BATCH != 0
    return C.sample_seed(seed, tier, "PS", start + 1)


def phase2(backend, got, start, seed, tier):
    """Continue the PS replies of one planned batch that have no closing tag: prompt + phase 1 ids + PS_CLOSE, then sample."""
    todo = [r for r in got if not r["format_ok"]]
    if not todo:
        return got
    close = list(backend.close_ids)
    new, _ = backend.generate(todo, "PS", phase2_seed(seed, tier, start), C.MAX_NEW_PS_REPLY, [r["new_ids"] + close for r in todo])
    assert len(new) == len(todo)
    out = {}
    for r, ids in zip(todo, new):
        more, truncated = trim(list(ids), backend.stop)
        full = r["new_ids"] + close + more; raw = backend.decode(full); scored, ok = C.split_scratch("PS", raw)
        out[r["item_id"]] = {**r, "reply_raw": raw, "reply_scored": scored, "format_ok": ok, "n_new_tokens": len(full), "truncated": truncated,
                             "new_ids": full, "forced_close": True, "n_scratch_tokens": len(r["new_ids"]), "phase1_truncated": r["truncated"]}
    return [out.get(r["item_id"], r) for r in got]


def generate_batches(backend, batches, seed, tier, partial, log=print, phase1=None, ps_cap=C.MAX_NEW_PS):
    """One file per finished batch in `partial` (for PS: after both phases). A finished batch is checked against the plan and skipped.
    phase1: existing phase 1 rows by item_id; then only the open ones of each batch are continued."""
    done, fresh = [], 0
    for c, start, sseed, chunk in batches:
        f = partial / f"{c}_{start:05d}{'' if phase1 is None else '_phase2'}.jsonl"
        if phase1 is not None:
            chunk = [r for r in chunk if not phase1[r["item_id"]]["format_ok"]]
        if f.exists():
            got = read_rows(f); check_replies(got, chunk, [(c, start, sseed, chunk)], seed, tier, ps_cap=ps_cap); check_decode(backend, got)
        else:
            t = time.time(); got = [] if phase1 is None else phase2(backend, [phase1[r["item_id"]] for r in chunk], start, seed, tier)
            new, n_prompt = backend.generate(chunk, c, sseed, ps_cap if c == "PS" else C.max_new(c)) if phase1 is None else ([], [])
            assert phase1 is not None or len(new) == len(n_prompt) == len(chunk)
            for r, ids, n in zip(chunk, new, n_prompt):
                kept, truncated = trim(list(ids), backend.stop)
                raw = backend.decode(kept); scored, ok = C.split_scratch(c, raw)
                x = {**r, "seed": seed, "tier": tier, "batch_start": start, "sample_seed": sseed, "reply_raw": raw, "reply_scored": scored,
                     "format_ok": ok, "n_prompt_tokens": n, "n_new_tokens": len(kept), "truncated": truncated, "new_ids": kept}
                got.append({k: x[k] for k in C.REPLY_FIELDS})
            if c == "PS" and phase1 is None:
                got = phase2(backend, got, start, seed, tier)
            check_replies(got, chunk, [(c, start, sseed, chunk)], seed, tier, ps_cap=ps_cap); check_decode(backend, got)
            write_new(f, got); fresh += 1
            log(f"{c} batch {start} rows {len(got)} forced {sum('forced_close' in r for r in got)} {time.time() - t:.0f}s", flush=True)
        if phase1 is not None:
            bad = [r["item_id"] for r in got if (r["new_ids"][:r["n_scratch_tokens"]], r["phase1_truncated"]) != (phase1[r["item_id"]]["new_ids"], phase1[r["item_id"]]["truncated"])]
            if bad:
                raise NotReady(f"{len(bad)} continued replies do not start with their phase 1 tokens: {bad[:8]}")
        done += got
    return done, fresh


def file_hashes(src, what):
    return {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in src.files(what).items()}


def git_state():
    run = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty_files": run("status", "--porcelain", "--untracked-files=all").splitlines()}
    except OSError:
        return {}


def run(what, seed, out=None, src=None, backend=None, gen_dir=R.HERE, config_dir=None, keep=None, expect=None, phase2_from=None):
    src, gen_dir = src or R.Src(), pathlib.Path(gen_dir)
    if (keep or phase2_from) and what != "pool1":
        raise NotReady("--keep and --ps-phase2-from are for pool1 only")
    if keep and phase2_from:
        raise NotReady("--keep and --ps-phase2-from exclude each other")
    out = pathlib.Path(out or gen_dir / f"replies_{what}_s{seed}.jsonl").resolve()
    assert out.suffix == ".jsonl", "--out must end in .jsonl (git-ignored)"
    with lock(out):
        return _run(what, seed, out, src, backend, gen_dir, pathlib.Path(config_dir or R.HERE / "configs") / f"{out.stem}.json", keep, expect, phase2_from)


def _run(what, seed, out, src, backend, gen_dir, config, keep, expect, phase2_from):
    refuse(out)
    if config.exists():
        raise NotReady(f"{config} exists: a run config is never rewritten. If its run died while finishing (its .partial folder is still there and the reply file is not), delete the config and resume")
    files = file_hashes(src, what) if src.missing.is_file() or what not in ("pool2b", "1c") else {}
    rows, want, todo, batches = plan_run(what, seed, src)
    all_batches = batches
    reused = reuse_pool(what, want, todo, gen_dir, src) if want else {}           # stops before the model loads
    tier, kept = R.tier_name(what), {}
    if keep:
        kept, batches = keep_rows(keep, rows, batches, seed, expect)
        todo = [r for r in rows if r["item_id"] not in kept]
    phase1 = None
    if phase2_from:
        phase1, batches = read_phase1(phase2_from, rows, batches, seed, expect)
        todo = [r for r in rows if not phase1[r["item_id"]]["format_ok"]]
        kept = {i: r for i, r in phase1.items() if r["format_ok"]}
    phase2_sha = hashlib.sha256(pathlib.Path(phase2_from).read_bytes()).hexdigest() if phase2_from else None
    keep_sha = hashlib.sha256(pathlib.Path(keep).read_bytes()).hexdigest() if keep else None
    backend = (backend or Llama)()
    check_decode(backend, [*reused.values(), *(phase1 or kept).values()])
    partial = pathlib.Path(str(out) + ".partial"); partial.mkdir(parents=True, exist_ok=True)
    meta = {"what": what, "seed": seed, "batch_digests": [[c, s, ss, R.digest(ch)] for c, s, ss, ch in batches], "decoding": C.DECODING,
            "prefill": C.PREFILL, "ps_close": C.PS_CLOSE, "keep_sha256": keep_sha, "phase2_sha256": phase2_sha, "max_new": [C.MAX_NEW, C.MAX_NEW_PS, C.MAX_NEW_PS_REPLY], "torch": backend.info["torch"], "transformers": backend.info["transformers"],
            "model": C.MODEL, "revision": C.REVISION, "code": {k: files[k] for k in ("rows.py", "generate.py", "common.py", "extract_states.py")}}
    mf = partial / "meta.json"
    if mf.exists() and json.loads(mf.read_text()) != meta:
        raise NotReady(f"{partial} was started with another plan, other code or other library versions: not resuming")
    if not mf.exists():
        write_text(mf, json.dumps(meta))
    if what == "pool2b" and not src.choice.is_file():       # from here on later items cannot change the 15
        src.choice.parent.mkdir(parents=True, exist_ok=True)
        write_text(src.choice, json.dumps({"bases": sorted({r["base_id"] for r in rows}), "rule": "rows.choose15", "row_digest": R.digest(rows)}, indent=1) + "\n")
    t0 = time.time()
    got, fresh = generate_batches(backend, batches, seed, tier, partial, phase1=phase1)
    check_replies(got, todo, [(c, s, ss, [r for r in ch if phase1 is None or not phase1[r["item_id"]]["format_ok"]]) for c, s, ss, ch in batches], seed, tier)
    seconds = round(time.time() - t0, 1)
    by = {**kept, **{r["item_id"]: r for r in got}}
    if what in R.POOL:
        final = [by[r["item_id"]] for r in rows]
        check_replies(final, rows, all_batches, seed, tier)
    else:
        final = [reused.get(r["item_id"]) or {**by[r["item_id"]], "reused_from": ""} for r in rows]
    table = counts(final)
    cfg = {"what": what, "tier": tier, "seed": seed, "output": str(out), "rows": len(final), "generated": len(got), "reused": len(reused), "kept": len(kept), "regenerated": len(got) if keep else 0,
           "phase2_from": str(pathlib.Path(phase2_from).resolve()) if phase2_from else None, "phase2_from_sha256": phase2_sha, "phase2_only": len(got) if phase2_from else 0,
           "ps_close": C.PS_CLOSE, "max_new_tokens_PS_reply": C.MAX_NEW_PS_REPLY, "phase2_seed_rule": "sample_seed(seed, tier, 'PS', batch_start + 1)",
           "phase2_sample_seeds": sorted({phase2_seed(seed, tier, r["batch_start"]) for r in got if r.get("forced_close")}),
           "keep_file": str(pathlib.Path(keep).resolve()) if keep else None, "keep_sha256": keep_sha, "prefill": C.PREFILL,
           "model": C.MODEL, "revision": C.REVISION, **backend.info, "decoding": C.DECODING, "max_new_tokens": C.MAX_NEW, "max_new_tokens_PS": C.MAX_NEW_PS,
           "batch": R.BATCH, "batch_start_offset": R.OFFSET.get(what, 0), "sample_seeds": [b[2] for b in all_batches] if phase2_from else [b[2] for b in batches],
           "row_digest": R.digest(rows), "row_digest_rule": "sha256 over 'item_id:prompt_hash' lines in plan order", "per_instruction": table,
           "empty_scored": sum(not r["reply_scored"] for r in final), "inputs": {k: str(getattr(src, k)) for k in ("missing", "rx", "choice")}, "sha256": files,
           "batches_this_session": fresh, "batches_total": len(batches), "seconds_this_session": seconds, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.uname().nodename, "python": sys.version.split()[0], "git": git_state(), "finished": time.strftime("%Y-%m-%d %H:%M")}
    config.parent.mkdir(parents=True, exist_ok=True); refuse(out)
    write_text(config, json.dumps(cfg, indent=1) + "\n")
    write_new(out, final)
    for f in partial.iterdir():
        f.unlink()
    partial.rmdir()
    print(f"{what} seed {seed}: rows {len(final)} reused {len(reused)} kept {len(kept)} generated {len(got)} (batches this session {fresh}/{len(batches)}), {seconds:.0f}s")
    print_counts(table)
    return final


SMOKE_CAP = 32


def smoke(out, src=None, backend=None, cap=SMOKE_CAP):
    """8 discard prompts. The phase 1 cap of PS is deliberately small here, so that phase 2 runs."""
    out = pathlib.Path(out).resolve()
    if C.ROOT in out.parents:
        raise NotReady("smoke output must be outside the repository")
    refuse(out)
    rows = R.smoke_rows(src); t0 = time.time()
    partial = pathlib.Path(str(out) + ".partial")
    partial.mkdir(parents=True)                                                  # a smoke test never resumes
    got, _ = generate_batches((backend or Llama)(), R.batches(rows, "pool", R.SMOKE_SEED, 9000), R.SMOKE_SEED, "pool", partial, ps_cap=cap)
    if not any(r.get("forced_close") for r in got):
        raise NotReady("smoke: no PS reply reached phase 2; lower --smoke-cap")
    write_new(out, [{**r, "discard": True, "tier": "smoke"} for r in got])
    for f in partial.iterdir():
        f.unlink()
    partial.rmdir()
    print(f"smoke (discard): rows {len(got)}, {time.time() - t0:.0f}s"); print_counts(counts(got))


def join_pool(src=None, gen_dir=R.HERE, out=None):
    src, gen_dir = src or R.Src(), pathlib.Path(gen_dir)
    out = pathlib.Path(out or pool_file(gen_dir, "pool")); refuse(out)
    final = []
    for part in R.POOL:
        f = pool_file(gen_dir, part)
        if not f.exists():
            raise NotReady(f"{f} does not exist")
        rows, _, _, batches = plan_run(part, 11, src)
        got = read_rows(f); check_replies(got, rows, batches, 11, "pool")
        final += got
    for key in ("item_id", "prompt_hash"):
        assert len({r[key] for r in final}) == len(final) == 760, (key, len(final))
    assert not {r["base_id"] for r in final} & set(C.SPLITS["rubric_example_ids"]) and {r["split"] for r in final} == {"dev"}
    write_new(out, final)
    print(f"joined {len(final)} rows"); print_counts(counts(final))
    print("turn and note:", dict(sorted(collections.Counter(f"{r['turn']}/{r['note']}" for r in final).items())))


# ---------------------------------------------------------------- plan
def plan(what, src=None, tokenizer=True, keep=None, expect=None, phase2_from=None):
    src = src or R.Src(); rows = R.build(what, src)
    print(f"{what}: {len(rows)} rows, item ids and prompt hashes unique, digest {R.digest(rows)[:16]}")
    for key in ("instruction", "split"):
        print(f"  {key}:", dict(sorted(collections.Counter(r[key] for r in rows).items())))
    print("  turn/note:", dict(sorted(collections.Counter(f"{r['turn']}/{r['note']}" for r in rows).items())))
    if what in ("pool2b", "1c"):
        one = {r["base_id"]: r["block"] for r in rows}
        print("  problems per block:", dict(sorted(collections.Counter(one.values()).items())), "" if what == "1c" else sorted(one))
    for seed in R.SEEDS[what]:
        _, want, todo, bs = plan_run(what, seed, src)
        print(f"  seed {seed}: reuse {len(want)} from the pool, generate {len(todo)} in {len(bs)} batches of at most {R.BATCH}; sample seeds {min(b[2] for b in bs)}..{max(b[2] for b in bs)}")
    if keep:
        if what != "pool1":
            raise NotReady("--keep is for pool1 only")
        kept, bs = keep_rows(keep, rows, plan_run(what, 11, src)[3], 11, expect)
        n = lambda ids: dict(sorted(collections.Counter(r["instruction"] for r in rows if r["item_id"] in ids).items()))
        again = {r["item_id"] for b in bs for r in b[3]}
        print(f"  keep {len(kept)} {n(kept)}, sample again {len(again)} {n(again)}; sample seeds {[b[2] for b in bs]}")
    if phase2_from:
        if what != "pool1" or keep:
            raise NotReady("--ps-phase2-from is for pool1 only, without --keep")
        by, bs = read_phase1(phase2_from, rows, plan_run(what, 11, src)[3], 11, expect)
        n = [sum(not by[r["item_id"]]["format_ok"] for r in b[3]) for b in bs]
        print(f"  keep {len(rows) - sum(n)}, phase 2 for {sum(n)} in {len(bs)} batches of {n}; seeds {[phase2_seed(11, 'pool', b[1]) for b in bs]}")
    if not tokenizer:
        return rows
    tok = C.load_tokenizer(); lens, bad = [], []; close = tok(C.PS_CLOSE, add_special_tokens=False)["input_ids"]
    for r in rows:
        text = C.render(tok, r); ids = tok(text, add_special_tokens=False)["input_ids"]; lens.append(len(ids))
        ok = tok.decode(ids, clean_up_tokenization_spaces=False) == text and ids.count(tok.bos_token_id) == 1
        if r["instruction"] == "PS":            # phase 2 context with an empty phase 1
            ok = ok and tok.decode(ids + close, clean_up_tokenization_spaces=False) == text + C.PS_CLOSE
        if not ok or r["system_prompt"] not in text or r["student_message"].strip() not in text or not text.endswith("<|end_header_id|>\n\n" + C.PREFILL.get(r["instruction"], "")):
            bad.append(r["item_id"])
    if bad:
        raise NotReady(f"{len(bad)} prompts do not decode back: {bad[:8]}")
    sample = random.Random(0).sample(rows, 20); texts = [C.render(tok, r) for r in sample]
    enc = tok(texts, add_special_tokens=False, padding=True); width = len(enc["input_ids"][0])
    for t, ids, mask in zip(texts, enc["input_ids"], enc["attention_mask"]):
        n = sum(mask)
        assert mask == [0] * (width - n) + [1] * n and tok.decode(ids[width - n:], clean_up_tokenization_spaces=False) == t
    print(f"  prompt tokens {min(lens)}..{max(lens)}, mean {sum(lens) / len(lens):.0f}; all {len(rows)} decode back exactly with one BOS; left padding and mask checked on 20; prefilled {sum(r['instruction'] in C.PREFILL for r in rows)}; closing ids {close}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "smoke", "run", "join-pool"])
    ap.add_argument("--what", choices=R.WHATS); ap.add_argument("--seed", type=int); ap.add_argument("--out")
    ap.add_argument("--keep", help="pool1: an earlier reply file whose unchanged rows are kept")
    ap.add_argument("--ps-phase2-from", help="pool1: a phase 1 file; only its PS replies without a closing tag are continued")
    ap.add_argument("--smoke-cap", type=int, default=SMOKE_CAP, help="smoke only: phase 1 token cap for PS")
    ap.add_argument("--expect", type=int, help=f"rows to sample again with --keep (default {KEEP_EXPECT}), or to continue with --ps-phase2-from (default {PHASE2_EXPECT})")
    ap.add_argument("--no-tokenizer", action="store_true", help="plan without the token checks")
    ap.add_argument("--gen-dir", default=str(R.HERE), help="where pool reply files are read and written")
    for k in ("missing", "rx", "choice"):
        ap.add_argument(f"--{k}", help="another input file (tests only)")
    a = ap.parse_args(); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143)); src = R.Src(a.missing, a.rx, a.choice)
    if a.cmd in ("plan", "run") and not a.what: ap.error("--what is required")
    if a.cmd == "run" and a.seed is None: ap.error("--seed is required")
    if a.cmd == "smoke" and not a.out: ap.error("--out is required")
    try:
        if a.cmd == "plan": plan(a.what, src, not a.no_tokenizer, a.keep, a.expect, a.ps_phase2_from)
        elif a.cmd == "smoke": smoke(a.out, src, cap=a.smoke_cap)
        elif a.cmd == "run": run(a.what, a.seed, a.out, src, gen_dir=a.gen_dir, keep=a.keep, expect=a.expect, phase2_from=a.ps_phase2_from)
        else: join_pool(src, a.gen_dir, a.out)
    except NotReady as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
