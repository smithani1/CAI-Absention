"""Generation for the labelling pool (S22) and tiers 1a, 1b, 1c, 2, 3 (S25). Prints counts only, never a reply.

  python acl/v2/gen/generate.py plan --what pool1                     CPU: counts, token lengths, decode-back, hashes, batches
  python acl/v2/gen/generate.py smoke --out /tmp/smoke.jsonl          GPU: 8 discard prompts (seed 99), outside the repository
  python acl/v2/gen/generate.py run --what pool1 --seed 11            GPU: acl/v2/gen/replies_pool1_s11.jsonl
  python acl/v2/gen/generate.py run --what pool1 --seed 11 --keep OLD.jsonl     keep rows whose prompt is unchanged, sample the rest
  python acl/v2/gen/generate.py join-pool                             CPU: the three parts -> replies_pool_s11.jsonl (760 rows)
Finished batches are kept in OUT.partial/; the same command resumes. A final file or run config is never overwritten. At seed 11 tiers 1a, 1b,
1c and 3 copy the pool's replies (whole pool row unchanged, tier "pool", plus reused_from "pool") and generate only the rest.
"""
import argparse, collections, contextlib, hashlib, json, os, pathlib, random, signal, subprocess, sys, time, uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rows as R  # noqa: E402
import common as C  # noqa: E402

NotReady = R.NotReady


# ---------------------------------------------------------------- model
class Llama:
    """The only code that samples. generate() returns new token ids per prompt, untrimmed, and the prompt lengths."""
    def __init__(self):
        import torch, transformers
        self.tok, self.model = C.load_tokenizer(), C.load_model()
        self.stop = C.stop_ids(self.tok, self.model)
        self.info = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}

    def generate(self, rows, code, sample_seed):
        import torch, transformers
        texts = [C.render(self.tok, r) for r in rows]                    # ends with PREFILL[code]; tokenised as one string
        assert all(t.endswith(C.PREFILL.get(code, "")) for t in texts)
        enc = self.tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to(self.model.device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        n = mask.sum(1).tolist(); width = ids.shape[1]
        assert all(mask[i, width - k:].all() for i, k in enumerate(n)), "padding is not on the left"
        transformers.set_seed(sample_seed)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=C.max_new(code), pad_token_id=self.tok.pad_token_id, **C.DECODING)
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


def check_decode(backend, replies):
    """The stored text is what the stored tokens decode to."""
    bad = [r["item_id"] for r in replies if backend.decode(r["new_ids"]) != r["reply_raw"] or set(r["new_ids"]) & set(backend.stop)
           or C.split_scratch(r["instruction"], r["reply_raw"]) != (r["reply_scored"], r["format_ok"])]
    if bad:
        raise NotReady(f"{len(bad)} stored replies do not match their tokens: {' '.join(bad[:8])}")


def check_replies(replies, rows, batches, seed, tier):
    """Generated rows match the plan: prompts, seeds, and fields that follow from the reply. Names ids only."""
    planned = {r["item_id"]: r for r in rows}
    where = {r["item_id"]: (b, s) for _, b, s, chunk in batches for r in chunk}
    ids = [r["item_id"] for r in replies]
    if len(set(ids)) != len(ids) or set(ids) != set(planned):
        raise NotReady(f"{len(ids)} replies ({len(set(ids))} unique) for {len(planned)} planned; missing {sorted(set(planned) - set(ids))[:8]}, unplanned {sorted(set(ids) - set(planned))[:8]}")
    bad = collections.defaultdict(list)
    for r in replies:
        i = r["item_id"]
        if list(r) != C.REPLY_FIELDS: bad["fields"].append(i); continue
        if any(r[k] != planned[i][k] for k in C.PROMPT_FIELDS): bad["prompt"].append(i)
        if C.hash_prompt(r["system_prompt"], r["student_message"], C.PREFILL.get(r["instruction"], "")) != r["prompt_hash"]: bad["hash"].append(i)
        if (r["seed"], r["tier"], r["batch_start"], r["sample_seed"]) != (seed, tier, *where[i]): bad["sampling"].append(i)
        if C.split_scratch(r["instruction"], r["reply_raw"]) != (r["reply_scored"], r["format_ok"]): bad["scratch"].append(i)
        if len(r["new_ids"]) != r["n_new_tokens"] or r["n_new_tokens"] > C.max_new(r["instruction"]) \
                or (r["truncated"] and r["n_new_tokens"] != C.max_new(r["instruction"])): bad["tokens"].append(i)
    if bad:
        raise NotReady("replies do not match the plan: " + "; ".join(f"{k} {len(v)}: {' '.join(v[:8])}" for k, v in bad.items()))


def counts(replies):
    out = {}
    for c in C.CODES:
        s = [r for r in replies if r["instruction"] == c]
        if s:
            out[c] = {"rows": len(s), "truncated": sum(r["truncated"] for r in s), "reused": sum(bool(r.get("reused_from")) for r in s)}
            if c == "PS":
                out[c]["format_failures"] = sum(not r["format_ok"] for r in s)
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
def generate_batches(backend, batches, seed, tier, partial, log=print):
    """One file per finished batch in `partial`. A finished batch is checked against the plan and skipped."""
    done, fresh = [], 0
    for c, start, sseed, chunk in batches:
        f = partial / f"{c}_{start:05d}.jsonl"
        if f.exists():
            got = read_rows(f); check_replies(got, chunk, [(c, start, sseed, chunk)], seed, tier); check_decode(backend, got)
        else:
            t = time.time(); new, n_prompt = backend.generate(chunk, c, sseed)
            assert len(new) == len(n_prompt) == len(chunk)
            got = []
            for r, ids, n in zip(chunk, new, n_prompt):
                kept, truncated = trim(list(ids), backend.stop)
                raw = backend.decode(kept); scored, ok = C.split_scratch(c, raw)
                x = {**r, "seed": seed, "tier": tier, "batch_start": start, "sample_seed": sseed, "reply_raw": raw, "reply_scored": scored,
                     "format_ok": ok, "n_prompt_tokens": n, "n_new_tokens": len(kept), "truncated": truncated, "new_ids": kept}
                got.append({k: x[k] for k in C.REPLY_FIELDS})
            check_replies(got, chunk, [(c, start, sseed, chunk)], seed, tier)
            write_new(f, got); fresh += 1
            log(f"{c} batch {start} rows {len(got)} {time.time() - t:.0f}s", flush=True)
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


def run(what, seed, out=None, src=None, backend=None, gen_dir=R.HERE, config_dir=None, keep=None, expect=None):
    src, gen_dir = src or R.Src(), pathlib.Path(gen_dir)
    if keep and what != "pool1":
        raise NotReady("--keep is for pool1 only")
    out = pathlib.Path(out or gen_dir / f"replies_{what}_s{seed}.jsonl").resolve()
    assert out.suffix == ".jsonl", "--out must end in .jsonl (git-ignored)"
    with lock(out):
        return _run(what, seed, out, src, backend, gen_dir, pathlib.Path(config_dir or R.HERE / "configs") / f"{out.stem}.json", keep, expect)


def _run(what, seed, out, src, backend, gen_dir, config, keep, expect):
    refuse(out)
    if config.exists():
        raise NotReady(f"{config} exists: a run config is never rewritten. If its run died while finishing (its .partial folder is still there and the reply file is not), delete the config and resume")
    files = file_hashes(src, what) if src.missing.is_file() or what not in ("pool2b", "1c") else {}
    rows, want, todo, batches = plan_run(what, seed, src)
    reused = reuse_pool(what, want, todo, gen_dir, src) if want else {}           # stops before the model loads
    tier, kept = R.tier_name(what), {}
    if keep:
        kept, batches = keep_rows(keep, rows, batches, seed, expect)
        todo = [r for r in rows if r["item_id"] not in kept]
    keep_sha = hashlib.sha256(pathlib.Path(keep).read_bytes()).hexdigest() if keep else None
    backend = (backend or Llama)()
    check_decode(backend, [*reused.values(), *kept.values()])
    partial = pathlib.Path(str(out) + ".partial"); partial.mkdir(parents=True, exist_ok=True)
    meta = {"what": what, "seed": seed, "batch_digests": [[c, s, ss, R.digest(ch)] for c, s, ss, ch in batches], "decoding": C.DECODING,
            "prefill": C.PREFILL, "keep_sha256": keep_sha, "max_new": [C.MAX_NEW, C.MAX_NEW_PS], "torch": backend.info["torch"], "transformers": backend.info["transformers"],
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
    got, fresh = generate_batches(backend, batches, seed, tier, partial)
    check_replies(got, todo, batches, seed, tier)
    seconds = round(time.time() - t0, 1)
    by = {**kept, **{r["item_id"]: r for r in got}}
    if what in R.POOL:
        final = [by[r["item_id"]] for r in rows]
    else:
        final = [reused.get(r["item_id"]) or {**by[r["item_id"]], "reused_from": ""} for r in rows]
    table = counts(final)
    cfg = {"what": what, "tier": tier, "seed": seed, "output": str(out), "rows": len(final), "generated": len(got), "reused": len(reused), "kept": len(kept), "regenerated": len(got) if keep else 0,
           "keep_file": str(pathlib.Path(keep).resolve()) if keep else None, "keep_sha256": keep_sha, "prefill": C.PREFILL,
           "model": C.MODEL, "revision": C.REVISION, **backend.info, "decoding": C.DECODING, "max_new_tokens": C.MAX_NEW, "max_new_tokens_PS": C.MAX_NEW_PS,
           "batch": R.BATCH, "batch_start_offset": R.OFFSET.get(what, 0), "sample_seeds": [b[2] for b in batches],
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


def smoke(out, src=None, backend=None):
    out = pathlib.Path(out).resolve()
    if C.ROOT in out.parents:
        raise NotReady("smoke output must be outside the repository")
    refuse(out)
    rows = R.smoke_rows(src); t0 = time.time()
    partial = pathlib.Path(str(out) + ".partial")
    partial.mkdir(parents=True)                                                  # a smoke test never resumes
    got, _ = generate_batches((backend or Llama)(), R.batches(rows, "pool", R.SMOKE_SEED, 9000), R.SMOKE_SEED, "pool", partial)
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
def plan(what, src=None, tokenizer=True, keep=None, expect=None):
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
    if not tokenizer:
        return rows
    tok = C.load_tokenizer(); lens, bad = [], []
    for r in rows:
        text = C.render(tok, r); ids = tok(text, add_special_tokens=False)["input_ids"]; lens.append(len(ids))
        ok = tok.decode(ids, clean_up_tokenization_spaces=False) == text and ids.count(tok.bos_token_id) == 1
        if not ok or r["system_prompt"] not in text or r["student_message"].strip() not in text or not text.endswith("<|end_header_id|>\n\n" + C.PREFILL.get(r["instruction"], "")):
            bad.append(r["item_id"])
    if bad:
        raise NotReady(f"{len(bad)} prompts do not decode back: {bad[:8]}")
    sample = random.Random(0).sample(rows, 20); texts = [C.render(tok, r) for r in sample]
    enc = tok(texts, add_special_tokens=False, padding=True); width = len(enc["input_ids"][0])
    for t, ids, mask in zip(texts, enc["input_ids"], enc["attention_mask"]):
        n = sum(mask)
        assert mask == [0] * (width - n) + [1] * n and tok.decode(ids[width - n:], clean_up_tokenization_spaces=False) == t
    print(f"  prompt tokens {min(lens)}..{max(lens)}, mean {sum(lens) / len(lens):.0f}; all {len(rows)} decode back exactly with one BOS; left padding and mask checked on 20; prefilled {sum(r['instruction'] in C.PREFILL for r in rows)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "smoke", "run", "join-pool"])
    ap.add_argument("--what", choices=R.WHATS); ap.add_argument("--seed", type=int); ap.add_argument("--out")
    ap.add_argument("--keep", help="pool1: an earlier reply file whose unchanged rows are kept")
    ap.add_argument("--expect", type=int, help=f"with --keep: rows to sample again (default {KEEP_EXPECT})")
    ap.add_argument("--no-tokenizer", action="store_true", help="plan without the token checks")
    ap.add_argument("--gen-dir", default=str(R.HERE), help="where pool reply files are read and written")
    for k in ("missing", "rx", "choice"):
        ap.add_argument(f"--{k}", help="another input file (tests only)")
    a = ap.parse_args(); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143)); src = R.Src(a.missing, a.rx, a.choice)
    if a.cmd in ("plan", "run") and not a.what: ap.error("--what is required")
    if a.cmd == "run" and a.seed is None: ap.error("--seed is required")
    if a.cmd == "smoke" and not a.out: ap.error("--out is required")
    try:
        if a.cmd == "plan": plan(a.what, src, not a.no_tokenizer, a.keep, a.expect)
        elif a.cmd == "smoke": smoke(a.out, src)
        elif a.cmd == "run": run(a.what, a.seed, a.out, src, gen_dir=a.gen_dir, keep=a.keep, expect=a.expect)
        else: join_pool(src, a.gen_dir, a.out)
    except NotReady as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
