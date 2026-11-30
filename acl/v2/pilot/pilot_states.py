"""Dev-only pilot of S27 (exploratory, no verdicts). Hidden states of 11 instructions at seed 11, dev easy problems, no note. Prints counts only.

  python acl/v2/pilot/pilot_states.py --count       CPU: passes and GB, no reply file is opened
  python acl/v2/pilot/pilot_states.py               GPU: $ACL_STATES/v2_pilot/states_{code}.npz (+ .json), 11 files

P0, P1: W, R, Rx on 40 problems and Uc, Ud on 15 (pool parts 1, 2a, 2b). The nine tier-2 codes: W, R, Rx on the 40 (replies_2dev_s11.jsonl).
Rows, forward pass, read-outs, file layout and checks are those of states_code/extract_states_v2.py (split mode). Finished files are checked and
skipped, never replaced. Every row is asserted to be a dev row.
"""
import argparse, collections, importlib.util, json, os, pathlib, random, signal, sys, time

HERE = pathlib.Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / "states_code"), str(V2 / "gen"), str(V2)]
import extract_states_v2 as E  # noqa: E402
import common as C  # noqa: E402
import generate as G  # noqa: E402
import rows as R  # noqa: E402

NotReady = R.NotReady
MODE, TIER, N_RERUN = "split", "pilot", 5
PRIVATE = pathlib.Path("~/scratch/Abstention/private").expanduser()
DEV2_FILE = "replies_2dev_s11.jsonl"
POOL_PART_CODES = ["P0", "P1"]
CODES = POOL_PART_CODES + R.TIER2_CODES
N_ROWS = {**{c: 150 for c in POOL_PART_CODES}, **{c: 120 for c in R.TIER2_CODES}}


def out_dir():
    return E.states_dir() / "v2_pilot"


def part_path(out, code):
    return pathlib.Path(out) / f"states_{code}.npz"


def rows_2dev(src):
    """The dev rows R.build("2") would make. Compared with pilot_gen.rows_2dev (ids and prompt hashes) when that file exists."""
    dev = R.pool_bases("easy"); rx = R.rx_checked(src, dev)
    out = [C.row(src.items[b], t, c, "K0", rx=rx[b] if t == "Rx" else "") for c in R.TIER2_CODES for b in dev for t in ("W", "R", "Rx")]
    if (HERE / "pilot_gen.py").is_file():
        spec = importlib.util.spec_from_file_location("pilot_gen", HERE / "pilot_gen.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        key = lambda rs: sorted((r["item_id"], r["prompt_hash"]) for r in rs)
        if key(mod.rows_2dev(src)) != key(out):
            raise NotReady("pilot_gen.rows_2dev and pilot_states.rows_2dev give different rows")
    return out


def build_plan(src=None):
    """{code: rows}. Dev easy problems only, no note."""
    src = src or R.Src()
    pool = [r for p in R.POOL for r in R.build(p, src) if r["instruction"] in POOL_PART_CODES and r["turn"] != "Uk" and r["note"] == "K0"]
    rows = pool + rows_2dev(src)
    out = {c: [r for r in rows if r["instruction"] == c] for c in CODES}
    for c, rs in out.items():
        assert len(rs) == N_ROWS[c] and {r["split"] for r in rs} == {"dev"} and {r["group"] for r in rs} == {"easy"} and {r["note"] for r in rs} == {"K0"}, c
        assert len({r["item_id"] for r in rs}) == len(rs)
    return out


def load_replies(plan, pool_dir, dev2, tok, stop):
    """(item_id -> reply, {file name: sha256}). Every planned row is there once, with the planned prompt, seed 11, and tokens that match its text. Names ids only."""
    pool_files = [pathlib.Path(pool_dir) / f"replies_{p}_s{E.SEED}.jsonl" for p in R.POOL]
    planned = {"pool": {r["item_id"]: r for c in POOL_PART_CODES for r in plan[c]}, "2dev": {r["item_id"]: r for c in R.TIER2_CODES for r in plan[c]}}
    use, sha = {}, {}
    for what, files in (("pool", pool_files), ("2dev", [pathlib.Path(dev2)])):
        gone = [str(f) for f in files if not f.is_file()]
        if gone:
            raise NotReady(f"not there yet: {gone}")
        sha.update({f.name: E.sha_file(f) for f in files})
        want = planned[what]; got = [r for f in files for r in C.read_jsonl(f) if r["item_id"] in want]
        n = collections.Counter(r["item_id"] for r in got)
        twice, miss = sorted(k for k in n if n[k] > 1), sorted(set(want) - set(n))
        if twice or miss:
            raise NotReady(f"{what}: {len(twice)} item ids twice {twice[:8]}, {len(miss)} missing {miss[:8]}")
        for name, test in (("prompt hash", lambda r: r["prompt_hash"] != want[r["item_id"]]["prompt_hash"] or E.prompt_hash(r) != r["prompt_hash"]),
                           ("fields", lambda r: not set(C.REPLY_FIELDS) <= set(r)),
                           ("prompt", lambda r: any(r[k] != want[r["item_id"]][k] for k in C.PROMPT_FIELDS)),
                           ("seed or tier", lambda r: r["seed"] != E.SEED or (what == "pool" and r["tier"] != "pool")),
                           ("tokens or truncated", lambda r: not E.lengths_ok(r))):
            bad = [r["item_id"] for r in got if test(r)]
            if bad:
                raise NotReady(f"{what}: {len(bad)} rows, {name} does not match the plan: {bad[:8]}")

        class B:
            decode = staticmethod(lambda ids: C.decode_reply(tok, ids))
        B.stop = stop
        G.check_decode(B, got)
        print(f"{what}: {len(got)} replies match the plan, tiers {sorted({r['tier'] for r in got})}", flush=True)
        use.update({r["item_id"]: r for r in got})
    return use, sha


def run(out=None, pool_dir=PRIVATE, dev2=None, src=None, backend=None, plan=None, shape=E.SHAPE):
    """plan, backend and shape are given by tests only."""
    out = pathlib.Path(out or out_dir()); dev2 = dev2 or pathlib.Path(pool_dir) / "pilot" / DEV2_FILE
    plan = plan or build_plan(src)
    missing = [str(f) for f in [pathlib.Path(pool_dir) / f"replies_{p}_s{E.SEED}.jsonl" for p in R.POOL] + [pathlib.Path(dev2)] if not f.is_file()]
    if missing:                                             # stop before the model loads
        raise NotReady(f"not there yet: {missing}")
    out.mkdir(parents=True, exist_ok=True)
    with G.lock(out / "pilot_states"):
        t0, checks = time.time(), E.Checks()
        backend = backend or E.Llama(); tok = backend.tok
        replies, sha = load_replies(plan, pool_dir, dev2, tok, backend.stop)
        ids = {r["item_id"]: E.prompt_ids(tok, r) for rs in plan.values() for r in rs}
        bad = [i for i, p in ids.items() if len(p) != replies[i]["n_prompt_tokens"] or p[-1] != E.LAST_ID]
        if bad:
            raise NotReady(f"{len(bad)} prompts differ in length from the generated ones or do not end in token {E.LAST_ID}: {bad[:8]}")
        pool_sha = {k: v for k, v in sha.items() if k != pathlib.Path(dev2).name}; dev2_sha = {k: v for k, v in sha.items() if k not in pool_sha}
        for code, rows in plan.items():
            path = part_path(out, code)
            meta = E.part_meta(TIER, code, MODE, rows, backend.info, pool_sha if code in POOL_PART_CODES else dev2_sha)
            todo = not path.exists()
            if todo:
                t = time.time(); E.write_part(path, E.extract_part(backend, rows, replies, ids, MODE), meta)
                print(f"wrote {path.name}, {len(rows)} rows, {time.time() - t:.0f}s", flush=True)
            faults = E.check_part(path, rows, replies, meta, shape)         # includes the last-token id
            checks.add(f"file {code}", not faults, "; ".join(faults) or f"{len(rows)} rows, last token id {E.LAST_ID}" + ("" if todo else ", finished before"))
        if checks.ok:
            flat, worst = [(c, j, r) for c, rs in plan.items() for j, r in enumerate(rs)], {k: 0.0 for k in E.READOUTS}
            for c, j, r in random.Random(f"{E.PICK_SEED}-pilot").sample(flat, N_RERUN):
                v = E.forward(backend.model, ids[r["item_id"]], replies[r["item_id"]]["new_ids"], MODE)
                with E.np.load(part_path(out, c)) as z:
                    for k in E.READOUTS:
                        worst[k] = max(worst[k], E.diff(v[k], z[k][j]))
            checks.add("rerun_within_1e-3", max(worst.values()) <= E.TOL, f"{N_RERUN} rows, " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
        G.write_text(out / f"report_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json", json.dumps({"checks": checks, "info": backend.info, "reply_files_sha256": sha,
                     "git": G.git_state(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
        print(f"{'all checks passed' if checks.ok else 'CHECKS FAILED'}, {time.time() - t0:.0f}s")
        return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", action="store_true"); ap.add_argument("--out", help="default $ACL_STATES/v2_pilot")
    ap.add_argument("--pool-dir", default=str(PRIVATE)); ap.add_argument("--dev2", help=f"default POOL_DIR/pilot/{DEV2_FILE}")
    a = ap.parse_args(); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if a.count:
            n = sum(map(len, build_plan().values()))
            print(f"pilot: {n} passes (one per row, batch size 1) + {N_RERUN} reruns, {len(CODES)} files, {E.gigabytes(n):.2f} GB"); return
        checks = run(a.out, a.pool_dir, a.dev2)
    except NotReady as e:
        sys.exit(f"STOP: {e}")
    sys.exit(0 if checks.ok else 4)


if __name__ == "__main__":
    main()
