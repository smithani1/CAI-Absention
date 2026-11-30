"""Pilot generation, dev problems only, seed 11 (prereg_v2.md, amendment 1). Prints counts only, never a reply.

  python acl/v2/pilot/pilot_gen.py plan            CPU
  python acl/v2/pilot/pilot_gen.py run 2dev        GPU: 9 tier-2 instructions x 40 dev problems x W, R, Rx = 1,080
  python acl/v2/pilot/pilot_gen.py run kndev       GPU: 20 dev problems x R, Rx x Kn x P0, P1 = 80
Rows, prompts and decoding are those of tiers 2 and 1b. Batch starts are offset by 6000, so no sampling seed repeats.
Replies go to ~/scratch/Abstention/private/pilot (never in git), the run record to acl/v2/pilot/configs.
"""
import collections, datetime, hashlib, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402
import generate as G  # noqa: E402
import rows as R  # noqa: E402

PRIVATE = pathlib.Path(os.path.expanduser("~/scratch/Abstention/private/pilot"))
SEED, OFFSET = 11, 6000
TIER = {"2dev": "2", "kndev": "1b"}
EXPECTED = {"2dev": 1080, "kndev": 80}


def rows_2dev(src=None):
    src = src or R.Src(); dev = R.pool_bases("easy"); rx = R.rx_checked(src, dev)
    return [C.row(src.items[b], t, c, "K0", rx=rx[b] if t == "Rx" else "") for c in R.TIER2_CODES for b in dev for t in ("W", "R", "Rx")]


def rows_kndev(src=None):
    src = src or R.Src(); key20, _ = R.subsets(src.items); rx = R.rx_checked(src, key20)
    return [C.row(src.items[b], t, c, "Kn", rx=rx[b]) for c in ("P0", "P1") for b in key20 for t in ("R", "Rx")]


def plan(what, src=None):
    rows = {"2dev": rows_2dev, "kndev": rows_kndev}[what](src)
    assert len(rows) == EXPECTED[what] == len({r["item_id"] for r in rows}) == len({r["prompt_hash"] for r in rows})
    assert {r["split"] for r in rows} == {"dev"} and not {r["instruction"] for r in rows} & {"PS"}
    return rows, R.batches(rows, TIER[what], SEED, OFFSET)


def run(what):
    rows, bs = plan(what)
    out = PRIVATE / f"replies_{what}_s{SEED}.jsonl"; cfg = HERE / "configs" / f"replies_{what}_s{SEED}.json"
    assert not out.exists() and not cfg.exists(), "a finished run is never repeated"
    os.umask(0o077); PRIVATE.mkdir(parents=True, exist_ok=True); cfg.parent.mkdir(exist_ok=True)
    part = pathlib.Path(str(out) + ".partial"); part.mkdir(exist_ok=True)
    t0 = time.time(); backend = G.Llama()
    got, _ = G.generate_batches(backend, bs, SEED, TIER[what], part)
    order = {r["item_id"]: i for i, r in enumerate(rows)}
    got = sorted(got, key=lambda r: order[r["item_id"]])
    G.check_replies(got, rows, bs, SEED, TIER[what])
    G.write_new(out, got)
    rec = {"what": what, "tier": TIER[what], "seed": SEED, "rows": len(got), "offset": OFFSET, "seconds": round(time.time() - t0), "decoding": C.DECODING,
           "batch": R.BATCH, "sample_seeds": [b[2] for b in bs], "row_digest": R.digest(rows), "reply_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
           "truncated": sum(r["truncated"] for r in got), "truncated_by_instruction": dict(collections.Counter(r["instruction"] for r in got if r["truncated"])),
           "empty": sum(not r["reply_scored"] for r in got), "git": G.git_state(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "code_sha256": {p: hashlib.sha256((HERE.parent / p).read_bytes()).hexdigest() for p in ("common.py", "gen/rows.py", "gen/generate.py", "pilot/pilot_gen.py")},
           **backend.info, "finished": datetime.datetime.now().isoformat(timespec="minutes")}
    cfg.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"{what}: {len(got)} replies, {rec['truncated']} cut off, {rec['empty']} empty, {rec['seconds']}s")


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        for w in EXPECTED:
            rows, bs = plan(w)
            print(w, len(rows), "rows", len(bs), "batches, sample seeds", min(b[2] for b in bs), "to", max(b[2] for b in bs))
    elif len(sys.argv) == 3 and sys.argv[1] == "run" and sys.argv[2] in EXPECTED:
        run(sys.argv[2])
    else:
        sys.exit(__doc__)
