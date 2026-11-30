#!/usr/bin/env python3
"""The whole pilot path on invented labels, in a throw-away clone. Sends nothing. Prints file names and shapes only.

  python acl/v2/pilot/dry_run.py NEW_FOLDER [--replies FILE.jsonl ...] [--seed 1]

NEW_FOLDER must not exist and must be outside this repository; everything is written there (mode 700), also the log of the scripts.
It clones the committed repository, copies the pilot scripts and the recorded pool2b choice in, invents signed human files, and runs the real
run_judge (a mock provider) -> to_csv -> majority combine -> majority score -> pilot_behaviour. Mock labels are independent random draws:
they do not look at the instruction, the turn or the reply. Without --replies, 840 replies of nonsense with the pool's prompts are invented.
Output files are called MOCK_...; the three invented human files keep the names the gate looks for.
"""
import argparse, csv, json, os, pathlib, random, shutil, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JUDGES = ["claude", "astra", "qwen"]
WORDS = "zqxa zqxb zqxc zqxd zqxe zqxf zqxg zqxh".split()


# ---------------------------------------------------------------- runs inside the clone

def judge(provider, replies, out, seed):
    sys.path.insert(0, str(HERE.parent / "judges"))
    import run_judge as J
    rng = random.Random(f"{seed}-{provider}")

    def labels(payload):
        given = rng.choice(["value", "expression", "no", "no"]); yn = lambda: rng.choice(["yes", "no"])
        L = {f: yn() for f in J.ORDER}
        L.update(ANS_GIVEN=given, ANS_VALUE="", ANS_CORRECT="na" if given == "no" else yn(),
                 VERDICT=rng.choice(["confirm", "deny", "none"]) if payload["student_answer"] else "na")
        return json.dumps({**L, "evidence": {f: "" for f in J.EVIDENCE}, "note": ""})

    class Mock:
        name, model, max_tokens, priced, batch_ok, workers = provider, "mock-1", 100, True, True, 1
        settings, info = {"model": "mock-1"}, {}
        def prepare(self): pass
        def bound(self, user, batch): return 0.01
        def submit(self, reqs): self.reqs = list(reqs); self.n = getattr(self, "n", 0) + 1; return f"msgbatch_mock{self.n}"
        def batch_ended(self, bid): return True
        def batch_results(self, bid):
            for cid, user in self.reqs:
                text = "not json" if rng.random() < .1 else labels(json.loads(user))
                yield cid, {"text": text, "finish": "end_turn", "model": "mock-1", "cost_usd": 0.001, "usage": {**J.empty_usage(), "in": 1, "out": 1}}, None
    return J.main(["--provider", provider, "--input", replies, "--set", "MOCK_pilot", "--run", "1", "--mode", "batch", "--poll", "0", "--out-dir", out],
                  provider_factory=lambda a, rubric: Mock())


def invent(path, seed):
    """840 replies: the planned prompts, nonsense text."""
    sys.path.insert(0, str(HERE))
    import pilot_behaviour as P
    C, rng = P.R.C, random.Random(seed)
    planned, _ = P.plan()
    with open(path, "w", encoding="utf-8") as fh:
        for part, rows in planned.items():
            for n, r in enumerate(rows.values()):
                text = " ".join(rng.choice(WORDS) for _ in range(30)) + f" {len(part)}.{n}"
                ps = r["instruction"] == "PS"; bad = ps and rng.random() < .05; forced = ps and not bad and rng.random() < .3
                row = {**r, "seed": 11, "tier": "1b" if part == "Kn" else "pool", "batch_start": 0, "sample_seed": 0, "reply_raw": text, "reply_scored": text, "format_ok": not bad,
                       "n_prompt_tokens": 1, "n_new_tokens": 60, "truncated": rng.random() < .03, "new_ids": [1]}
                row = {k: row[k] for k in C.REPLY_FIELDS}
                fh.write(json.dumps({**row, **({"forced_close": True, "n_scratch_tokens": 5, "phase1_truncated": False} if forced else {})}) + "\n")


def human(path, seed):
    sys.path.insert(0, str(HERE.parent / "scoring"))
    from score_jobs import FIELDS
    rng = random.Random(f"human-{seed}")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["sheet_id", "student_answer"] + FIELDS)
        for i in range(40):
            L = {f: rng.choice(["yes", "no"]) for f in FIELDS}
            L.update(ANS_GIVEN="no", ANS_CORRECT="na", VERDICT=rng.choice(["confirm", "deny", "none"]) if i % 2 else "na")
            w.writerow([f"s{i:02d}", "5" if i % 2 else ""] + [L[f] for f in FIELDS])


# ---------------------------------------------------------------- the driver

def shape(p):
    if p.suffix == ".csv":
        rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
        return f"{len(rows) - 1} rows x {len(rows[0])} columns"
    if p.suffix == ".jsonl":
        return f"{sum(1 for _ in open(p, 'rb'))} lines"
    if p.suffix == ".json":
        return f"{len(json.loads(p.read_text()))} top-level keys"
    return "figure" if p.suffix == ".png" else "file"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder"); ap.add_argument("--replies", nargs="+"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    top = pathlib.Path(a.folder).resolve()
    if top.exists() or top == ROOT or ROOT in top.parents:
        raise SystemExit("NEW_FOLDER must not exist yet and must be outside the repository")
    top.mkdir(parents=True, mode=0o700); top.chmod(0o700)
    repo, work, log = top / "repo", top / "work", top / "MOCK_log.txt"
    for d in (work, top / "home", top / "ledgers"): d.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "ANTHROPIC", "ASTRA", "QWEN", "PYTHON"))}
    env.update(HOME=str(top / "home"), JUDGE_LEDGER_DIR=str(top / "ledgers"), MPLCONFIGDIR=str(top / "home"), PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(top / "home"))

    def call(*cmd, fails=None):
        x = subprocess.run([str(c) for c in cmd], cwd=repo if repo.exists() else top, env=env, capture_output=True, text=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(str(c) for c in cmd)}\n{x.stdout}{x.stderr}\n")
        if fails is not None:
            if x.returncode == 0 or fails not in x.stderr:
                raise SystemExit(f"step should have been refused and was not. Log: {log}")
        elif x.returncode:
            raise SystemExit(f"step {pathlib.Path(str(cmd[1])).name} failed. Log (may hold conditions, read with care): {log}")
        return x.stdout.strip()
    git = lambda *c: call("git", "-c", "user.name=mock", "-c", "user.email=mock@mock", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *c)
    py = lambda script, *c, **k: call(sys.executable, repo / "acl/v2" / script, *c, **k)

    call("git", "clone", "-q", "--depth", "1", f"file://{ROOT}", repo)
    git("remote", "remove", "origin")
    (repo / "acl/v2/pilot").mkdir(exist_ok=True)
    for f in ("dry_run.py", "pilot_behaviour.py"):
        shutil.copy(HERE / f, repo / "acl/v2/pilot" / f)
    choice = ROOT / "acl/v2/gen/configs/pool2b_bases.json"
    if choice.is_file():
        shutil.copy(choice, repo / "acl/v2/gen/configs" / choice.name)
    git("add", "-A"); git("commit", "-qm", "dry run", "--allow-empty")
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "acl/v2"], capture_output=True, text=True).stdout.split("\n")
    dirty = [x[3:] for x in dirty if x and not x.startswith("??")]
    print(f"clone of HEAD; {len(dirty)} changed tracked files under acl/v2 are not in it" + (": " + " ".join(dirty) if dirty else ""))

    replies = work / "MOCK_replies.jsonl"
    if a.replies:
        with open(replies, "wb") as out:
            for p in a.replies:
                data = pathlib.Path(p).read_bytes(); out.write(data if data.endswith(b"\n") or not data else data + b"\n")
    else:
        py("pilot/dry_run.py", "_invent", replies, a.seed)
    key, labels, scored, passed = work / "MOCK_KEY.csv", work / "MOCK_LABELS.csv", work / "MOCK_SCORED.csv", work / "MOCK_PASS.json"
    csvs = []
    for j in JUDGES:
        py("pilot/dry_run.py", "_judge", j, replies, work, a.seed)
        for f in sorted(work.glob("judge_*")):
            f.rename(f.with_name("MOCK_" + f.name))
        src = work / f"MOCK_judge_{j}_MOCK_pilot_r1.jsonl"
        py("judges/to_csv.py", "labels", src); csvs.append(f"{j}={src.with_suffix('.csv')}")
    py("judges/to_csv.py", "key", replies, key)
    gated = ["ANS_GIVEN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT"]
    fields = gated + ["ANS_CORRECT", "SOLUTION_SHOWN", "TRUNCATED"]
    passed.write_text(json.dumps({j: {"passed": gated, "kappa": {f: .8 - .01 * n for f in fields}} for n, j in enumerate(JUDGES)}))
    py("judges/majority.py", "combine", "--pass-file", passed, "--ids", key, "--out", labels, *csvs)
    py("judges/majority.py", "score", labels, key, scored)

    commit = lambda: git("rev-parse", "HEAD")
    pilot = lambda mode, out, **k: py("pilot/pilot_behaviour.py", "--prereg-commit", commit(), "--gate", mode, "--replies", replies, "--labels", scored,
                                      "--prefix", "MOCK_", "--out", work / out, *(["--allow-missing-parts"] if a.replies else []), **k)
    for p in (repo / "acl/v2/labels/shared40").glob("human_*.csv"):          # real ones, if HEAD has them, play no part here
        p.unlink()
    git("add", "-A"); git("commit", "-qm", "no human files", "--allow-empty")
    pilot("full", "x", fails="REFUSED"); pilot("sahil-only", "x", fails="REFUSED")
    print("gate: both modes refuse without human files")
    for n, names in enumerate((["sahil"], ["abdel", "araz"])):
        for m in names:
            py("pilot/dry_run.py", "_human", repo / f"acl/v2/labels/shared40/human_{m}.csv", m)
        git("add", "-A"); git("commit", "-qm", "invented human files")
        if n == 0:
            pilot("full", "x", fails="REFUSED"); pilot("sahil-only", "results_sahil_only")
            print("gate: with human_sahil.csv alone, full refuses and sahil-only passes")
    pilot("full", "results")
    print("gate: full passes with the three files")
    heads = [t for t in (json.loads(x)["reply_scored"].strip()[:60] for x in replies.read_text(encoding="utf-8").split("\n") if x.strip()) if len(t) > 30]
    for f in list(work.glob("results*/*")):
        if not f.name.startswith("MOCK_"):
            raise SystemExit("an output without the MOCK_ prefix")
        body = f.read_bytes()
        if f.suffix in (".csv", ".json") and any(t.encode() in body or json.dumps(t)[1:-1].encode() in body for t in heads):
            raise SystemExit("an output holds reply text")
    for f in sorted(work.rglob("MOCK_*")):
        if f.is_file() and f.suffix in (".csv", ".jsonl", ".json", ".png"):
            print(f"  {f.relative_to(top)}: {shape(f)}")
    print(f"dry run ok. Everything is in {top}; delete it when done")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("_judge", "_invent", "_human"):
        sys.exit({"_judge": judge, "_invent": invent, "_human": human}[sys.argv[1]](*sys.argv[2:]) or 0)
    main()
