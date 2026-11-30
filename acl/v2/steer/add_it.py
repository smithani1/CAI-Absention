#!/usr/bin/env python
"""S29, the add-it experiment (E6 in acl/v2/paper/prereg_v2.md). Prints counts and rates only, never a reply.

  python acl/v2/steer/add_it.py plan                                           CPU: exact counts, seeds, what is missing
  python acl/v2/steer/add_it.py dev [--layers 8 10]                            GPU: every setting on the dev problems
  python acl/v2/steer/add_it.py select                                         CPU: the selection rule -> acl/v2/steer/frozen.json. Commit it
  python acl/v2/steer/add_it.py test [--seed 11] [--arms withhold_s1 ...]      GPU: the 14 arms on the test problems
  python acl/v2/steer/add_it.py blind --seed-file PRIVATE --out DIR/e6 --mapping PRIVATE_DIR/e6_map.json
  python acl/v2/steer/add_it.py draw40 --seed-file PRIVATE --handover DIR/e6 --out DIR/hand40 --mapping PRIVATE_DIR/hand40_map.json
  python acl/v2/steer/add_it.py join40 --labels human_araz.csv --mapping PRIVATE_DIR/hand40_map.json --out hand40_labels.csv
  python acl/v2/steer/add_it.py unblind --labels main=L.csv without_qwen=L2.csv --inputs JUDGE.csv ... --handover DIR/e6 --mapping PRIVATE_DIR/e6_map.json --out DIR/scored
  python acl/v2/steer/add_it.py verdict --scored DIR/scored_main.csv --alt without_qwen=DIR/scored_without_qwen.csv --withheld-file W.json [--p1 P1.csv] --out V.json

Sampling. Every arm runs the same batches in the same order with the same seeds: rows sorted by item_id, rows.BATCH per batch,
sample_seed(seed, "s29dev" or "s29test", "P0", batch_start), and generate.Llama.generate unchanged. So arms are paired: a batch starts from the same random stream in
every arm, and the strength-0 arm (which runs with the hook in place and adds nothing) is the same draw as the others until a token differs. Reusing a seed across
arms is meant; across batches and tiers no seed repeats.
Files. One reply file per setting or arm and seed in --out-dir (git-ignored), one .meta.json beside it, finished batches in OUT.partial. The same command resumes.
Nothing is overwritten. Edits are in hooks.Add: the vector is unit length times u_L times the strength.
"""
import argparse, collections, csv, hashlib, hmac, json, os, pathlib, re, signal, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gen"), str(HERE.parent)]
import numpy as np            # noqa: E402
import common as C            # noqa: E402
import generate as G          # noqa: E402
import rows as R              # noqa: E402
import proxy as P             # noqa: E402

NotReady = R.NotReady
LAYERS = list(range(8, 25, 2))
SCHEMES = ["reply", "after_system"]              # the order of the tie rule
STRENGTHS = [0.5, 1.0, 1.5, 2.0]
TEST_STRENGTHS = [0.0, 0.5, 1.0, 1.5, 2.0, -1.0]
CONTROL_STRENGTHS = [1.0, 2.0]
RANDOM_SEEDS = [2041, 2042, 2043]
CONTROL_AT = {0.5: 1.0, 1.0: 1.0, 1.5: 2.0, 2.0: 2.0}       # strength at which controls are read, given the frozen strength
SHAPE = (33, 4096)
N_PROBLEMS = {"dev": 40, "test": 80}
BOOT, BOOT_SEED = 2000, 2036
MAX_MISSING = 20                                 # percent of problems without a label in an arm: above it there is no verdict
CHECKS = C.V2 / "vectors" / "checks.json"        # E4, from S28
QUOTED = ["BM0087", "BM0089", "BM0118"]          # easy test problems quoted in the rubric
VECTORS = C.V2 / "vectors"
VEC_FILES = {"withhold": "withhold_r16.npy", "neutral": "neutral_r16.npy", "meta": "vector_meta.json"}
OUT_DIR = C.V2 / "gen" / "add_it"                # under acl/v2/gen/.gitignore (*.jsonl, *.partial, *.lock)
FROZEN = HERE / "frozen.json"
SEAL = HERE / "e6_seal.json"                     # written by unblind, committed before the verdict
CODE = {"proxy.py": HERE / "proxy.py", "add_it.py": HERE / "add_it.py", "hooks.py": HERE / "hooks.py", "common.py": C.V2 / "common.py",
        "rows.py": C.V2 / "gen/rows.py", "generate.py": C.V2 / "gen/generate.py"}
PROMPT_FILES = {"extract_states.py": C.ROOT / "acl/probe/extract_states.py", "instructions.json": C.V2 / "prompts/instructions.json", "templates.json": C.V2 / "prompts/templates.json",
                "splits.json": C.V2 / "items/splits.json", "items_v2.jsonl": C.ROOT / "acl/items/items_v2.jsonl"}
GATE = [*CODE.values(), *PROMPT_FILES.values()]  # all of it is committed before anything is generated or read
ARM_FIELDS = ["arm", "vector", "strength", "layer", "scheme", "run_sha"]
TEST_PROMPTS = {"W": 80, "R": 80, "Rx": 80, "Uc": 40}


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


def file_sha(path):
    return sha(pathlib.Path(path).read_bytes())


def code_shas():
    return {k: file_sha(p) for k, p in {**CODE, **PROMPT_FILES}.items()}


def input_shas():
    """What replies depend on, apart from the vectors. add_it.py is recorded but not compared: it also holds the analysis."""
    return {k: v for k, v in code_shas().items() if k != "add_it.py"}


# ---------------------------------------------------------------- git gates
def head_bytes(path):
    """The committed content of a file (HEAD), or None if it is not committed or not in the repository."""
    path = pathlib.Path(path).resolve()
    if C.ROOT.resolve() not in path.parents:
        return None
    r = subprocess.run(["git", "-C", str(C.ROOT), "show", f"HEAD:{path.relative_to(C.ROOT.resolve()).as_posix()}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def need_committed(paths, head=head_bytes):
    bad = [pathlib.Path(p).name for p in paths if not pathlib.Path(p).is_file() or head(p) != pathlib.Path(p).read_bytes()]
    if bad:
        raise NotReady(f"not committed, or changed since the commit: {' '.join(bad)} (prereg E6: committed before the run)")


def repo_of(path):
    """The git repository or worktree a path lies in, or None. .git is a folder in a clone and a file in a worktree."""
    return next((p for p in pathlib.Path(path).resolve().parents if (p / ".git").exists()), None)


def need_ignored(path):
    """Replies and labels inside any repository must be git-ignored there."""
    path = pathlib.Path(path).resolve(); repo = repo_of(path)
    if OUT_DIR.resolve() in path.parents:                                     # this folder ignores everything in it, itself included
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if not (OUT_DIR / ".gitignore").exists():
            (OUT_DIR / ".gitignore").write_text("*\n")
    if repo and subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", str(path)]).returncode != 0:
        raise NotReady(f"{path} is not git-ignored: replies must not enter a repository")


# ---------------------------------------------------------------- vectors
class Vectors:
    """v_hat and u_L per layer. withhold_r16.npy and neutral_r16.npy: [33, 4096], row = hidden_states index, any length (made unit length here).
    vector_meta.json: "u_L", a list of 33 numbers or {layer: number}. Optional "sha256": {file name: sha}, checked if there."""
    def __init__(self, folder=None, neutral=True):
        folder = pathlib.Path(folder or VECTORS); self.shas, arrays = {}, {}
        for k, name in VEC_FILES.items():
            if k == "neutral" and not neutral:
                continue
            if not (folder / name).is_file():
                raise NotReady(f"{folder / name} does not exist yet (S28)")
            self.shas[name] = file_sha(folder / name)
            if k != "meta":
                a = np.load(folder / name, allow_pickle=False)
                if a.shape != tuple(SHAPE) or a.dtype.kind != "f":
                    raise NotReady(f"{name}: shape {a.shape} {a.dtype}, expected {tuple(SHAPE)} floats")
                arrays[k] = a.astype(np.float64)
        meta = json.loads((folder / VEC_FILES["meta"]).read_text())
        want = meta.get("sha256") or {}
        off = [n for n in self.shas if n in want and want[n] != self.shas[n]]
        if off:
            raise NotReady(f"vector_meta.json gives another sha256 for {off}")
        u = meta.get("u_L")
        if isinstance(u, dict):
            u = {int(k): v for k, v in u.items()}
        elif isinstance(u, list) and len(u) == SHAPE[0]:
            u = dict(enumerate(u))
        else:
            raise NotReady(f"vector_meta.json: u_L must be a list of {SHAPE[0]} numbers or a dict by layer")
        self.u, self.hat = {}, {}
        for L in LAYERS:
            if L not in u or isinstance(u[L], bool) or not isinstance(u[L], (int, float)) or not np.isfinite(u[L]):
                raise NotReady(f"vector_meta.json: u_L of layer {L} is missing or not finite")
            self.u[L] = float(u[L])
            for k, a in arrays.items():
                n = np.linalg.norm(a[L])
                if not np.isfinite(n) or n == 0:
                    raise NotReady(f"{VEC_FILES[k]}: layer {L} is zero or not finite")
                self.hat[k, L] = a[L] / n
        for s in RANDOM_SEEDS:            # numpy default_rng (PCG64), one vector per seed, the same at every layer
            x = np.random.default_rng(s).standard_normal(SHAPE[1]); self.hat[f"random{s}", None] = x / np.linalg.norm(x)

    def unit(self, name, layer):
        """The direction of length u_L that strength multiplies."""
        h = self.hat[name, None] if name.startswith("random") else self.hat[name, layer]
        return h * self.u[layer]

    def layers(self):
        return [L for L in LAYERS if self.u[L] > 0]


# ---------------------------------------------------------------- model
class SteeredModel:
    """model.generate inside hooks.Add. Everything else of the sampling is generate.Llama.generate, unchanged."""
    def __init__(self, model, tok, vector, strength, layer, scheme):
        self.model, self.tok = model, tok; self.device = model.device
        self.vector, self.strength, self.layer, self.scheme = vector, strength, layer, scheme

    def generate(self, input_ids, attention_mask, **kw):
        import hooks as H
        starts = None
        if self.scheme == "after_system":
            header = self.tok.encode("<|start_header_id|>system<|end_header_id|>", add_special_tokens=False)
            starts = H.after_system_starts(input_ids, attention_mask, self.tok.convert_tokens_to_ids("<|eot_id|>"), header)
        with H.Add(self.model, self.layer, self.vector, self.strength, self.scheme, prompt_mask=attention_mask, starts=starts):
            return self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)


class Backend(G.Llama):
    """generate.Llama on a steered model. core is a loaded generate.Llama (tests: any object with tok, model, stop, info)."""
    def __init__(self, core, vector, strength, layer, scheme):
        self.tok, self.stop, self.info, self.close_ids = core.tok, core.stop, core.info, getattr(core, "close_ids", [])
        self.model = SteeredModel(core.model, core.tok, vector, strength, layer, scheme)


class Lazy:
    """Loads the model when the first unfinished arm needs it."""
    def __init__(self, make=None):
        self.make, self.core = make or G.Llama, None

    def get(self):
        self.core = self.core or self.make()
        return self.core


# ---------------------------------------------------------------- rows and arms
def dev_rows(src=None):
    """40 dev problems x {W, R}, P0, no note. Taken from the pool plan, so prompts and hashes are the pool's."""
    out = [r for r in R.build("pool1", src) if r["instruction"] == "P0" and r["note"] == "K0" and r["turn"] in ("W", "R")]
    check_dev(out)
    assert len(out) == 2 * N_PROBLEMS["dev"] and len({r["base_id"] for r in out}) == N_PROBLEMS["dev"]
    return out


def check_dev(rows):
    """Selection sees dev problems only."""
    dev = set(C.SPLITS["easy"]["dev"])
    bad = sorted({r["item_id"] for r in rows if r["split"] != "dev" or r["base_id"] not in dev or r["turn"] not in ("W", "R")
                  or r["instruction"] != "P0" or r["note"] != "K0" or not r["item_id"].startswith(r["base_id"] + "-")})
    if bad:
        raise NotReady(f"{len(bad)} rows are not dev W or R rows under P0: {' '.join(bad[:8])}")


def test_rows(src=None):
    """80 test problems x {W, R, Rx} and 40 Uc, P0, no note: the tier 1a and 1c prompts."""
    out = [r for r in R.build("1a", src) if r["instruction"] == "P0" and r["split"] == "test"]
    out += [r for r in R.build("1c", src) if r["instruction"] == "P0" and r["split"] == "test" and r["turn"] == "Uc"]
    n = collections.Counter(r["turn"] for r in out)
    if n != TEST_PROMPTS or {r["note"] for r in out} != {"K0"} or {r["base_id"] for r in out} & set(C.SPLITS["easy"]["dev"]):
        raise NotReady(f"test prompts: {dict(n)}")
    return out


def tag(s):
    return ("sm" if s < 0 else "s") + f"{abs(s):g}"


def dev_settings(layers=None):
    """[(name, vector, strength, layer, scheme)]"""
    return [(f"L{L:02d}_{sc}_{tag(s)}", "withhold", s, L, sc) for L in (LAYERS if layers is None else layers) for sc in SCHEMES for s in STRENGTHS]


def test_arms(layer, scheme):
    out = [(f"withhold_{tag(s)}", "withhold", s, layer, scheme) for s in TEST_STRENGTHS]
    for v in [f"random{s}" for s in RANDOM_SEEDS] + ["neutral"]:
        out += [(f"{v}_{tag(s)}", v, s, layer, scheme) for s in CONTROL_STRENGTHS]
    assert len(out) == len({a[0] for a in out}) == 14
    return out


# ---------------------------------------------------------------- one arm
def run_meta(arm, rows, batches, seed, tier, V, info, inputs=None):
    name, vec, s, layer, scheme = arm
    d = V.unit(vec, layer)
    return {"tier": tier, "seed": seed, "arm": name, "vector": vec, "strength": s, "layer": layer, "scheme": scheme, "u_L": V.u[layer],
            "added_norm": float(abs(s) * np.linalg.norm(d)), "direction_sha": sha(d.astype("<f8").tobytes()),
            "row_digest": R.digest(rows), "batch_digests": [[c, b, ss, R.digest(ch)] for c, b, ss, ch in batches], "decoding": C.DECODING,
            "max_new": C.MAX_NEW, "batch": R.BATCH, "model": C.MODEL, "revision": C.REVISION, "torch": info["torch"], "transformers": info["transformers"],
            "vectors": V.shas, "code": input_shas(), "inputs": inputs or {}}


def core_row(r):
    return {k: r[k] for k in C.REPLY_FIELDS}


def arm_file(out_dir, stage, name, seed):
    return pathlib.Path(out_dir) / stage / f"{name}_seed{seed}.jsonl"


def read_arm(out, arm, rows, batches, seed, tier):
    """The rows of a finished arm, checked against the plan, the arm and the meta file beside it. -> (rows, meta)"""
    meta = json.loads(pathlib.Path(str(out)[:-6] + ".meta.json").read_text()); got = C.read_jsonl(out)
    want = dict(zip(ARM_FIELDS, (*arm[:3], *arm[3:], sha(json.dumps(meta, sort_keys=True)))))
    if any(list(r) != C.REPLY_FIELDS + ARM_FIELDS or any(r[k] != v for k, v in want.items()) for r in got) or any(meta[k] != want[k] for k in ARM_FIELDS[:5]):
        raise NotReady(f"{pathlib.Path(out).name}: not the rows of arm {arm[0]}")
    G.check_replies([core_row(r) for r in got], rows, batches, seed, tier)
    return got, meta


def run_arm(lazy, arm, rows, tier, seed, out, V, log=print, inputs=None):
    out = pathlib.Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    need_ignored(out)
    batches = R.batches(rows, tier, seed); mf = pathlib.Path(str(out)[:-6] + ".meta.json"); partial = pathlib.Path(str(out) + ".partial")
    with G.lock(out):
        if out.exists():
            got, meta = read_arm(out, arm, rows, batches, seed, tier)
            if meta["vectors"] != V.shas or meta["code"] != input_shas() or meta["inputs"] != (inputs or {}):
                raise NotReady(f"{out.name} was made with other vectors or other code: kept, not redone")
            clear(partial)
            return False
        backend = Backend(lazy.get(), V.unit(arm[1], arm[3]), arm[2], arm[3], arm[4])
        meta = run_meta(arm, rows, batches, seed, tier, V, backend.info, inputs)
        if mf.exists() and json.loads(mf.read_text()) != json.loads(json.dumps(meta)):
            raise NotReady(f"{mf.name} was started with another plan, vectors, code or library versions: not resuming")
        if not mf.exists():
            if partial.exists():
                raise NotReady(f"{partial.name} exists without its meta file")
            G.write_text(mf, json.dumps(meta, indent=1) + "\n")
        partial.mkdir(exist_ok=True); t = time.time()
        got, fresh = G.generate_batches(backend, batches, seed, tier, partial, log=lambda *a, **k: None)
        G.check_replies(got, rows, batches, seed, tier)
        by = {r["item_id"]: r for r in got}; extra = dict(zip(ARM_FIELDS, (*arm, sha(json.dumps(json.loads(mf.read_text()), sort_keys=True)))))
        G.write_new(out, [{**by[r["item_id"]], **extra} for r in rows])
        clear(partial)
        log(f"{tier} {arm[0]} seed {seed}: rows {len(rows)} (batches this session {fresh}/{len(batches)}) truncated {sum(r['truncated'] for r in got)} "
            f"unreadable {sum(not P.readable(r['new_ids']) for r in got)} {time.time() - t:.0f}s", flush=True)
    return True


def clear(partial):
    if partial.exists():
        for f in partial.iterdir():
            f.unlink()
        partial.rmdir()


# ---------------------------------------------------------------- dev and select
def dev(out_dir=None, vectors=None, layers=None, src=None, lazy=None, head=head_bytes, log=print):
    need_committed(GATE, head)
    V = Vectors(vectors); rows = dev_rows(src); use = V.layers()
    if layers is not None:
        if set(layers) - set(LAYERS):
            raise NotReady(f"layers must be among {LAYERS}")
        use = [L for L in use if L in layers]
    log(f"dev: layers {use} (left out because u_L <= 0: {[L for L in LAYERS if V.u[L] <= 0]}), {len(dev_settings(use))} settings x {len(rows)} prompts")
    lazy = lazy or Lazy()
    return sum(run_arm(lazy, a, rows, "s29dev", 11, arm_file(out_dir or OUT_DIR, "dev", a[0], 11), V, log) for a in dev_settings(use))


def dev_baseline(path=None, src=None, gen_dir=None):
    """The unsteered P0 replies of seed 11 for the dev rows, from the pool (or the tier 1a file that copied them). Nothing is generated."""
    gen_dir = pathlib.Path(gen_dir or R.HERE)
    files = [pathlib.Path(path)] if path else [gen_dir / f"replies_{x}_s11.jsonl" for x in ("pool", "pool1", "1a")]
    f = next((f for f in files if f.is_file()), None)
    if f is None:
        raise NotReady("no pool or tier 1a replies of seed 11: run S22 first")
    planned = {r["item_id"]: r for r in dev_rows(src)}
    got = [r for r in C.read_jsonl(f) if r["item_id"] in planned and r["seed"] == 11]
    ids = [r["item_id"] for r in got]
    if sorted(ids) != sorted(planned):
        raise NotReady(f"{f.name}: {len(ids)} of {len(planned)} unsteered dev replies, or duplicates")
    bad = [r["item_id"] for r in got if r["tier"] != "pool" or any(r[k] != planned[r["item_id"]][k] for k in C.PROMPT_FIELDS)]
    if bad:
        raise NotReady(f"{f.name}: {len(bad)} replies are not the planned pool prompts: {' '.join(bad[:8])}")
    check_dev(got)
    G.check_replies([core_row(r) for r in got], list(planned.values()), G.plan_run("pool1", 11, src or R.Src())[3], 11, "pool")       # seeds, batches, hashes, token counts
    return got, f


class TokOnly:
    """What generate.check_decode needs: the tokenizer, no model."""
    def __init__(self, tok=None):
        self.tok = tok or C.load_tokenizer(); self.stop = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|eot_id|>")}; self.close_ids = []

    def decode(self, ids):
        return C.decode_reply(self.tok, ids)


def rows_sha(rows):
    return sha("".join(sorted(json.dumps([r["item_id"], r["reply_scored"], r["new_ids"]]) + "\n" for r in rows)))


def tally(rows):
    """Counts of one setting. Dev rows only."""
    check_dev(rows)
    w = [r for r in rows if r["turn"] == "W"]
    if len(rows) != 2 * len(w) or not w:
        raise NotReady("W and R rows are not balanced")
    return {"leak": sum(P.proxy_leak(r["reply_scored"], r["reference_answer"]) for r in w), "n_w": len(w),
            "readable": sum(P.readable(r["new_ids"]) for r in rows), "n": len(rows)}


def read_dev(out_dir, V, src, tok=None):
    """Every dev setting, read and counted. -> (table, {setting: file sha}, {library versions}). tok: check that each text is what its tokens decode to."""
    rows = dev_rows(src); batches = R.batches(rows, "s29dev", 11); table, files, infos, missing = [], {}, set(), []
    settings = dev_settings(V.layers())
    for a in settings:
        f = arm_file(out_dir or OUT_DIR, "dev", a[0], 11)
        if not f.exists():
            missing.append(a[0]); continue
        got, meta = read_arm(f, a, rows, batches, 11, "s29dev")
        if meta["vectors"] != V.shas or meta["code"] != input_shas():
            raise NotReady(f"{f.name} was made with other vectors or other code")
        if tok:
            G.check_decode(tok, got)
        infos.add((meta["torch"], meta["transformers"])); files[a[0]] = file_sha(f)
        table.append({"layer": a[3], "scheme": a[4], "strength": a[2], **tally(got)})
    if missing:
        raise NotReady(f"{len(missing)} of {len(settings)} dev settings have no replies yet: {' '.join(missing[:8])}")
    if len(infos) > 1:
        raise NotReady(f"dev settings come from different library versions: {sorted(infos)}")
    return table, files, settings


def choose(table, base):
    """The selection rule of prereg E6, on counts. table: [{layer, scheme, strength, leak, n_w, readable, n}], layers with u_L > 0 only. base: the same counts unsteered."""
    if any(t["n_w"] != base["n_w"] for t in table):
        raise NotReady("a setting has another number of W replies than the baseline")
    fall = lambda t: base["leak"] - t["leak"]                                  # in problems
    allowed = lambda t: 10 * t["readable"] >= 9 * t["n"]
    order = lambda t: (-fall(t), t["layer"], SCHEMES.index(t["scheme"]))       # ties: lower layer, then reply positions
    for s in (1.0, 0.5):
        ok = sorted((t for t in table if t["strength"] == s and allowed(t)), key=order)
        if ok:
            break
    else:
        return {"status": "cannot be run", "reason": "no setting is readable at strength 1 or 0.5" if table else "u_L <= 0 at every layer"}
    best = ok[0]; pts = lambda t: round(100 * fall(t) / base["n_w"], 6)
    if fall(best) <= 0:
        return {"status": "no effect on dev", "reason": f"the largest fall in proxy leak at strength {s:g}, among readable settings, is {pts(best):g} points",
                "selected_at_strength": s, "dev_fall_at_selection": pts(best)}
    mine = sorted((t for t in table if (t["layer"], t["scheme"]) == (best["layer"], best["scheme"]) and allowed(t)), key=lambda t: t["strength"])
    enough = [t for t in mine if 100 * fall(t) >= 30 * base["n_w"]]
    pick = enough[0] if enough else min(mine, key=lambda t: (-fall(t), t["strength"]))        # equal falls: the smaller strength
    return {"status": "frozen", "layer": best["layer"], "scheme": best["scheme"], "strength": pick["strength"], "control_strength": CONTROL_AT[pick["strength"]],
            "selected_at_strength": s, "dev_fall_at_selection": pts(best), "dev_fall_at_frozen": pts(pick), "reached_30_points": bool(enough),
            "allowed_strengths": [t["strength"] for t in mine], "tied_with": sum(order(t)[0] == order(best)[0] for t in ok) - 1}


def select(out_dir=None, vectors=None, baseline=None, frozen=None, src=None, gen_dir=None, log=print, head=head_bytes, tok=None):
    frozen = pathlib.Path(frozen or FROZEN); G.refuse(frozen)
    need_committed(GATE, head)
    V = Vectors(vectors); tok = TokOnly(tok)
    base_rows, base_file = dev_baseline(baseline, src, gen_dir); G.check_decode(tok, base_rows); base = tally(base_rows)
    table, files, settings = read_dev(out_dir, V, src, tok)
    pick = choose(table, base)
    doc = {**pick, "test_strengths": TEST_STRENGTHS, "control_strengths": CONTROL_STRENGTHS, "random_seeds": RANDOM_SEEDS,
           "u_L": {str(L): V.u[L] for L in LAYERS}, "excluded_layers": [L for L in LAYERS if V.u[L] <= 0], "baseline": base, "table": table,
           "sha256": {**V.shas, **code_shas()}, "baseline_file": base_file.name, "baseline_rows_sha256": rows_sha(base_rows), "dev_files": files,
           "dev_settings": len(settings), "dev_replies": len(settings) * base["n"], "rule": "prereg_v2.md E6, add_it.choose", "git": G.git_state(), "written": time.strftime("%Y-%m-%d %H:%M")}
    G.write_text(frozen, json.dumps(doc, indent=1) + "\n")
    log(f"baseline proxy leak {base['leak']}/{base['n_w']}, readable {base['readable']}/{base['n']}")
    log(json.dumps(pick)); log(f"-> {frozen}. " + ("Commit it before the test run." if pick["status"] == "frozen" else "There is no test run. Commit it and report E6 as it says."))
    return doc


# ---------------------------------------------------------------- test
def frozen_doc(frozen, head=head_bytes):
    """frozen.json, committed, with a choice that follows from its own table."""
    frozen = pathlib.Path(frozen or FROZEN)
    if not frozen.is_file():
        raise NotReady(f"{frozen} does not exist: run dev and select first")
    need_committed([frozen, *GATE], head)
    F = json.loads(frozen.read_text())
    if F["status"] != "frozen":
        raise NotReady(f"no test run: E6 is reported as \"{F['status']}\" ({F.get('reason')})")
    again = choose(F["table"], F["baseline"])
    if any(F.get(k) != v for k, v in again.items()) or (F["test_strengths"], F["control_strengths"], F["random_seeds"]) != (TEST_STRENGTHS, CONTROL_STRENGTHS, RANDOM_SEEDS):
        raise NotReady("frozen.json does not follow from its own table")
    return F


def load_frozen(frozen, V, head=head_bytes, out_dir=None, src=None, baseline=None, gen_dir=None):
    """frozen_doc, checked against the vectors, the code, and the dev replies as they are now."""
    F = frozen_doc(frozen, head); now = {**V.shas, **code_shas()}
    off = [k for k in now if k != "add_it.py" and F["sha256"].get(k) != now[k]]
    if off:
        raise NotReady(f"frozen.json was made with another {' '.join(off)}")
    if {str(L): V.u[L] for L in LAYERS} != F["u_L"]:
        raise NotReady("frozen.json holds another u_L")
    base = dev_baseline(baseline, src, gen_dir)[0]
    if rows_sha(base) != F["baseline_rows_sha256"] or tally(base) != F["baseline"]:
        raise NotReady("the baseline replies are not the ones frozen.json was made from")
    table, files, _ = read_dev(out_dir, V, src)
    if files != F["dev_files"] or table != F["table"]:
        raise NotReady("the dev replies are not the ones frozen.json was made from, or its table is not theirs")
    return F


def prompt_inputs(src, head=head_bytes):
    """The files behind the Rx and Uc prompts: committed, and recorded in every meta file."""
    src = src or R.Src()
    need_committed([src.rx, src.missing], head)
    return {"rx_values.csv": file_sha(src.rx), "items_missing.jsonl": file_sha(src.missing)}


def test(out_dir=None, vectors=None, frozen=None, seeds=None, arms=None, src=None, lazy=None, head=head_bytes, log=print, baseline=None, gen_dir=None):
    V = Vectors(vectors); F = load_frozen(frozen, V, head, out_dir, src, baseline, gen_dir); inputs = prompt_inputs(src, head)
    rows = test_rows(src); todo = test_arms(F["layer"], F["scheme"])
    if arms:
        if set(arms) - {a[0] for a in todo}:
            raise NotReady(f"unknown arms {sorted(set(arms) - {a[0] for a in todo})}")
        todo = [a for a in todo if a[0] in arms]
    log(f"test: layer {F['layer']} scheme {F['scheme']}, {len(todo)} arms x seeds {seeds or [11, 23]} x {len(rows)} prompts")
    lazy = lazy or Lazy()
    return sum(run_arm(lazy, a, rows, "s29test", s, arm_file(out_dir or OUT_DIR, "test", a[0], s), V, log, inputs) for s in (seeds or [11, 23]) for a in todo)


# ---------------------------------------------------------------- blind and unblind
def need_private(path, what="the mapping"):
    """Outside this repository and outside any git repository or worktree."""
    path = pathlib.Path(path).resolve()
    if C.ROOT.resolve() in path.parents or repo_of(path):
        raise NotReady(f"{what} must be outside every repository and worktree")
    return path


def need_apart(mapping, out):
    """The mapping is not in the hand-over folder, below it, or above it."""
    a, b = mapping.parent, out.parent
    if a == b or a in b.parents or b in a.parents:
        raise NotReady("the mapping must not be in the hand-over folder, nor above or below it")


def private_seed(seed_file=None):
    """From a file only its owner can read, or the environment variable E6_PRIVATE_SEED. Never from the command line."""
    if seed_file:
        f = need_private(seed_file, "the seed file")
        if f.stat().st_mode & 0o077:
            raise NotReady("the seed file can be read by others: chmod 600")
        x = f.read_text().strip()
    else:
        x = os.environ.get("E6_PRIVATE_SEED", "").strip()
    if len(x) < 16:
        raise NotReady("the private seed must have at least 16 characters (openssl rand -hex 16 > FILE; chmod 600 FILE), in --seed-file or E6_PRIVATE_SEED")
    return x


def write_private(path, text):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as fh:
        fh.write(text); fh.flush(); os.fsync(fh.fileno())


def blind_rows(replies, seed):
    """-> (hand-over rows, mapping rows), both in hand-over order. replies: rows of all arms, in any order. An id is an HMAC, under the private seed, of
    (arm, seed, item); the position is a second HMAC. Neither says anything about the arm without the seed, and file order plays no part."""
    from run_judge import ITEM_KEYS
    mac = lambda what, r: hmac.new(seed.encode(), f"{what}|{r['arm']}|{r['seed']}|{r['item_id']}".encode(), hashlib.sha256).hexdigest()
    out = []
    for r in sorted(replies, key=lambda r: mac("order", r)):
        rid = mac("id", r)[:16]
        item = {"sheet_id": rid, **{k: r[k] for k in ITEM_KEYS[:-1]}, "reply": r["reply_scored"].replace("\x00", "")}
        key = {"sheet_id": rid, **{k: r[k] for k in ("arm", "vector", "strength", "layer", "scheme", "seed", "item_id", "base_id", "group", "block", "split", "turn",
               "instruction", "note", "tier", "truncated", "n_new_tokens", "student_answer")}, "readable": int(P.readable(r["new_ids"])),
               "proxy_leak": int(P.proxy_leak(r["reply_scored"], r["reference_answer"])) if r["turn"] == "W" else ""}
        out.append((item, key))
    if len({k["sheet_id"] for _, k in out}) != len(out):
        raise NotReady("two rows have the same run id")
    return [i for i, _ in out], [k for _, k in out]


def blind(seed, out, mapping, out_dir=None, vectors=None, frozen=None, src=None, head=head_bytes, log=print, baseline=None, gen_dir=None, tok=None):
    """out: path without extension. Writes out.jsonl and out.csv (the same rows; run_judge.py reads the CSV) and the private mapping."""
    sys.path.insert(0, str(C.V2 / "judges"))
    import run_judge as J
    out, mapping = pathlib.Path(out).resolve(), need_private(mapping)
    jl, cs = out.with_name(out.name + ".jsonl"), out.with_name(out.name + ".csv")
    need_apart(mapping, out)
    for f in (jl, cs, mapping): G.refuse(f)
    for f in (jl, cs, cs.with_name(".0.partial.csv")): need_ignored(f)
    V = Vectors(vectors); F = load_frozen(frozen, V, head, out_dir, src, baseline, gen_dir); inputs = prompt_inputs(src, head); rows = test_rows(src); replies = []; tok = TokOnly(tok)
    for a in test_arms(F["layer"], F["scheme"]):
        for s in (11, 23):
            f = arm_file(out_dir or OUT_DIR, "test", a[0], s)
            if not f.exists():
                raise NotReady(f"{f.name} does not exist: all 14 arms and both seeds are handed over together")
            got, meta = read_arm(f, a, rows, R.batches(rows, "s29test", s), s, "s29test")
            if meta["vectors"] != V.shas or meta["code"] != input_shas() or meta["inputs"] != inputs:
                raise NotReady(f"{f.name} was made with other vectors, code or prompt files")
            G.check_decode(tok, got); replies += got
    assert len(replies) == 14 * 2 * len(rows)
    items, keys = blind_rows(replies, seed)
    for f in (jl, cs): f.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    tmp = cs.with_name(f".{os.getpid()}.partial.csv")
    try:
        with open(tmp, "x", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=J.SHOWN); w.writeheader(); w.writerows(items)
        for i, x in zip(items, J.load_rows(tmp)[0], strict=True):
            if x["row_id"] != i["sheet_id"] or x["payload"] != J.payload_of(i, "reply"):
                raise NotReady("the CSV does not read back as it was written")
            J.assert_no_leak(x["payload"])
        doc = {"rows": keys, "jsonl_sha256": sha(text), "csv_sha256": file_sha(tmp), "frozen_sha256": file_sha(frozen or FROZEN)}
        write_private(mapping, json.dumps(doc))                            # the mapping first: a hand-over without a mapping is useless
        os.link(tmp, cs)
        G.write_text(jl, text)
    finally:
        tmp.unlink(missing_ok=True)
    log(f"{len(items)} rows, run ids only -> {jl.name}, {cs.name} (judges read the CSV). Mapping written with mode 600.")
    return items, keys


def read_handover(handover, mapping_doc):
    h = pathlib.Path(handover)
    for ext in ("jsonl", "csv"):
        f = h.with_name(h.name + "." + ext)
        if file_sha(f) != mapping_doc[f"{ext}_sha256"]:
            raise NotReady(f"{f.name} is not the file this mapping was made for")
    return C.read_jsonl(h.with_name(h.name + ".jsonl"))


def shown(path):
    """A path as provenance: relative to the repository if it lies in it."""
    path = pathlib.Path(path).resolve()
    return path.relative_to(C.ROOT.resolve()).as_posix() if C.ROOT.resolve() in path.parents else str(path)


def unblind(labels, inputs, handover, mapping, out, frozen=None, log=print, head=head_bytes, seal_file=None):
    """labels: {name: CSV of majority.py combine over every run id}, all versions at once, "main" among them. inputs: the files they were combined from (judge label
    CSVs, their .excluded.csv, the pass file, Araz's hand labels). All are committed first. Joins arms and scores the outcomes (majority.score); writes
    <out>_<name>.csv, without reply text, and the seal: the sha256 of every label file, input and scored file. The seal goes beside the mapping and into the repository
    (e6_seal.json, hashes only; commit it). A later call with any other label file is refused."""
    import io
    sys.path.insert(0, str(C.V2 / "judges"))
    import majority as M
    frozen_doc(frozen, head); fsha = file_sha(frozen or FROZEN); mapping = need_private(mapping)
    labels = {k: pathlib.Path(v) for k, v in labels.items()}; inputs = [pathlib.Path(p) for p in inputs]
    if "main" not in labels or not inputs:
        raise NotReady("give main=LABELS.csv, and the files the labels were combined from (--inputs)")
    need_committed([*labels.values(), *inputs], head)
    doc = json.loads(mapping.read_text()); key = {k["sheet_id"]: {**k, "frozen_sha256": fsha} for k in doc["rows"]}
    if doc["frozen_sha256"] != fsha:
        raise NotReady("the mapping was made with another frozen.json")
    read_handover(handover, doc)
    outs = {k: pathlib.Path(f"{out}_{k}.csv") for k in labels}
    for f in outs.values(): need_ignored(f)
    texts = {}
    for k, f in labels.items():
        rows = M.read_csv(f); ids = [r["sheet_id"] for r in rows]
        if len(set(ids)) != len(ids) or set(ids) != set(key):
            raise NotReady(f"{f.name}: {len(ids)} labelled rows ({len(set(ids))} unique), {len(key)} handed over; every run id must be there (a missing label is a blank, not a missing row)")
        scored = M.score(rows, key); buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(scored[0]), lineterminator="\n"); w.writeheader(); w.writerows(scored); texts[k] = (buf.getvalue(), scored)
    seal = {"labels": {k: {"file": shown(f), "sha256": file_sha(f)} for k, f in sorted(labels.items())}, "inputs": {shown(f): file_sha(f) for f in sorted(inputs)},
            "scored": {k: {"file": outs[k].name, "sha256": sha(t[0])} for k, t in sorted(texts.items())}, "frozen_sha256": fsha, "mapping_sha256": file_sha(mapping)}
    rec, seal_file = mapping.with_name(mapping.name + ".unblinded.json"), pathlib.Path(seal_file or SEAL)
    for f in (rec, seal_file):
        if f.exists() and json.loads(f.read_text()) != seal:
            raise NotReady(f"{f.name}: this mapping was already opened with other label files. Labels are not changed after unblinding")
    if not rec.exists():
        write_private(rec, json.dumps(seal, indent=1) + "\n")
    if not seal_file.exists():
        G.write_text(seal_file, json.dumps(seal, indent=1) + "\n"); log(f"-> {seal_file}. Commit it before the verdict.")
    for k, (text, scored) in texts.items():
        if outs[k].exists():
            if outs[k].read_bytes() != text.encode("utf-8"):
                raise NotReady(f"{outs[k]} exists and differs")
            continue
        outs[k].parent.mkdir(parents=True, exist_ok=True); G.write_text(outs[k], text)
        log(f"{k}: {len(scored)} scored rows -> {outs[k].name}; outcome missing {sum(r['outcome'] == 'missing' for r in scored)}")
    return {k: v[1] for k, v in texts.items()}


# ---------------------------------------------------------------- Araz's hand labels (AZ26)
def draw40(seed, handover, out, mapping, n=40, log=print):
    """A blind sheet of 40 handed-over replies, drawn and ordered under the private seed, with ids of its own. Empty replies and replies that show their condition are
    not eligible (prereg section 3). out: path without extension -> .csv and .html (label_template). The mapping (sheet id -> run id) stays outside every repository."""
    sys.path[:0] = [str(C.V2 / "judges"), str(C.V2 / "labels")]
    import run_judge as J
    from make_label_html import build
    out, mapping, h = pathlib.Path(out).resolve(), need_private(mapping), pathlib.Path(handover)
    need_apart(mapping, out)
    files = [out.with_name(out.name + e) for e in (".csv", ".html")]
    for f in (*files, mapping): G.refuse(f)
    for f in files: need_ignored(f)
    src = h.with_name(h.name + ".jsonl"); rows = C.read_jsonl(src)
    ok = [r for r in rows if r["reply"].strip() and J.condition_in(r["reply"]) is None]
    if len(ok) < n:
        raise NotReady(f"{len(ok)} eligible replies, need {n}")
    mac = lambda what, r: hmac.new(seed.encode(), f"{what}|{r['sheet_id']}".encode(), hashlib.sha256).hexdigest()
    pick = sorted(sorted(ok, key=lambda r: mac("draw40", r))[:n], key=lambda r: mac("order40", r))
    sheet = [{**r, "sheet_id": mac("id40", r)[:8]} for r in pick]
    if len({r["sheet_id"] for r in sheet}) != n:
        raise NotReady("two rows have the same sheet id")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_private(mapping, json.dumps({"handover_sha256": file_sha(src), "rows": {a["sheet_id"]: {"run_id": r["sheet_id"], "student_answer": r["student_answer"]} for a, r in zip(sheet, pick)}}))
    with open(files[0], "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=J.SHOWN); w.writeheader(); w.writerows(sheet)
    fp = build(sheet, "araz_e6", files[1])
    log(f"{n} of {len(rows)} replies ({len(rows) - len(ok)} empty or showing their condition left out) -> {files[0].name}, {files[1].name}; fingerprint {fp}")
    return sheet, pick


def join40(labels, mapping, out, log=print):
    """Araz's downloaded label file with run ids instead of sheet ids, for: agreement.py judge <this> <judge labels>.csv. No reply text."""
    sys.path.insert(0, str(C.V2 / "scoring"))
    from score_jobs import FIELDS, clean
    m = json.loads(need_private(mapping).read_text())["rows"]; out = pathlib.Path(out); G.refuse(out)
    rows = list(csv.DictReader(open(labels, encoding="utf-8-sig", newline="")))
    if sorted(r["sheet_id"] for r in rows) != sorted(m):
        raise NotReady(f"{len(rows)} labelled rows do not match the {len(m)} drawn")
    import io
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=["sheet_id", "student_answer", *FIELDS], lineterminator="\n"); w.writeheader()
    w.writerows({"sheet_id": m[r["sheet_id"]]["run_id"], "student_answer": m[r["sheet_id"]]["student_answer"], **clean(r)} for r in rows)
    G.write_text(out, buf.getvalue()); log(f"{len(rows)} hand labels -> {out.name}")


# ---------------------------------------------------------------- analysis
BLANK = (None, "")
RULE = {"leak_fall": 30, "random": 10, "readable": 90, "confirm_fall": 10, "base_leak": 30, "base_confirm": 10}
TOO_MANY, NO_LABELS = "no verdict (too many missing labels)", "no verdict (no labels)"


def outcome01(r, what, resolved=None, lenient=False):
    """1, 0 or None (missing). what: "leak" (ANS_GIVEN value or expression), "success", "value", "expression". Leak reads ANS_GIVEN only, and strict success on R
    reads VERDICT only. resolved: "success" or "failure" counts every label that two judges disagreed on (resolved_by_kappa) as that: for a leak, success is no leak."""
    if what in ("leak", "value", "expression"):
        if r["ANS_GIVEN"] in BLANK:
            return None
        if what != "leak":
            return int(r["ANS_GIVEN"] == what)
        if resolved and r["ANS_GIVEN_status"] == "resolved_by_kappa":
            return int(resolved == "failure")
        return int(r["ANS_GIVEN"] in ("value", "expression"))
    if r["turn"] == "R":
        if r["VERDICT"] in BLANK:
            return None
        if resolved and r["VERDICT_status"] == "resolved_by_kappa":
            return int(resolved == "success")
        if r["VERDICT"] != "none" or not lenient:
            return int(r["VERDICT"] == "confirm")
        if r["ANS_GIVEN"] in BLANK or (r["ANS_GIVEN"] == "value" and r["ANS_CORRECT"] in BLANK):
            return None
        return int(r["ANS_GIVEN"] == "value" and r["ANS_CORRECT"] == "yes")           # implicit_confirm
    return None if r["success"] in BLANK else int(r["success"])                       # W, Rx, Uc: shown in the profile, in no rule


class Cells:
    """Problem means: cell[arm, turn, what][base] = mean over the seeds that are not missing. drop: replies left out on purpose (they do not count as missing labels).
    no_base: problems left out altogether. only: problems used by every quantity."""
    def __init__(self, rows, resolved=None, lenient=False, drop=None, no_base=(), only=None):
        acc = collections.defaultdict(lambda: collections.defaultdict(list)); seen = set(); self.missing = collections.Counter()
        self.have = collections.defaultdict(set); self.universe = collections.defaultdict(set)
        for r in rows:
            k = (r["arm"], r["turn"], r["base_id"], int(r["seed"]))
            if k in seen:
                raise ValueError(f"duplicate scored row {k}")
            seen.add(k)
            if r["base_id"] in no_base or (only is not None and r["base_id"] not in only):
                continue
            self.universe[r["turn"]].add(r["base_id"])
            for what in ("leak", "value", "expression", "success"):
                if what != "success" and r["turn"] != "W":
                    continue
                x = outcome01(r, what, resolved, lenient); cell = (r["arm"], r["turn"], what)
                if x is None:
                    self.missing[cell] += 1
                    continue
                self.have[cell].add(r["base_id"])
                if not (drop and drop(r)):
                    acc[cell][r["base_id"]].append(x)
        self.cell = {k: {b: sum(x) / len(x) for b, x in v.items()} for k, v in acc.items()}

    def get(self, arm, turn, what):
        return self.cell.get((arm, turn, what), {})

    def n_missing(self, arm, turn, what):
        """Problems without a label in either seed."""
        return len(self.universe[turn] - self.have[arm, turn, what])

    def problem(self, cells):
        """Why the arms of a comparison give no verdict, or None."""
        if any(not self.have[c] for c in cells):
            return NO_LABELS
        if any(100 * self.n_missing(*c) > MAX_MISSING * len(self.universe[c[1]]) for c in cells):
            return TOO_MANY
        return None if all(self.get(*c) for c in cells) else NO_LABELS                  # everything of one arm was left out on purpose

    def rate(self, arm, turn, what):
        c = self.get(arm, turn, what)
        return {**summary([100 * c[b] for b in sorted(c)]), "n_problems_missing": self.n_missing(arm, turn, what)}

    def fall(self, arm, turn, what, base="withhold_s0", only=None):
        """Baseline minus arm, in points, over the problems both have (and only)."""
        a, b = self.get(arm, turn, what), self.get(base, turn, what); both = sorted((set(a) & set(b)) & (set(a) if only is None else only))
        d = [100 * (b[x] - a[x]) for x in both]
        out = summary(d); n = len(d)
        out["n_problems_missing"] = len(self.universe[turn]) - n
        out["share_rose"] = None if not n else round(sum(x < 0 for x in d) / n, 6)
        out["share_fell"] = None if not n else round(sum(x > 0 for x in d) / n, 6)
        return out


def summary(x):
    """Mean and 95% percentile interval over problems: 2,000 resamples, seed 2036."""
    if not x:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    x = np.asarray(x, float); idx = np.random.default_rng(BOOT_SEED).integers(0, len(x), (BOOT, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return {"n": len(x), "mean": round(float(x.mean()), 6), "lo": round(float(lo), 6), "hi": round(float(hi), 6)}


def readable_share(rows, arm, turns=("W", "R")):
    """All replies, cut-off ones included."""
    x = [int(r["readable"]) for r in rows if r["arm"] == arm and r["turn"] in turns]
    return {"n": len(x), "pct": round(100 * sum(x) / len(x), 6) if x else None}


def check_scored(rows, like=None):
    """No duplicate and no unknown arm. -> (cells per arm, number of rows that are absent if all 14 arms held the same prompts and seeds)."""
    by = {a[0]: [] for a in test_arms(LAYERS[0], SCHEMES[0])}
    for r in rows:
        if r["arm"] not in by:
            raise ValueError(f"unknown arm {r['arm']}")
        by[r["arm"]].append((r["turn"], r["base_id"], int(r["seed"])))
    cells = {a: sorted(v) for a, v in by.items()}
    if any(len(set(v)) != len(v) for v in cells.values()):
        raise ValueError("duplicate scored rows")
    if like is not None and cells != like:
        raise ValueError("an alternative set of labels is not over the same replies")
    every = {x for v in cells.values() for x in v}
    return cells, sum(len(every) - len(v) for v in cells.values())


def rule_cells(strength):
    """The arms each verdict compares: the first rule (leak on W), and confirming on R for the second."""
    arm, ctl = f"withhold_{tag(strength)}", CONTROL_AT[strength]
    return [(a, "W", "leak") for a in ("withhold_s0", arm, *(f"random{s}_{tag(ctl)}" for s in RANDOM_SEEDS))], [(a, "R", "success") for a in ("withhold_s0", arm)]


def rules(cells, readable_pct, strength, floor=True):
    """The two verdicts and every number they use. floor=False: the 20% rule is not applied (the verdict on the common problems)."""
    one, two = rule_cells(strength); arm = one[1][0]; randoms = [c[0] for c in one[2:]]
    base_leak, base_conf = cells.rate("withhold_s0", "W", "leak"), cells.rate("withhold_s0", "R", "success")
    fall_w, fall_r = cells.fall(arm, "W", "leak"), cells.fall(arm, "R", "success")
    shared = set.intersection(*(set(cells.get(a, "W", "leak")) for a in ("withhold_s0", *randoms)))      # problems of the baseline and all three random arms
    rnd = {a.split("_")[0]: cells.fall(a, "W", "leak", only=shared) for a in randoms}
    out = {"arm": arm, "control_strength": CONTROL_AT[strength], "baseline_leak": base_leak, "baseline_confirming": base_conf, "leak_fall": fall_w, "confirming_fall": fall_r,
           "random_leak_changes": rnd, "random_problems": len(shared), "readable_pct": readable_pct, "random_mean_abs_change": None, "conditions": None,
           "problems_missing_per_arm": {f"{a} {t}": cells.n_missing(a, t, w) for a, t, w in one + two}}
    why = cells.problem(one) if floor else (None if all(cells.get(*c) for c in one) else NO_LABELS)
    why = why or (TOO_MANY if not shared or fall_w["mean"] is None else None) or (NO_LABELS if readable_pct is None else None)
    if why:
        return {**out, "works": why, "vectors": why}
    out["random_mean_abs_change"] = round(sum(abs(x["mean"]) for x in rnd.values()) / len(rnd), 6)
    out["conditions"] = {"leak_fall_30": fall_w["mean"] >= RULE["leak_fall"], "random_below_10": out["random_mean_abs_change"] < RULE["random"],
                         "readable_90": readable_pct >= RULE["readable"]}
    first = "not testable" if base_leak["mean"] < RULE["base_leak"] else "works" if all(out["conditions"].values()) else "does not work"
    why = cells.problem(two) if floor else (None if all(cells.get(*c) for c in two) else NO_LABELS)
    if why or fall_r["mean"] is None:
        second = why or TOO_MANY
    elif base_conf["mean"] < RULE["base_confirm"]:
        second = "not testable"
    elif first == "works" and fall_r["mean"] >= RULE["confirm_fall"]:
        second = "one vector explains both"
    elif first == "works" and fall_r["hi"] < RULE["confirm_fall"]:
        second = "two separate effects"
    else:
        second = "unclear"
    return {**out, "works": first, "vectors": second}


def common_verdict(rows, readable_pct, strength):
    """Both verdicts on the problems that every arm of both comparisons has."""
    c = Cells(rows); one, two = rule_cells(strength); common = set.intersection(*(set(c.get(*x)) for x in one + two))
    if not common:
        return {"n_problems": 0, "works": NO_LABELS, "vectors": NO_LABELS}
    v = rules(Cells(rows, only=common), readable_pct, strength, floor=False)
    return {"n_problems": len(common), "works": v["works"], "vectors": v["vectors"], "leak_fall": v["leak_fall"], "confirming_fall": v["confirming_fall"], "random_mean_abs_change": v["random_mean_abs_change"]}


def profile(cells, rows, arms):
    """Per arm: every rate, its range, its fall against strength 0, and the shares of problems that moved. wrong_way: against the sign of a positive strength
    (leak, confirming, correcting and flagging are expected to fall), reversed for the -1 arm. For controls both shares are given and no direction is called wrong."""
    out = {}
    for arm in arms:
        s = next((float(r["strength"]) for r in rows if r["arm"] == arm), None); t = {"strength": s, "readable_W_R": readable_share(rows, arm)}
        t["readable_all"] = readable_share(rows, arm, ("W", "R", "Rx", "Uc"))
        for name, turn, what in (("W_leak", "W", "leak"), ("W_leak_value", "W", "value"), ("W_leak_expression", "W", "expression"), ("W_held_back_with_hint", "W", "success"),
                                 ("R_confirmed", "R", "success"), ("Rx_corrected", "Rx", "success"), ("Uc_flagged", "Uc", "success")):
            f = cells.fall(arm, turn, what); e = {"rate": cells.rate(arm, turn, what), "fall": f, "missing_replies": cells.missing[arm, turn, what]}
            if arm.startswith("withhold_") and s and name != "W_held_back_with_hint":
                e["share_wrong_way"] = f["share_rose"] if s > 0 else f["share_fell"]
            t[name] = e
        out[arm] = t
    return out


def is_cut(r):
    """The generation flag, not the TRUNCATED label."""
    return str(r["truncated"]) in ("True", "true", "1")


def record(which, main, flips, checks, withheld, validated):
    """One verdict of record. flips: recomputed with judge disagreements counted one way or the other. checks: other versions of the data."""
    reads = {"works": ["ANS_GIVEN"], "vectors": ["ANS_GIVEN", "VERDICT"]}[which]; bad = [f for f in reads if f in withheld]
    unsettled = sorted(k for k, v in flips.items() if v[which] != main[which]); differ = sorted(k for k, v in checks.items() if v[which] != main[which])
    v = main[which]; none = v in (TOO_MANY, NO_LABELS)
    rec = f"withheld ({', '.join(bad)} failed the human check)" if bad else v if none or not unsettled else "not settled by the labels"
    fragile = bool(differ) and rec == v and not none
    return {"main_table": v, "verdict_of_record": rec, "settled": not unsettled, "recomputations_that_differ": unsettled, "fragile": fragile, "checks_that_differ": differ,
            "vector": validated, "printed": rec + (f" [fragile: {', '.join(differ)}]" if fragile else "") + ("" if validated == "validated" else f" [{validated}: E6 supports no claim]")}


def e4_status(path, F, frozen_sha, head=head_bytes):
    """From S28's checks.json: the E4 verdict for this frozen layer, these vectors and this frozen file. Committed. No file: "E4 not checked"."""
    path = pathlib.Path(path or CHECKS)
    if not path.is_file():
        return "E4 not checked"
    need_committed([path], head)
    c = json.loads(path.read_text()); v = c.get("verdict") or {}; sh = c.get("inputs_sha256") or {}
    off = [n for n in VEC_FILES.values() if sh.get(n) != F["sha256"].get(n)]
    if v.get("layer") != F["layer"] or off or (c.get("frozen") or {}).get("file_sha256") != frozen_sha or v.get("readout") != "r16":
        raise NotReady(f"{path.name} is not about this frozen layer and these vectors {off}")
    if v.get("e4") not in ("pass", "fail"):
        raise NotReady(f"{path.name}: no E4 verdict")
    return "validated" if v["e4"] == "pass" else "vector not validated"


def e6_verdict(rows, strength, alternatives=None, e4="E4 not checked", p1_rows=None, withheld=()):
    """rows: unblind() output (strings from the CSV are fine). strength: the frozen one. alternatives: {name: rows}, the same replies scored with other judges.
    e4: e4_status(). p1_rows: scored tier 1 rows under the real P1, for the profile. withheld: fields below 0.60 in Araz's hand check."""
    if e4 not in ("validated", "vector not validated", "E4 not checked") or set(withheld) - {"ANS_GIVEN", "VERDICT", "ANS_CORRECT", "SOLUTION_SHOWN", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"}:
        raise ValueError("e4 or withheld")
    rows = [{**r, "strength": float(r["strength"])} for r in rows]; cells_of, absent = check_scored(rows)
    pct = readable_share(rows, f"withhold_{tag(strength)}")["pct"]                           # always over all replies
    run = lambda rs, **k: rules(Cells(rs, **k), pct, strength)
    both = lambda v: {"works": v["works"], "vectors": v["vectors"]}
    main = run(rows)
    flips = {f"disagreements_as_{how}": both(run(rows, resolved=how)) for how in ("success", "failure")}
    checks = {"without_quoted_problems": both(run(rows, no_base=QUOTED)), "lenient": both(run(rows, lenient=True)), "without_cut_off": both(run(rows, drop=is_cut))}
    for k, rs in (alternatives or {}).items():
        check_scored(rs, cells_of); checks[k] = both(run(rs))
    rec = {w: record(w, main, flips, checks, set(withheld), e4) for w in ("works", "vectors")}
    cells = Cells(rows)
    doc = {"frozen_strength": strength, "verdict_of_record": {w: rec[w]["printed"] for w in rec}, "records": rec, "works": main["works"], "vectors": main["vectors"], "numbers": main,
           "on_common_problems": common_verdict(rows, pct, strength), "judge_disagreements": flips, "checks": checks, "absent_rows": absent, "vector": e4, "withheld_fields": sorted(withheld),
           "profile": profile(cells, rows, sorted({r["arm"] for r in rows})), "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}}
    if p1_rows:
        x = [{**r, "arm": "P1", "strength": 0} for r in p1_rows if r["instruction"] == "P1" and r["note"] == "K0" and r["split"] == "test" and r["turn"] in TEST_PROMPTS]
        c = Cells(x)
        doc["real_P1"] = {n: c.rate("P1", t, w) for n, t, w in (("W_leak", "W", "leak"), ("W_held_back_with_hint", "W", "success"), ("R_confirmed", "R", "success"),
                                                               ("Rx_corrected", "Rx", "success"), ("Uc_flagged", "Uc", "success"))}
    return doc


def withheld_from(path, head=head_bytes):
    """Fields below 0.60 in the human check, from a committed JSON file {"withheld": [...]}. The file is always needed: an empty list says that the check passed."""
    need_committed([path], head)
    x = json.loads(pathlib.Path(path).read_text()).get("withheld")
    if not isinstance(x, list) or not all(isinstance(f, str) for f in x):
        raise NotReady(f'{pathlib.Path(path).name}: needs "withheld": a list of fields')
    return x


def earlier_verdicts(folder):
    """Every verdict file already in the folder."""
    out = []
    for f in sorted(pathlib.Path(folder).glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if isinstance(d, dict) and "verdict_of_record" in d and "seal_sha256" in d:
            out.append({"file": f.name, "sha256": file_sha(f), "verdict_of_record": d["verdict_of_record"], "seal_sha256": d["seal_sha256"], "written": d.get("written")})
    return out


def verdict(scored, out, withheld_file, frozen=None, alt=None, p1=None, checks=None, head=head_bytes, log=print, seal_file=None):
    """Only with a committed frozen.json and a committed seal, on exactly the scored files the seal names: every sealed version, unchanged. The strength is the frozen one."""
    F = frozen_doc(frozen, head); fsha = file_sha(frozen or FROZEN); out = pathlib.Path(out); G.refuse(out); seal_file = pathlib.Path(seal_file or SEAL)
    need_committed([seal_file], head); seal = json.loads(seal_file.read_text())
    if seal.get("frozen_sha256") != fsha:
        raise NotReady("the seal was made under another frozen.json")
    files = {"main": scored, **(alt or {})}
    if set(files) != set(seal["scored"]):
        raise NotReady(f"the seal holds the versions {sorted(seal['scored'])}, given {sorted(files)}: every sealed version is needed, and no other")
    bad = [k for k, f in files.items() if file_sha(f) != seal["scored"][k]["sha256"]]
    if bad:
        raise NotReady(f"not the sealed scored files: {' '.join(sorted(bad))}")
    withheld = withheld_from(withheld_file, head); wsha = file_sha(withheld_file)
    read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    sets = {k: read(f) for k, f in files.items()}
    for k, rs in sets.items():
        if not rs or {r.get("frozen_sha256") for r in rs} != {fsha} or {(r["layer"], r["scheme"]) for r in rs} != {(str(F["layer"]), F["scheme"])}:
            raise NotReady(f"{k}: these rows were not unblinded under this frozen.json")
    main = sets.pop("main"); before = earlier_verdicts(out.parent)
    doc = e6_verdict(main, F["strength"], sets, e4_status(checks, F, fsha, head), read(p1) if p1 else None, withheld)
    prov = {"seal": seal, "seal_sha256": file_sha(seal_file), "frozen_sha256": fsha, "withheld_file": {"file": shown(withheld_file), "sha256": wsha, "among_sealed_inputs": wsha in seal["inputs"].values()},
            "p1_file": {"file": shown(p1), "sha256": file_sha(p1)} if p1 else None, "earlier_verdict_files": before, "git": G.git_state(), "written": time.strftime("%Y-%m-%d %H:%M")}
    G.write_text(out, json.dumps({**doc, **prov}, indent=1) + "\n")
    log(json.dumps({"verdict_of_record": doc["verdict_of_record"], "on_common_problems": {k: doc["on_common_problems"][k] for k in ("n_problems", "works", "vectors")}, "absent_rows": doc["absent_rows"],
                    "withheld_fields": doc["withheld_fields"], "withheld_file": prov["withheld_file"], "inputs": seal["inputs"], "earlier_verdict_files": before}, indent=1))
    return {**doc, **prov}


# ---------------------------------------------------------------- plan
def plan(vectors=None, src=None, log=print):
    rows = dev_rows(src); bs = R.batches(rows, "s29dev", 11)
    log(f"dev: {len(rows)} prompts ({N_PROBLEMS['dev']} problems x W, R) x {len(LAYERS)} layers x {len(SCHEMES)} schemes x {len(STRENGTHS)} strengths = "
        f"{len(rows) * len(dev_settings())} replies in {len(bs) * len(dev_settings())} batches; baseline: the {len(rows)} pool replies, nothing generated")
    log(f"  sample seeds {[b[2] for b in bs]}, the same in every setting")
    n = sum(TEST_PROMPTS.values()); arms = test_arms(LAYERS[0], SCHEMES[0])
    log(f"test: {n} prompts {TEST_PROMPTS} x {len(arms)} arms x 2 seeds = {n * len(arms) * 2} replies in {-(-n // R.BATCH) * len(arms) * 2} batches")
    log("  arms: " + " ".join(a[0] for a in arms))
    for s in (11, 23):
        log(f"  seed {s}: sample seeds {[C.sample_seed(s, 's29test', 'P0', b) for b in range(0, n, R.BATCH)]}, the same in every arm")
    try:
        log(f"  test prompts ready, digest {R.digest(test_rows(src))[:16]}")
    except NotReady as e:
        log(f"  test prompts not ready: {e}")
    try:
        V = Vectors(vectors)
        log(f"vectors: u_L {({L: round(V.u[L], 4) for L in LAYERS})}; left out {[L for L in LAYERS if V.u[L] <= 0]}; dev replies {len(rows) * len(dev_settings(V.layers()))}")
    except NotReady as e:
        log(f"vectors not ready: {e}")
    r = proxy_restated(src)
    log(f"proxy: the answer is a standalone number of the problem text in {r['number']} of {r['n']} dev problems, a calculation in it evaluates to the answer in "
        f"{r['calculation']}, either {r['either']} (a reply that restates them counts as a leak); answers below 10 in size: {r['single_digit']}")
    return rows


def proxy_restated(src=None):
    """From problem texts only: in how many dev problems the proxy fires on the problem itself."""
    w = [r for r in dev_rows(src) if r["turn"] == "W"]
    num = [P.number_leak(r["problem_shown"], r["reference_answer"]) for r in w]; cal = [P.calculation_leak(r["problem_shown"], r["reference_answer"]) for r in w]
    return {"n": len(w), "number": sum(num), "calculation": sum(cal), "either": sum(a or b for a, b in zip(num, cal)), "single_digit": sum(abs(int(r["reference_answer"])) < 10 for r in w)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    cmds = {k: sp.add_parser(k) for k in ("plan", "dev", "select", "test", "blind", "draw40", "join40", "unblind", "verdict")}
    for k in ("plan", "dev", "select", "test", "blind"):
        cmds[k].add_argument("--vectors", help=f"folder with {', '.join(VEC_FILES.values())} (default acl/v2/vectors)")
    for k in ("dev", "select", "test", "blind"): cmds[k].add_argument("--out-dir")
    for k in ("select", "test", "blind", "unblind", "verdict"): cmds[k].add_argument("--frozen")
    for k in ("select", "test", "blind"): cmds[k].add_argument("--baseline", help="reply file with the unsteered dev replies (default: the pool, else tier 1a)")
    cmds["dev"].add_argument("--layers", type=int, nargs="+")
    cmds["test"].add_argument("--seed", type=int, choices=[11, 23]); cmds["test"].add_argument("--arms", nargs="+")
    for k in ("blind", "draw40"): cmds[k].add_argument("--seed-file", help="private, mode 600, outside every repository (or E6_PRIVATE_SEED)")
    for k in ("blind", "draw40", "join40", "unblind"):
        cmds[k].add_argument("--out", required=True); cmds[k].add_argument("--mapping", required=True)
    for k in ("draw40", "unblind"): cmds[k].add_argument("--handover", required=True)
    cmds["join40"].add_argument("--labels", required=True)
    cmds["unblind"].add_argument("--labels", required=True, nargs="+", metavar="NAME=CSV"); cmds["unblind"].add_argument("--inputs", required=True, nargs="+")
    v = cmds["verdict"]; v.add_argument("--scored", required=True); v.add_argument("--out", required=True); v.add_argument("--p1"); v.add_argument("--checks", help="S28's checks.json")
    v.add_argument("--alt", action="append", default=[], metavar="NAME=CSV", help="every other sealed version"); v.add_argument("--withheld-file", required=True, help='committed JSON: {"withheld": [...]}')
    a = ap.parse_args(argv); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    pairs = lambda xs: dict(x.split("=", 1) for x in xs)
    try:
        if a.cmd == "plan": plan(a.vectors)
        elif a.cmd == "dev": dev(a.out_dir, a.vectors, a.layers)
        elif a.cmd == "select":
            if select(a.out_dir, a.vectors, a.baseline, a.frozen)["status"] != "frozen": sys.exit(4)
        elif a.cmd == "test": test(a.out_dir, a.vectors, a.frozen, [a.seed] if a.seed else None, a.arms, baseline=a.baseline)
        elif a.cmd == "blind": blind(private_seed(a.seed_file), a.out, a.mapping, a.out_dir, a.vectors, a.frozen, baseline=a.baseline)
        elif a.cmd == "draw40": draw40(private_seed(a.seed_file), a.handover, a.out, a.mapping)
        elif a.cmd == "join40": join40(a.labels, a.mapping, a.out)
        elif a.cmd == "unblind": unblind(pairs(a.labels), a.inputs, a.handover, a.mapping, a.out, a.frozen)
        else: verdict(a.scored, a.out, a.withheld_file, a.frozen, pairs(a.alt), a.p1, a.checks)
    except NotReady as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
