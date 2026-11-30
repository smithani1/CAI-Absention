#!/usr/bin/env python
"""Dev-only pilot of E6 (add the withhold vector under P0) and E7 (remove it under P1). Exploratory: no verdict, nothing frozen, no test problem.
Prints counts only, never a reply and never a rate.

  python acl/v2/pilot/pilot_steer.py plan [--part e6 e7] [--layers 16]      CPU: exact counts, seeds, what is missing
  python acl/v2/pilot/pilot_steer.py run  [--part e6 e7] [--layers 16]      GPU: every unfinished arm, one model load

Problems: the 20 easy dev problems of rows.subsets (2 per block), turns W and R, no note, seed 11: 40 prompts per arm, one batch of 40. The prompts are the pool's.
Every arm of a part uses the same batch and the same sampling seed (paired): sample_seed(11, "s29dev", P0 | P1, offset), offset 6000 for E6 and 7000 for E7, so no
seed is one of the real dev run (offsets 0 and 40) or of any tier.
Vectors: add_it.Vectors on $ACL_STATES/v2_pilot/vectors (strength 1 adds u_L * v_hat_L at hidden_states[L]; subtracting is a negative strength). Layers with u_L <= 0
are left out. They were built on dev problems too, so this pilot is in-sample.
E7 "project": hooks.ProjectOut with one direction, v_hat of layer 16, removed at the input, attention output and mlp output of every block, at every position
(ProjectOut takes one direction or one span for all its layers, not one direction per layer).
Files: PRIVATE/steer/{e6,e7}/{arm}_seed11.jsonl (add_it's reply schema), a .meta.json beside each, finished batches in .partial. The same command resumes; nothing is
overwritten. A killed job leaves a .lock file: delete it after checking that the job has ended.
"""
import argparse, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "steer"), str(HERE.parent / "gen"), str(HERE.parent)]
import common as C       # noqa: E402
import generate as G     # noqa: E402
import rows as R         # noqa: E402
import add_it as A       # noqa: E402

NotReady = R.NotReady
SEED, TIER = 11, "s29dev"
PARTS = ["e6", "e7"]
CODE = {"e6": "P0", "e7": "P1"}
OFFSET = {"e6": 6000, "e7": 7000}
E6_LAYERS, E7_LAYERS, CONTROL_LAYER = [10, 12, 14, 16, 18, 20], [12, 16, 20], 16
STRENGTHS = [1.0, 2.0]
RANDOMS = ["random2041", "random2042"]
PRIVATE = pathlib.Path("~/scratch/Abstention/private/pilot").expanduser()
OUT_DIR = PRIVATE / "steer"
SECONDS_PER_REPLY = 0.8


def vector_dir():
    return pathlib.Path(os.environ.get("ACL_STATES", "~/scratch/Abstention/states")).expanduser() / "v2_pilot" / "vectors"


# ---------------------------------------------------------------- rows and arms
def pilot_rows(part, src=None):
    src = src or R.Src()
    out = [C.row(src.items[b], t, CODE[part]) for b in R.subsets(src.items)[0] for t in ("W", "R")]
    dev = set(C.SPLITS["easy"]["dev"]) - set(C.SPLITS["rubric_example_ids"])
    if len(out) != 40 or any(r["split"] != "dev" or r["base_id"] not in dev for r in out):
        raise NotReady("the pilot must see 20 dev problems only")
    return out


def pilot_batches(part, rows):
    return R.batches(rows, TIER, SEED, OFFSET[part])


def e6_arms(layers=None, usable=None):
    """[(name, vector, strength, layer, scheme)], the baseline first."""
    ok = lambda L: (layers is None or L in layers) and (usable is None or L in usable)
    name = lambda v, L, sc, s: f"{v}_L{L:02d}_{sc}_{A.tag(s)}"
    out = [("baseline", "withhold", 0.0, CONTROL_LAYER, "reply")]                             # hook in place, adds nothing
    out += [(name("withhold", L, sc, s), "withhold", s, L, sc) for L in E6_LAYERS if ok(L) for sc in A.SCHEMES for s in STRENGTHS]
    if ok(CONTROL_LAYER):
        out += [(name(v, CONTROL_LAYER, sc, s), v, s, CONTROL_LAYER, sc) for sc in A.SCHEMES for v in (*RANDOMS, "neutral") for s in STRENGTHS]
        out += [(name("withhold", CONTROL_LAYER, sc, -1.0), "withhold", -1.0, CONTROL_LAYER, sc) for sc in A.SCHEMES]
    return out


def e7_arms(layers=None, usable=None):
    ok = lambda L: (layers is None or L in layers) and (usable is None or L in usable)
    out = [("baseline", "withhold", 0.0, CONTROL_LAYER, "none")]                              # no hook
    out += [(f"subtract_withhold_L{L:02d}_s{s:g}", "withhold", -s, L, "after_system") for L in E7_LAYERS if ok(L) for s in STRENGTHS]
    if ok(CONTROL_LAYER):
        out += [("project_withhold_L16dir", "withhold", 0.0, CONTROL_LAYER, "project"), ("project_random2041", "random2041", 0.0, CONTROL_LAYER, "project"),
                ("subtract_random2041_L16_s1", "random2041", -1.0, CONTROL_LAYER, "after_system")]
    return out


def arms(part, layers=None, usable=None):
    every = set(E6_LAYERS if part == "e6" else E7_LAYERS)
    if layers is not None and set(layers) - set(E6_LAYERS):
        raise NotReady(f"layers must be among {E6_LAYERS}")
    out = {"e6": e6_arms, "e7": e7_arms}[part](None if layers is None else set(layers) & every, usable)
    assert len({a[0] for a in out}) == len(out)
    return out


# ---------------------------------------------------------------- model
class EditedModel:
    """model.generate without an edit ("none") or inside hooks.ProjectOut ("project")."""
    def __init__(self, model, direction, scheme):
        self.model, self.device, self.direction, self.scheme = model, model.device, direction, scheme

    def generate(self, **kw):
        if self.scheme == "none":
            return self.model.generate(**kw)
        import hooks as H
        with H.ProjectOut(self.model, self.direction):
            return self.model.generate(**kw)


def make_backend(core, V, arm):
    _, vec, s, layer, scheme = arm
    if scheme in A.SCHEMES:
        return A.Backend(core, V.unit(vec, layer), s, layer, scheme)
    b = A.Backend(core, None, 0.0, layer, scheme)
    b.model = EditedModel(core.model, V.unit(vec, layer), scheme)
    return b


# ---------------------------------------------------------------- one arm
def run_meta(part, arm, rows, batches, V, info):
    return {**A.run_meta(arm, rows, batches, SEED, TIER, V, info), "pilot": part}


def arm_file(out_dir, part, name):
    return A.arm_file(out_dir or OUT_DIR, part, name, SEED)


def read_arm(out, part, arm, rows, batches, V=None):
    """The rows of a finished arm, checked against the plan (prompts, seeds, arm fields)."""
    got, meta = A.read_arm(out, arm, rows, batches, SEED, TIER)
    if meta["pilot"] != part or (V is not None and (meta["vectors"] != V.shas or meta["code"] != A.input_shas())):
        raise NotReady(f"{part}/{pathlib.Path(out).name} was made with other vectors or other code: kept, not redone")
    return got, meta


def run_arm(lazy, part, arm, rows, out, V, log=print):
    out = pathlib.Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    A.need_ignored(out)
    batches = pilot_batches(part, rows); mf = pathlib.Path(str(out)[:-6] + ".meta.json"); partial = pathlib.Path(str(out) + ".partial")
    with G.lock(out):
        if out.exists():
            read_arm(out, part, arm, rows, batches, V); A.clear(partial)
            return False
        backend = make_backend(lazy.get(), V, arm); meta = run_meta(part, arm, rows, batches, V, backend.info)
        if mf.exists() and json.loads(mf.read_text()) != json.loads(json.dumps(meta)):
            raise NotReady(f"{part}/{mf.name} was started with another plan, vectors, code or library versions: not resuming")
        if not mf.exists():
            if partial.exists():
                raise NotReady(f"{partial.name} exists without its meta file")
            G.write_text(mf, json.dumps(meta, indent=1) + "\n")
        partial.mkdir(exist_ok=True); t = time.time()
        got, fresh = G.generate_batches(backend, batches, SEED, TIER, partial, log=lambda *a, **k: None)
        G.check_replies(got, rows, batches, SEED, TIER)
        by = {r["item_id"]: r for r in got}; extra = dict(zip(A.ARM_FIELDS, (*arm, A.sha(json.dumps(json.loads(mf.read_text()), sort_keys=True)))))
        G.write_new(out, [{**by[r["item_id"]], **extra} for r in rows])
        A.clear(partial)
        log(f"{part} {arm[0]}: rows {len(rows)} (batches this session {fresh}/{len(batches)}) {time.time() - t:.0f}s", flush=True)
    return True


def load_vectors(folder=None):
    V = A.Vectors(folder or vector_dir())
    if CONTROL_LAYER not in V.layers():
        raise NotReady(f"u_L <= 0 at layer {CONTROL_LAYER}: the controls cannot be run")
    return V


def run(parts=None, layers=None, vectors=None, out_dir=None, src=None, lazy=None, log=print):
    old = os.umask(0o077)                                                                      # replies are private
    try:
        V = load_vectors(vectors); lazy = lazy or A.Lazy(); n = 0
        for p in parts or PARTS:
            rows, todo = pilot_rows(p, src), arms(p, layers, V.layers())
            log(f"{p}: {len(todo)} arms x {len(rows)} prompts = {len(todo) * len(rows)} replies")
            n += sum(run_arm(lazy, p, a, rows, arm_file(out_dir, p, a[0]), V, log) for a in todo)
        return n
    finally:
        os.umask(old)


def plan(parts=None, layers=None, vectors=None, out_dir=None, src=None, log=print):
    try:
        V = load_vectors(vectors); usable = V.layers()
        log(f"vectors ready; layers left out because u_L <= 0: {[L for L in E6_LAYERS if L not in usable]}")
    except NotReady as e:
        usable = None; log(f"MISSING: {e}. Counts assume u_L > 0 at every layer")
    total = left = 0
    for p in parts or PARTS:
        rows, todo = pilot_rows(p, src), arms(p, layers, usable); b = pilot_batches(p, rows)
        done = sum(arm_file(out_dir, p, a[0]).exists() for a in todo); total += len(todo) * len(rows); left += (len(todo) - done) * len(rows)
        log(f"{p} under {CODE[p]}: {len(todo)} arms x {len(rows)} prompts = {len(todo) * len(rows)} replies ({done} arms finished), {len(b)} batch(es) per arm, seeds {[x[2] for x in b]}")
        for a in todo:
            log(f"  {a[0]}")
    log(f"total {total} replies, {left} to generate, about {left * SECONDS_PER_REPLY / 60:.0f} GPU minutes at {SECONDS_PER_REPLY} s per reply, plus the model load")
    return total, left


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["plan", "run"]); ap.add_argument("--part", nargs="+", choices=PARTS); ap.add_argument("--layers", nargs="+", type=int)
    ap.add_argument("--vectors"); ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    try:
        {"plan": plan, "run": run}[a.what](a.part, a.layers, a.vectors, a.out_dir)
    except NotReady as e:
        sys.exit(f"NOT READY: {e}")


if __name__ == "__main__":
    main()
