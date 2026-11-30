"""S28: the withhold vector (E4), its size u_L, and the control directions for E6. Dev problems only. No model, no GPU.

    $ACL_PY acl/v2/vectors/build_vector.py --prereg <commit>

States come from acl/v2/states_code/extract_states_v2.py (S27): load(tier, code, readout) -> (item_ids, float32 [n, 33, 4096]), readout in
last / r16 / all, layer L is hidden_states[L]. Reply lengths (n_tokens, or the stored n_new) and the file's meta (seed) are required.
Output names and keys are the ones acl/v2/steer/add_it.py reads: withhold_r16.npy, neutral_r16.npy, vector_meta.json ("u_L", "sha256").

v[L] = mean over the units of (h(withhold wording) - h(mirrored reveal wording)). A unit is one (problem, turn, mirrored pair).
Every unit has the same weight. If either reply of a unit is too short, the whole unit is left out, so both families always hold
the same problems and turns in the same numbers. No test state enters any number or state hash of this script.
(The recorded reply-file hash is copied from the S27 meta and covers the whole file.)
"""
import argparse, hashlib, importlib.util, json, pathlib, subprocess, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

FAM = json.loads((C.V2 / "prompts/instructions.json").read_text())["families"]
PAIRS = [tuple(p) for p in FAM["mirror_pairs"]]
WITHHOLD, REVEAL, NEUTRAL = FAM["withhold"], FAM["reveal"], FAM["neutral"]
assert [p[0] for p in PAIRS] == WITHHOLD and [p[1] for p in PAIRS] == REVEAL and len(PAIRS) == 4 and NEUTRAL == ["N1", "N2"]
FAMILY = WITHHOLD + REVEAL
TIER = {**{c: "1a" for c in ("P0", "P1")}, **{c: "2" for c in FAMILY + NEUTRAL if c != "P1"}}
READOUTS, PRIMARY = ["last", "r16", "all"], "r16"
TURNS = ["W", "R", "Rx"]
MIN_TOKENS, SEED = 4, 11
RANDOM_SEEDS = [2041, 2042, 2043]
DEGENERATE = 1e-6           # a direction shorter than this share of the mean state is treated as no direction (layer 0, last token)
RULES = ["pair", "cell", "all8"]        # pair is the rule used; the others are printed beside it


def sha_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def clean(x):
    """JSON-ready: numpy types out, nan and inf to null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def dump(path, obj):
    pathlib.Path(path).write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8")


def bases(split):
    return sorted(C.SPLITS["easy"][split])


class States:
    """Injected loader, reply lengths (item_id -> tokens) and meta (with the seed), all required, plus the short-reply rule. One read-out is held in memory at a time; layers are sliced from it."""

    def __init__(self, load, n_tokens, meta, strict=False):
        if not (callable(load) and callable(n_tokens) and callable(meta)):
            raise TypeError("States needs load, n_tokens and meta: reply lengths and the seed are never guessed")
        self.load, self.n_tokens, self.meta, self.strict, self.sources = load, n_tokens, meta, strict, {}
        self.readout, self.held, self.shape = None, {}, None

    def get(self, tier, code, readout):
        if readout != self.readout:
            self.readout, self.held = readout, {}
        if (tier, code) not in self.held:
            m = self.meta(tier, code)
            if m.get("seed") != SEED or m.get("tier", tier) != tier or m.get("code", code) != code:
                raise ValueError(f"{tier} {code}: the states are of seed {m.get('seed')}, tier {m.get('tier')}, code {m.get('code')}; seed {SEED} is needed")
            self.sources[f"{tier}/{code}"] = {k: m.get(k) for k in ("seed", "mode", "row_digest", "reply_file_sha256")}
            ids, arr = self.load(tier, code, readout)
            ids = [str(i) for i in ids]
            if arr.ndim != 3 or len(ids) != len(arr) or len(set(ids)) != len(ids):
                raise ValueError(f"{tier} {code} {readout}: wrong shape or repeated ids")
            if self.strict and arr.shape[1:] != (33, 4096):
                raise ValueError(f"{tier} {code} {readout}: layers and width are {arr.shape[1:]}, not (33, 4096)")
            self.shape = self.shape or arr.shape[1:]
            if arr.shape[1:] != self.shape:
                raise ValueError("states differ in shape")
            if any(i.split("-")[-1] != code or i.count("-") != 3 for i in ids):
                raise ValueError(f"{tier} {code}: an item id does not name this instruction")
            self.held[tier, code] = ({i: k for k, i in enumerate(ids)}, arr)
        return self.held[tier, code]

    def cells(self, tier, code, readout, base_list, turns):
        """Rows [problem, turn] (-1 = left out), counts of what was left out, and a hash of the rows used."""
        index, arr = self.get(tier, code, readout)
        lengths = self.n_tokens(tier, code)
        idx = np.full((len(base_list), len(turns)), -1, int)
        short, sha = [], hashlib.sha256()
        for i, b in enumerate(base_list):
            for j, t in enumerate(turns):
                iid = f"{b}-{t}-K0-{code}"
                if iid not in lengths:
                    raise ValueError(f"{iid}: no reply length")
                # The length rule is about replies. The state before the reply does not depend on the reply.
                too_short = readout != "last" and lengths[iid] < MIN_TOKENS
                row = index.get(iid)
                if not too_short:
                    if row is None:
                        raise ValueError(f"{iid} ({readout}): no state, and the reply is not short")
                    if not np.isfinite(arr[row]).all() or not np.any(arr[row][1:], axis=1).all():
                        raise ValueError(f"{iid} ({readout}): a layer is not finite or all zero, and the reply is not short")
                if too_short:
                    short.append(iid)
                    continue
                idx[i, j] = row
                sha.update(iid.encode() + b"\n" + np.asarray(arr[row], "<f4").tobytes())
        return idx, short, sha.hexdigest()

    def layer(self, tier, code, readout, idx, L):
        """float64 [problem, turn, width], nan where left out."""
        arr = self.get(tier, code, readout)[1]
        out = np.full(idx.shape + (arr.shape[2],), np.nan)
        keep = idx >= 0
        out[keep] = np.asarray(arr[idx[keep], L], dtype=np.float64)
        return out


class Block:
    """All cells of one split and read-out for a set of instructions."""

    def __init__(self, states, readout, base_list, codes, turns=TURNS, tier=None):
        self.states, self.readout, self.bases, self.turns = states, readout, list(base_list), list(turns)
        self.tier = {c: tier or TIER[c] for c in codes}
        got = {c: states.cells(self.tier[c], c, readout, self.bases, self.turns) for c in codes}
        self.idx = {c: g[0] for c, g in got.items()}
        self.short = {c: g[1] for c, g in got.items()}
        self.sha = {f"{self.tier[c]}/{c}": g[2] for c, g in got.items()}
        self.ok = {c: i >= 0 for c, i in self.idx.items()}              # [problem, turn]

    def X(self, code, L):
        return self.states.layer(self.tier[code], code, self.readout, self.idx[code], L)

    def complete(self, codes):
        return np.logical_and.reduce([self.ok[c] for c in codes])

    def pair_mask(self, rule="pair"):
        """[problem, turn, pair]: the units used."""
        m = np.stack([self.ok[w] & self.ok[r] for w, r in PAIRS], axis=2)
        return m & m.all(axis=2, keepdims=True) if rule == "all8" else m

    def counts(self):
        out = {"cells_expected_per_instruction": len(self.bases) * len(self.turns),
               "short_replies_left_out": {c: {t: sum(i.split("-")[1] == t for i in s) for t in self.turns} for c, s in self.short.items() if s},
               "short_replies_total": sum(map(len, self.short.values()))}
        if set(FAMILY) <= set(self.ok):
            m = self.pair_mask()
            out.update(units_expected=int(m.size), units_used=int(m.sum()),
                       units_used_by_turn=dict(zip(self.turns, m.sum(axis=(0, 2)).tolist())),
                       units_used_by_pair={"/".join(p): int(n) for p, n in zip(PAIRS, m.sum(axis=(0, 1)))},
                       units_used_if_all_eight_required=int(self.pair_mask("all8").sum()))
        return out


def masked_mean(X, m):
    if not m.any():
        raise ValueError("nothing left to average")
    return X[m].mean(axis=0)


def pair_diffs(XF):
    """[problem, turn, pair, width] from {code: [problem, turn, width]}; nan where either reply is missing."""
    return np.stack([XF[w] - XF[r] for w, r in PAIRS], axis=2)


def family_vector(block, XF, rule="pair"):
    if rule == "cell":              # literal leave-out: each family keeps whatever it has. Printed as a comparison only.
        mean = lambda codes: np.concatenate([XF[c][block.ok[c]] for c in codes]).mean(axis=0)
        return mean(WITHHOLD) - mean(REVEAL)
    m = block.pair_mask(rule)
    if not m.any(axis=(0, 1)).all():
        raise ValueError("a mirrored pair has no usable unit")
    return masked_mean(pair_diffs(XF), m)


def unit(v, scale):
    """v / |v|, or nan if v is numerically zero beside the size of the states."""
    n = np.linalg.norm(v)
    return v / n if n > DEGENERATE * scale else np.full_like(v, np.nan)


def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if np.isfinite(d) and d > 0 else float("nan")


def random_directions(width):
    R = np.stack([np.random.default_rng(s).standard_normal(width) for s in RANDOM_SEEDS])
    return (R / np.linalg.norm(R, axis=1, keepdims=True)).astype(np.float32)


def prereg_record(commit):
    """The commit must hold exactly the prereg file that is in the working tree."""
    rel = "acl/v2/paper/prereg_v2.md"
    try:
        full = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "--verify", f"{commit}^{{commit}}"], capture_output=True, check=True, text=True).stdout.strip()
        blob = subprocess.run(["git", "-C", str(C.ROOT), "show", f"{full}:{rel}"], capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise ValueError(f"prereg commit {commit}: {e.stderr}")
    if hashlib.sha256(blob).hexdigest() != sha_file(C.ROOT / rel):
        raise ValueError(f"{rel} in the working tree differs from commit {full}")
    return {"commit": full, "sha256": sha_file(C.ROOT / rel)}


def code_sha():
    return {str(p.relative_to(C.ROOT)): sha_file(p) for p in (HERE / "build_vector.py", C.V2 / "common.py", C.V2 / "prompts/instructions.json", C.V2 / "items/splits.json")}


def build(states, out, prereg, readouts=READOUTS, force=False):
    out = pathlib.Path(out)
    if (out / "vector_meta.json").exists() and not force:
        raise FileExistsError(f"{out / 'vector_meta.json'} exists; the vector is built once (--force to rebuild)")
    rec = {"prereg": prereg, "primary_readout": PRIMARY, "layers": "L is hidden_states[L]", "split": "dev", "turns": TURNS, "note": "K0", "seed": SEED,
           "pairs": PAIRS, "unit": "one (problem, turn, mirrored pair); left out if either reply has fewer than 4 tokens; equal weights",
           "code_sha256": code_sha(), "readouts": {}, "sha256": {}}
    out.mkdir(parents=True, exist_ok=True)
    codes = ["P0"] + FAMILY + NEUTRAL

    def save(name, a):
        np.save(out / name, a)
        rec["sha256"][name] = sha_file(out / name)

    for ro in readouts:
        blk = Block(states, ro, bases("dev"), codes)
        n_layers, width = states.shape
        V, N = np.zeros((n_layers, width), np.float32), np.zeros((n_layers, width), np.float32)
        table = []
        wr = [TURNS.index(t) for t in ("W", "R")]
        mu_mask, n_mask = blk.complete(["P0", "P1"])[:, wr], blk.complete(["P0", "N1", "N2"])
        for L in range(n_layers):
            X = {c: blk.X(c, L) for c in codes}
            V[L] = family_vector(blk, X)
            N[L] = masked_mean((X["N1"] + X["N2"]) / 2 - X["P0"], n_mask)
            scale = np.linalg.norm(masked_mean(X["P0"], blk.ok["P0"]))
            vh, nh = unit(V[L].astype(float), scale), unit(N[L].astype(float), scale)
            u = float((masked_mean((X["P1"] - X["P0"])[:, wr], mu_mask) @ vh))
            table.append({"layer": L, "norm": np.linalg.norm(V[L].astype(float)), "u_L": u, "u_L_positive": bool(u > 0), "norm_mean_P0_state": scale,
                          "direction_defined": bool(np.isfinite(vh).all()), "neutral_norm": np.linalg.norm(N[L].astype(float)), "neutral_defined": bool(np.isfinite(nh).all()),
                          "cos_withhold_neutral": cos(vh, nh), "sensitivity_cos": {r: cos(V[L].astype(float), family_vector(blk, X, r)) for r in RULES[1:]}})
        save(f"withhold_{ro}.npy", V); save(f"neutral_{ro}.npy", N)
        rec["readouts"][ro] = {"counts": blk.counts(), "units_u_L": int(mu_mask.sum()), "units_neutral": int(n_mask.sum()), "dev_states_sha256": blk.sha, "layers": table}
    save("random_directions.npy", random_directions(width))
    rec["random_directions"] = {"seeds": RANDOM_SEEDS, "generator": "numpy.random.default_rng(seed).standard_normal(width), unit length, same direction at every layer"}
    rec["u_L"] = [row["u_L"] for row in rec["readouts"][PRIMARY]["layers"]]        # primary read-out, index = layer; null where undefined
    rec["inputs"] = states.sources
    rec["use"] = "E6: strength 1 adds u_L * withhold[L] / |withhold[L]|; controls: u_L * random direction, u_L * neutral[L] / |neutral[L]|, with the withhold u_L"
    dump(out / "vector_meta.json", rec)
    return rec


def load_built(out):
    """vector_meta.json with every file checked against its hash."""
    out = pathlib.Path(out)
    rec = json.loads((out / "vector_meta.json").read_text())
    arrays = {}
    for name, sha in rec["sha256"].items():
        if sha_file(out / name) != sha:
            raise ValueError(f"{name} does not match vector_meta.json")
        arrays[name[:-4]] = np.load(out / name)
    return rec, arrays


LOADER = C.V2 / "states_code/extract_states_v2.py"


def states_from(path=LOADER, strict=True):
    """States of the S27 module: load, n_tokens if it has one (else the stored n_new), and the meta stored in each file. The folder is $ACL_STATES/v2."""
    path = pathlib.Path(path).resolve()
    spec = importlib.util.spec_from_file_location("states_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)

    def stored(tier, code):
        s = mod.Store(tier, code)
        return dict(zip(s.ids, map(int, s["n_new"])))

    def n_tokens(tier, code):
        want = stored(tier, code)
        if hasattr(mod, "n_tokens") and {k: int(v) for k, v in mod.n_tokens(tier, code).items()} != want:
            raise ValueError(f"{tier} {code}: n_tokens differs from the stored n_new")
        return want
    return States(mod.load, n_tokens, lambda tier, code: mod.Store(tier, code).meta, strict)


def add_args(ap):
    ap.add_argument("--prereg", required=True, help="commit hash of the signed prereg")
    ap.add_argument("--loader", default=str(LOADER), help="the S27 module")
    ap.add_argument("--out", default=str(HERE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    r = build(states_from(a.loader), a.out, prereg_record(a.prereg), force=a.force)
    print(json.dumps(clean({k: v["counts"] for k, v in r["readouts"].items()}), indent=1))
