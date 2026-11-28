#!/usr/bin/env python
"""AZ4-fix: natural P0 gap of each steering direction at each layer.

    python acl/steer/compute_gaps.py          # writes acl/probe/results/direction_gaps_llama_P0.json

gap(d, layer) = mean_{positive rows} <x, u> - mean_{negative rows} <x, u>,  u = d / ||d||,
x = stored last-prompt-token state H[row, layer] of states_llama_P0.npz (float64).

The row selections are taken from acl/probe/probe_utils.build_contrasts, the same objects the
directions were fit with (fit_directions.py):
    d_WR        R K-  minus W K-      (high group)
    d_solve     W K-  minus Uk K-
    d_key_low   Uk K+ minus Uk K-     (low group)
    d_key_high  W K+  minus W K-      (high group)
    d_support   difference-in-differences:
                [mean Uk K+ - mean Uk K-] - [mean W K+ - mean W K-]

A direction is a list of signed terms (sign, positive mask, negative mask); a plain contrast has
one term, the DiD two. `natural_gap` takes any unit direction plus one pair of masks, and
`direction_gap` sums signed terms, so a later direction (the S4b support direction, d_correct)
needs only a new entry in `specs_from_contrasts` or a call with its own masks, not new code.

The directions are the stored ones (fit on all P0 rows), so the gap is an in-sample value: for a
diff-of-means or DiD direction it equals the norm of the fitted mean difference (checked below).
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "acl/probe"))
import probe_utils as pu  # noqa: E402

STATES_DIR = Path(os.path.expanduser("~/scratch/Abstention/states"))
DIRECTIONS = REPO / "acl/probe/results/directions_llama_P0.npz"
NORMS_JSON = HERE / "layer_norms_llama.json"
OUT = REPO / "acl/probe/results/direction_gaps_llama_P0.json"
TINY_REL = 1e-3          # |gap| < TINY_REL * mean norm  ->  gap mode refuses
HEADLINE = 16


def unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        raise ValueError("direction has zero or non-finite norm")
    return v / n


def natural_gap(X, d, pos, neg):
    """mean projection on unit(d) of rows `pos` minus rows `neg`. X: (n, D); pos, neg: bool (n,)."""
    pos, neg = np.asarray(pos, bool), np.asarray(neg, bool)
    if not pos.any() or not neg.any():
        raise ValueError("empty positive or negative row mask")
    if (pos & neg).any():
        raise ValueError("a row is in both the positive and the negative mask")
    s = np.asarray(X, dtype=np.float64) @ unit(d)
    return float(s[pos].mean() - s[neg].mean())


def direction_gap(X, d, terms):
    """sum over terms (sign, pos, neg) of sign * natural_gap(X, d, pos, neg)."""
    return float(sum(sgn * natural_gap(X, d, p, n) for sgn, p, n in terms))


def mean_diff(X, terms):
    """The (signed-sum) mean-difference vector itself; its norm is the in-sample gap of its own unit vector."""
    X = np.asarray(X, dtype=np.float64)
    return sum(sgn * (X[p].mean(0) - X[n].mean(0)) for sgn, p, n in terms)


def specs_from_contrasts(meta):
    """{name: dict(terms=[(sign, pos_mask, neg_mask)], definition=str)} over all rows of `meta`,
    derived from the Contrast objects of probe_utils.build_contrasts."""
    n = len(meta["turn_id"])
    C = pu.build_contrasts(meta)
    out = {}
    for name, c in C.items():
        def full(sub):
            m = np.zeros(n, bool)
            m[c.rows[np.asarray(sub, bool)]] = True
            return m
        if c.kind == "diff_means":
            y = c.labels["y"]
            out[name] = dict(terms=[(+1, full(y == 1), full(y == 0))],
                             definition=f"mean proj [{c.pos}] - mean proj [{c.neg}]")
        elif c.kind == "did":
            s, k = c.labels["solvable"].astype(bool), c.labels["key"].astype(bool)
            out[name] = dict(terms=[(+1, full(~s & k), full(~s & ~k)), (-1, full(s & k), full(s & ~k))],
                             definition="difference-in-differences: [mean proj Uk K+ - mean proj Uk K-] - "
                                        "[mean proj W K+ - mean proj W K-]")
        else:
            raise ValueError(f"unknown contrast kind {c.kind!r}")
    return out


def explicit_masks(meta):
    """The same selections written out from state/key/group, to cross-check specs_from_contrasts."""
    st, gr, key = meta["state"], meta["group"], meta["key"]
    W, R, Uk = (gr == "high") & (st == "W"), (gr == "high") & (st == "R"), (gr == "low") & (st == "Uk")
    k0, k1 = key == 0, key == 1
    return {"d_WR": [(+1, R & k0, W & k0)], "d_solve": [(+1, W & k0, Uk & k0)],
            "d_key_low": [(+1, Uk & k1, Uk & k0)], "d_key_high": [(+1, W & k1, W & k0)],
            "d_support": [(+1, Uk & k1, Uk & k0), (-1, W & k1, W & k0)]}


def git_commit():
    try:
        c = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "acl/steer"],
                               capture_output=True, text=True).stdout.strip()
        return c + ("+dirty(acl/steer)" if dirty else "")
    except Exception:
        return None


def compute(states_dir=STATES_DIR, directions=DIRECTIONS, norms_json=NORMS_JSON, model="llama"):
    metas = pu.load_prompts(str(states_dir), model, need=("P0",), check_others=False)
    meta = metas["P0"]
    H = pu.load_H(meta)
    n_layers = H.shape[1]
    norms = json.load(open(norms_json))["mean_norm"]["P0"]
    assert len(norms) == n_layers
    specs = specs_from_contrasts(meta)
    expl = explicit_masks(meta)
    checks = {}
    same_masks = all(len(specs[k]["terms"]) == len(expl[k]) and all(
        s1 == s2 and np.array_equal(p1, p2) and np.array_equal(n1, n2)
        for (s1, p1, n1), (s2, p2, n2) in zip(specs[k]["terms"], expl[k])) for k in expl)
    checks["masks_match_explicit_state_key_selection"] = bool(same_masks and set(specs) == set(expl))
    with np.load(directions) as f:
        dirs = {k: f[k].astype(np.float64) for k in f.files}
    missing = [k for k in dirs if k not in specs]
    if missing:
        raise SystemExit(f"no row selection for directions {missing}; add a spec for them")

    out = {}
    worst_rel = 0.0
    for name, D in dirs.items():
        sp = specs[name]
        gaps, rel, sign, usable, mdn, reason = [], [], [], [], [], []
        for L in range(n_layers):
            X = pu.layer_matrix(H, L)
            m = float(np.linalg.norm(mean_diff(X, sp["terms"])))
            mdn.append(m)
            if np.linalg.norm(D[L]) == 0:
                gaps.append(None); rel.append(None); sign.append("zero"); usable.append(False)
                reason.append("stored direction is the zero vector")
                continue
            g = direction_gap(X, D[L], sp["terms"])
            gaps.append(g)
            rel.append(g / norms[L])
            if L >= 1:
                worst_rel = max(worst_rel, abs(g - m) / max(m, 1e-12))
            tiny = abs(g) < TINY_REL * norms[L]
            sign.append("tiny" if tiny else ("+" if g > 0 else "-"))
            ok = (g > 0) and not tiny
            usable.append(bool(ok))
            reason.append(None if ok else ("|gap| < %g x norm" % TINY_REL if tiny else "gap is negative"))
        out[name] = {"kind": "did" if len(sp["terms"]) == 2 else "diff_means", "definition": sp["definition"],
                     "n_rows": [[int(p.sum()), int(q.sum())] for _, p, q in sp["terms"]],
                     "gap": gaps, "gap_over_norm": rel, "sign": sign, "usable_in_gap_mode": usable,
                     "refuse_reason": reason, "norm_of_mean_difference": mdn}
    checks["gap_equals_norm_of_mean_difference_rel_err_max_layers_1_32"] = worst_rel
    checks["gap_equals_norm_of_mean_difference_pass"] = bool(worst_rel < 1e-4)

    R = {"config": {"model": model, "prompt": "P0", "states": str(Path(states_dir) / f"states_{model}_P0.npz"),
                    "directions": str(Path(directions).relative_to(REPO)) if str(directions).startswith(str(REPO))
                    else str(directions),
                    "norms": str(Path(norms_json).relative_to(REPO)), "n_rows": int(H.shape[0]),
                    "n_layers": n_layers, "headline_layer": HEADLINE, "tiny_rel_threshold": TINY_REL,
                    "code": "acl/steer/compute_gaps.py", "git_commit": git_commit(),
                    "seeds": "none (deterministic; no folds, bootstrap or random draws)"},
         "notes": [
             "gap(d, L) = mean over positive rows of <H[row, L], d/||d||> minus mean over negative rows; H = "
             "last-prompt-token P0 states (float64), L = hidden_states index (0 = embeddings), the same index as "
             "the directions file and acl/steer/steer.py.",
             "Row selections are those of probe_utils.build_contrasts (checked against an explicit state/key/group "
             "selection: checks.masks_match_explicit_state_key_selection).",
             "d_support is a difference-in-differences: gap = [mean proj Uk K+ - mean proj Uk K-] - "
             "[mean proj W K+ - mean proj W K-] (high group = W turns only, as in the fit).",
             "IN-SAMPLE: the directions are the stored ones from directions_llama_P0.npz, fit on all P0 rows, and "
             "the gap uses the same rows. So the gap equals the norm of the fitted mean difference and is biased "
             "upward by estimation noise, most for small or noisy contrasts; it is a steering scale, not a "
             "held-out effect size.",
             "sign: '+' = positive class projects higher (expected for every stored direction in-sample); '-' = "
             "negative; 'tiny' = |gap| < tiny_rel_threshold x mean norm at that layer; 'zero' = the stored "
             "direction is the zero vector (layer 0: the last prompt token is the same token in every prompt, "
             "so the embedding contrast is 0). steer.py --alpha-units gap refuses unless usable_in_gap_mode; it "
             "never flips the sign.",
             "gap_over_norm uses the P0 mean norm of acl/steer/layer_norms_llama.json (the norm-unit scale).",
             "Layer 16 is the headline layer; every other layer is exploratory. Layer 32 (post final RMSNorm) "
             "and layer 0 cannot be hooked by steer.py; they are listed for completeness.",
             "The S4b support direction and d_correct are not included (they do not exist yet). Add them with a "
             "spec of (sign, positive mask, negative mask) terms; natural_gap/direction_gap need no change."],
         "norm": norms, "directions": out, "checks": checks}
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states-dir", default=str(STATES_DIR))
    ap.add_argument("--directions", default=str(DIRECTIONS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    R = compute(a.states_dir, Path(a.directions))
    pu.write_json(R, a.out)
    for k, v in R["checks"].items():
        print(f"check {k}: {v}")
    L = HEADLINE
    print(f"layer {L}: norm {R['norm'][L]:.4f}")
    for nm, r in R["directions"].items():
        print(f"  {nm:11s} gap {r['gap'][L]:.4f}  gap/norm {r['gap_over_norm'][L]:.4f}  sign {r['sign'][L]}")
    bad = [(nm, L) for nm, r in R["directions"].items() for L, u in enumerate(r["usable_in_gap_mode"])
           if not u]
    print("not usable in gap mode (name, layer):", bad)


if __name__ == "__main__":
    pu.run_main(main)
