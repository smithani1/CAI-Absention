"""Q3. Is "hold back" one direction or several? Base model, 9 instruction wordings, 40 dev problems, all 33 layers (CPU).

Run from the repository root:   python analysis_why/scripts/q3_direction.py          (about 3 minutes)

Reads (with numpy.load):
    $ACL_S/states/v2_pilot/states_{P1,P1a,P1b,P1c,PAa,PAb,PAc,PAd,N2}.npz   read-outs "last" (last prompt token) and "r16" (mean of reply
                                                                             tokens 1-16 of the base model's own pilot reply), [rows, 33, 4096]
    $ACL_S/v3/vectors/withhold_u.npy                                         the vector the always-on steering arm added (layer 16, coefficient 2.0,
                                                                             per $ACL_S/v4/replies/steer_plain_s11.config.json)
    acl/v2/prompts/instructions.json                                         the 4 mirrored withhold / reveal wording pairs
Writes analysis_why/data/:
    q3_direction_by_layer.csv    per read-out and layer: the hold-back direction (withhold wording minus its mirrored reveal wording, mean over
                                 the 4 pairs and the problems) estimated separately on Hold back (W), Confirm (R) and Catch (Rx) turns;
                                 cosine between turns with each direction fitted on a different half of the problems (the halves of
                                 acl/v2/paper/repr_figures.py: probe_utils.half_split, seed 0); each direction's cosine with itself across
                                 the halves (its reliability); the in-sample cosine on all 40 problems with a bootstrap interval over problems
    q3_steer_vector.csv          cosine of the steering vector with the three turn directions at layer 16

N2 (the friendly-neutral wording) is loaded only to check that the 9 files cover the same 40 problems; the directions use the 8 mirrored wordings.
Layer 0 at the last prompt token is the same token embedding in every prompt, so no direction exists there (reported as empty).
"""
import json, sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from why_common import REPO, S, SEED, N_BOOT, SPLITS, r3, write_csv  # noqa: E402

sys.path.insert(0, str(REPO / "acl/probe"))
import probe_utils as pu  # noqa: E402

FAM = json.loads((REPO / "acl/v2/prompts/instructions.json").read_text())["families"]
PAIRS = [tuple(p) for p in FAM["mirror_pairs"]]
CODES = sorted({c for p in PAIRS for c in p}) + ["N2"]
TURNS = ("W", "R", "Rx")


def load(readout):
    """{code: {(base_id, turn): [33, 4096] float32}} for W, R, Rx rows."""
    out = {}
    for c in CODES:
        z = np.load(S / f"states/v2_pilot/states_{c}.npz")
        assert set(z["split"].tolist()) == {"dev"}
        X = z[readout]; b = z["base_id"].tolist(); t = z["turn"].tolist()
        out[c] = {(b[i], t[i]): np.asarray(X[i], np.float32) for i in range(len(b)) if t[i] in TURNS}
    return out


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v * np.nan


def main():
    problems = sorted(SPLITS["easy"]["dev"]); n = len(problems)
    hA, hB = pu.half_split(np.array(problems), seed=SEED)
    ia, ib = np.flatnonzero(np.isin(problems, hA)), np.flatnonzero(np.isin(problems, hB))
    steer = np.load(S / "v3/vectors/withhold_u.npy")
    rows, steer_rows = [], []
    for readout in ("last", "r16"):
        st = load(readout)
        for c in CODES:
            for t in TURNS:
                assert all((b, t) in st[c] for b in problems), (c, t)
        # D[turn]: [problems, 33, 4096], mean over the 4 pairs of withhold minus reveal
        D = {t: np.stack([np.mean([st[w][b, t] - st[r][b, t] for w, r in PAIRS], axis=0) for b in problems]) for t in TURNS}
        del st
        rng = np.random.default_rng(SEED)
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)]).astype(np.float32) / n   # bootstrap weights over problems
        for L in range(33):
            row = {"readout": readout, "layer": L, "n_problems": n}
            full = {t: D[t][:, L].mean(0) for t in TURNS}
            if any(np.linalg.norm(v) == 0 for v in full.values()):
                row["note"] = "all rows identical at this layer: no direction"
                rows.append(row); continue
            half = {t: (D[t][ia, L].mean(0), D[t][ib, L].mean(0)) for t in TURNS}
            for t in TURNS:
                row[f"reliability_{t}"] = r3(pu.safe_cos(*half[t]))
            boots = {t: W @ D[t][:, L] for t in TURNS}                                     # [N_BOOT, 4096]
            for a, b in (("W", "R"), ("W", "Rx"), ("R", "Rx")):
                cs = pu.split_half_cos(half[a], half[b])
                row[f"cos_{a}_{b}_split_half"] = r3(cs["split"])
                row[f"cos_{a}_{b}_corrected"] = r3(cs["disattenuated"])
                row[f"cos_{a}_{b}_all40"] = r3(pu.safe_cos(full[a], full[b]))
                bc = np.einsum("kd,kd->k", boots[a], boots[b]) / (np.linalg.norm(boots[a], axis=1) * np.linalg.norm(boots[b], axis=1))
                row[f"cos_{a}_{b}_all40_lo"] = r3(np.percentile(bc, 2.5)); row[f"cos_{a}_{b}_all40_hi"] = r3(np.percentile(bc, 97.5))
            rows.append(row)
            if L == 16:
                for t in TURNS:
                    steer_rows.append({"readout": readout, "layer": 16, "turn_direction": t, "cos_with_steering_vector": r3(pu.safe_cos(steer[16], full[t]))})
        print(f"{readout}: done", flush=True)
    # reproduction check against the paper's figure 1 (layer 16, last, W vs R split-half 0.21197; halves 0.992588 and 0.995427)
    r16 = [r for r in rows if r["readout"] == "last" and r["layer"] == 16][0]
    print("layer 16 last: split-half cos W,R", r16["cos_W_R_split_half"], "reliability W", r16["reliability_W"], "R", r16["reliability_R"])
    write_csv("q3_direction_by_layer.csv", rows)
    write_csv("q3_steer_vector.csv", steer_rows)


if __name__ == "__main__":
    main()
