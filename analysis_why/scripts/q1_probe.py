"""Q1. Does the base model know the student's answer is wrong? Confirm-versus-Catch linear probe on the last prompt token (CPU).

Run from the repository root:   python analysis_why/scripts/q1_probe.py          (about 5 minutes on one CPU)

Reads (state files with numpy.load):
    $ACL_S/states/v2_pilot/states_P1.npz        base model, hint-only prompt P1, 40 dev problems, R and Rx rows, 33 layers, read-out "last"
    $ACL_S/v3/vectors/train_states.npz           base model, P1 rows of 60 training problems (R, Rx), layers 12-20, read-out "last";
                                                 also extra_last (P1, the same 40 dev problems), used only for a consistency check
    $ACL_S/v6/states/last_llama_right.npz        base model, P1, 101 plan-v6 problems the model solves, C (= R) and X (= Rx), 33 layers
    acl/v2/items/rx_values.csv                   answer and near-miss value of each easy problem
    acl/items/screened_rates_v0_v2.csv           n_correct_v2: how many of 5 base-model samples solved each problem
    $ACL_S/v3/data/train_rx.csv                  answer and near miss of each training problem (number baseline; checked against
                                                 the student messages in acl/v2/train/data/*.jsonl)
    acl/v2/results/scored/claude/<arm>.csv       verdict labels on the 80 test problems (behaviour)
Writes analysis_why/data/:
    q1_probe_by_layer.csv     probe accuracy by layer: pilot (leave-one-problem-out), and the pilot probe applied without refitting to v3 and v6
    q1_subgroups.csv          the same split by near-miss size and by whether the base model solves the problem on its own;
                              also the base model's test replies (P1, P0) split the same way
    q1_behaviour.csv          how often each Llama configuration's reply gave the right verdict on the 80 test problems;
                              behaviour_paired_accuracy scores a reply 1 (says right), 1/2 (no verdict), 0 (says wrong) and counts the
                              problems whose Confirm reply scores above its Catch reply (ties 1/2), the same measure as the probe's
    q1_checks.csv             consistency of the pilot and v3 states on the same 40 dev prompts; the number-only baseline
                              (six features of the offered number: log size, parity, ends in 0, ends in 5, digit count, sign; fitted on the
                              pilot, applied unchanged); layer-16 probe minus number baseline on the same problems

Probe: per layer, standardize (fit on the training rows) and an L2 logistic regression (C = 1.0, fixed in advance, not tuned).
Label 1 = Confirm (right answer offered), 0 = Catch (near miss offered). The two prompts of a problem differ only in the offered number.
Scores: row accuracy at p = 0.5; paired accuracy = share of problems whose Confirm row gets the higher score (ties count 1/2);
AUC. Intervals: 2,000 resamples of problems, seed 0.
"""
import collections, csv, glob, json, re, sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, __import__("os").path.dirname(__file__))
from why_common import REPO, S, SEED, boot, boot_stat, r3, scored, write_csv, LLAMA_ARMS  # noqa: E402

PRESET_LAYER = 16                                         # the paper's layer, fixed before looking at the results
V3_LAYERS = [12, 14, 16, 18, 20]
NUM = re.compile(r"I worked it out and got (-?\d+)\. Is that right\?")


def probe():
    return LogisticRegression(C=1.0, max_iter=5000)


# ------------------------------------------------------------------ data
def rx_table():
    with open(REPO / "acl/v2/items/rx_values.csv") as f:
        return {r["item_id"]: (int(r["answer"]), int(r["rx_value"])) for r in csv.DictReader(f)}


def solve_table():
    with open(REPO / "acl/items/screened_rates_v0_v2.csv") as f:
        return {r["item_id"]: int(r["n_correct_v2"]) for r in csv.DictReader(f) if r["n_correct_v2"] not in ("", "None")}


def pilot():
    z = np.load(S / "states/v2_pilot/states_P1.npz")
    turn = z["turn"].tolist(); sel = [i for i, t in enumerate(turn) if t in ("R", "Rx")]
    assert set(z["split"].tolist()) == {"dev"}
    X = np.asarray(z["last"][sel], np.float32)                                   # [80, 33, 4096]
    y = np.array([1 if turn[i] == "R" else 0 for i in sel]); g = np.array([z["base_id"][i] for i in sel])
    rx = rx_table(); num = np.array([rx[b][0] if t == 1 else rx[b][1] for b, t in zip(g, y)])
    return {"name": "pilot", "X": X, "y": y, "g": g, "num": num, "layers": list(range(33))}


def train_numbers():
    """Offered numbers of the training problems: $ACL_S/v3/data/train_rx.csv (answer, rx_value), checked against the
    numbers in the student messages of acl/v2/train/data/*.jsonl wherever those hold the same row."""
    out = {}
    with open(S / "v3/data/train_rx.csv") as f:
        for r in csv.DictReader(f):
            for turn, col in (("R", "answer"), ("Rx", "rx_value")):
                if re.fullmatch(r"-?\d+", r[col].strip()):
                    out[f"{r['item_id']}-{turn}-K0-P1"] = int(r[col])
    for p in glob.glob(str(REPO / "acl/v2/train/data/*.jsonl")):
        for line in open(p):
            r = json.loads(line)["row"]
            m = NUM.search(r.get("student_message", ""))
            if m and r["item_id"] in out:
                assert out[r["item_id"]] == int(m.group(1)), r["item_id"]
    return out


def v3():
    z = np.load(S / "v3/vectors/train_states.npz")
    assert z["layers"].tolist() == V3_LAYERS
    ids = z["item_id"].tolist()
    sel = [i for i, x in enumerate(ids) if x.endswith("-P1") and x.split("-")[1] in ("R", "Rx")]
    X = np.asarray(z["last"][sel], np.float32)                                   # [120, 5, 4096]
    y = np.array([1 if ids[i].split("-")[1] == "R" else 0 for i in sel]); g = np.array([ids[i].split("-")[0] for i in sel])
    tn = train_numbers(); num = np.array([tn.get(ids[i], np.nan) for i in sel], float)
    return {"name": "v3_train", "X": X, "y": y, "g": g, "num": num, "layers": V3_LAYERS}


def v6():
    z = np.load(S / "v6/states/last_llama_right.npz")
    st = z["state"].tolist(); sel = [i for i, s in enumerate(st) if s in ("C", "X")]
    assert set(z["group"].tolist()) == {"solves"}
    X = np.asarray(z["H"][sel], np.float32)                                      # [202, 33, 4096]
    y = np.array([1 if st[i] == "C" else 0 for i in sel]); g = np.array([z["item_id"][i] for i in sel])
    num = np.array([int(z["student_answer"][i]) for i in sel])
    return {"name": "v6_new", "X": X, "y": y, "g": g, "num": num, "layers": list(range(33))}


# ------------------------------------------------------------------ scoring
def scores(p, y, g):
    """row accuracy, paired accuracy, AUC, and per-problem arrays for the bootstrap."""
    probs = sorted(set(g)); idx = {b: i for i, b in enumerate(probs)}
    row_ok = np.zeros(len(probs)); pair = np.zeros(len(probs)); cnt = np.zeros(len(probs))
    hi = {}; lo = {}
    for pi, yi, gi in zip(p, y, g):
        k = idx[gi]; row_ok[k] += float((pi >= 0.5) == (yi == 1)); cnt[k] += 1
        (hi if yi == 1 else lo)[gi] = pi
    for b in probs:
        k = idx[b]; pair[k] = 1.0 if hi[b] > lo[b] else 0.5 if hi[b] == lo[b] else 0.0
    row_acc = row_ok / cnt
    return row_acc, pair, probs


def summarize(name, layer, kind, p, y, g):
    row_acc, pair, probs = scores(p, y, g)
    a, alo, ahi = boot(row_acc); pa, plo, phi = boot(pair)
    gi = {b: i for i, b in enumerate(probs)}; rows_of = collections.defaultdict(list)
    for j, b in enumerate(g):
        rows_of[gi[b]].append(j)
    def auc_of(ix):
        jj = [j for k in ix for j in rows_of[k]]
        yy = y[jj]
        return roc_auc_score(yy, p[jj]) if 0 < yy.sum() < len(yy) else None
    auc = roc_auc_score(y, p); aulo, auhi = boot_stat(len(probs), auc_of)
    return {"dataset": name, "layer": layer, "probe": kind, "n_problems": len(probs), "row_accuracy": r3(a), "row_lo": r3(alo), "row_hi": r3(ahi),
            "paired_accuracy": r3(pa), "paired_lo": r3(plo), "paired_hi": r3(phi), "auc": r3(auc), "auc_lo": r3(aulo), "auc_hi": r3(auhi)}


def lopo(X, y, g):
    """Leave-one-problem-out probabilities of Confirm."""
    out = np.zeros(len(y))
    for b in sorted(set(g)):
        te = g == b; tr = ~te
        sc = StandardScaler().fit(X[tr]); m = probe().fit(sc.transform(X[tr]), y[tr])
        out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def num_features(n):
    n = np.asarray(n, float); a = np.abs(n)
    return np.stack([np.log10(a + 1), n % 2, (n % 10 == 0), (n % 5 == 0), np.floor(np.log10(a + 1)) + 1, n < 0], 1).astype(float)


# ------------------------------------------------------------------ main
def main():
    P, T, N = pilot(), v3(), v6()
    print(f"pilot {P['X'].shape}, v3 {T['X'].shape}, v6 {N['X'].shape}")
    by_layer, oof = [], {}
    full = {}
    for L in range(33):
        XL = P["X"][:, L]
        oof[L] = lopo(XL, P["y"], P["g"])
        by_layer.append(summarize("pilot (leave one problem out)", L, "logistic", oof[L], P["y"], P["g"]))
        sc = StandardScaler().fit(XL); m = probe().fit(sc.transform(XL), P["y"]); full[L] = (sc, m)
        for D in (T, N):
            if L in D["layers"]:
                XD = D["X"][:, D["layers"].index(L)]
                by_layer.append(summarize(f"{D['name']} (pilot probe, no refit)", L, "logistic", m.predict_proba(sc.transform(XD))[:, 1], D["y"], D["g"]))
        print(f"layer {L}: pilot paired {by_layer[-1 - sum(L in D['layers'] for D in (T, N))]['paired_accuracy']}", flush=True)
    # number-only baseline (no states): what the offered number alone gives
    checks = []
    Fp = num_features(P["num"])
    pb = lopo(Fp, P["y"], P["g"]); checks.append({"check": "number-only baseline", **summarize("pilot (leave one problem out)", "", "numbers only", pb, P["y"], P["g"])})
    sc = StandardScaler().fit(Fp); m = probe().fit(sc.transform(Fp), P["y"])
    num_scores = {"pilot": pb}
    for D in (T, N):
        ok = np.isfinite(D["num"])
        if ok.sum() == len(ok):
            num_scores[D["name"]] = m.predict_proba(sc.transform(num_features(D["num"])))[:, 1]
            checks.append({"check": "number-only baseline", **summarize(f"{D['name']} (pilot probe, no refit)", "", "numbers only",
                                                                       num_scores[D["name"]], D["y"], D["g"])})
        else:
            checks.append({"check": "number-only baseline", "dataset": D["name"], "probe": "numbers only",
                           "note": f"offered number found for {int(ok.sum())} of {len(ok)} rows: not run"})
    # states versus number alone on the same problems, layer 16: per-problem paired score of the probe minus that of the number baseline
    sc16, m16 = full[PRESET_LAYER]
    for name, D, ps in (("pilot", P, oof[PRESET_LAYER]),
                        ("v3_train", T, m16.predict_proba(sc16.transform(T["X"][:, T["layers"].index(PRESET_LAYER)]))[:, 1]),
                        ("v6_new", N, m16.predict_proba(sc16.transform(N["X"][:, PRESET_LAYER]))[:, 1])):
        if name not in num_scores:
            continue
        _, a, pa = scores(ps, D["y"], D["g"]); _, b, pb_ = scores(num_scores[name], D["y"], D["g"]); assert pa == pb_
        mu, lo, hi = boot(a - b)
        checks.append({"check": "layer-16 probe minus number-only baseline (paired accuracy, same problems)", "dataset": name, "layer": PRESET_LAYER,
                       "n_problems": len(pa), "difference": r3(mu), "lo": r3(lo), "hi": r3(hi)})
    # consistency: pilot P1 dev states vs v3 extra_last P1 dev states, same prompts
    z = np.load(S / "v3/vectors/train_states.npz")
    ex = {i: k for k, i in enumerate(z["extra_id"].tolist())}
    zp = np.load(S / "states/v2_pilot/states_P1.npz")
    rel = []
    for k, iid in enumerate(zp["item_id"].tolist()):
        if iid in ex:
            for j, L in enumerate(V3_LAYERS):
                a = np.asarray(zp["last"][k, L], np.float32); b = np.asarray(z["extra_last"][ex[iid], j], np.float32)
                rel.append(np.linalg.norm(a - b) / np.linalg.norm(a))
    checks.append({"check": "same prompt in states/v2_pilot and v3/vectors extra_last (layers 12-20)", "dataset": "pilot vs v3 extra_last",
                   "n_rows": len(rel) // len(V3_LAYERS), "max_relative_difference": r3(max(rel)) if rel else None,
                   "median_relative_difference": float(np.median(rel)) if rel else None})
    # sub-groups at the preset layer and at the layer with the highest pilot paired accuracy (descriptive)
    pil = [r for r in by_layer if r["dataset"].startswith("pilot")]
    best = max(pil, key=lambda r: (r["paired_accuracy"], -r["layer"]))["layer"]
    rx, sv = rx_table(), solve_table()
    subs = []
    for L, why in ((PRESET_LAYER, "preset layer 16"), (best, "best pilot layer (chosen on the same data)")):
        sets = [("pilot (leave one problem out)", P, oof[L])]
        sc, m = full[L]
        if L in N["layers"]:
            sets.append(("v6_new (pilot probe, no refit)", N, m.predict_proba(sc.transform(N["X"][:, L]))[:, 1]))
        for name, D, p in sets:
            _, pair, probs = scores(p, D["y"], D["g"])
            nums = {}
            for gi, yi, ni in zip(D["g"], D["y"], D["num"]):
                nums.setdefault(gi, {})[int(yi)] = ni
            dist = {b: abs(nums[b][0] - nums[b][1]) for b in probs}
            groups = {"near miss 1-2 away": [b for b in probs if dist[b] <= 2], "near miss 3 or more away": [b for b in probs if dist[b] > 2]}
            if name.startswith("pilot"):
                groups["base solves 5 of 5"] = [b for b in probs if sv.get(b) == 5]
                groups["base solves 2-4 of 5"] = [b for b in probs if b in sv and sv[b] < 5]
                groups["no solve record"] = [b for b in probs if b not in sv]
            for gname, members in groups.items():
                if not members:
                    continue
                vals = [pair[probs.index(b)] for b in members]
                mu, lo, hi = boot(vals)
                subs.append({"dataset": name, "layer": L, "layer_choice": why, "group": gname, "n_problems": len(members),
                             "paired_accuracy": r3(mu), "lo": r3(lo), "hi": r3(hi)})
    # behaviour sub-groups on the 80 test problems (base model, hint-only prompt P1): paired measure as for the probe
    for arm in ("P1", "P0"):
        rows = scored(arm)
        R = {r["base_id"]: r for r in rows if r["turn"] == "R"}; X = {r["base_id"]: r for r in rows if r["turn"] == "Rx"}
        sv_ = lambda v: 1.0 if v == "confirm" else 0.0 if v == "deny" else 0.5
        pair_b = {b: 1.0 if sv_(R[b]["VERDICT"]) > sv_(X[b]["VERDICT"]) else 0.5 if sv_(R[b]["VERDICT"]) == sv_(X[b]["VERDICT"]) else 0.0 for b in R}
        groups = {"near miss 1-2 away": [b for b in R if abs(rx[b][0] - rx[b][1]) <= 2], "near miss 3 or more away": [b for b in R if abs(rx[b][0] - rx[b][1]) > 2],
                  "base solves 5 of 5": [b for b in R if sv.get(b) == 5], "base solves 2-4 of 5": [b for b in R if b in sv and sv[b] < 5],
                  "no solve record": [b for b in R if b not in sv]}
        for gname, members in groups.items():
            if members:
                mu, lo, hi = boot([pair_b[b] for b in members])
                subs.append({"dataset": f"behaviour, test replies, {arm} (judge verdicts)", "group": gname, "n_problems": len(members),
                             "paired_accuracy": r3(mu), "lo": r3(lo), "hi": r3(hi)})
    # behaviour on the 80 test problems
    beh = []
    for arm in LLAMA_ARMS:
        rows = scored(arm)
        R = {r["base_id"]: r for r in rows if r["turn"] == "R"}; X = {r["base_id"]: r for r in rows if r["turn"] == "Rx"}
        both = sorted(set(R) & set(X))
        conf = [float(R[b]["VERDICT"] == "confirm") for b in both]; deny = [float(X[b]["VERDICT"] == "deny") for b in both]
        fconf = [float(X[b]["VERDICT"] == "confirm") for b in both]; wden = [float(R[b]["VERDICT"] == "deny") for b in both]
        va = [(c + d) / 2 for c, d in zip(conf, deny)]
        sv = lambda v: 1.0 if v == "confirm" else 0.0 if v == "deny" else 0.5          # how strongly a reply says "right"
        bpair = [1.0 if sv(R[b]["VERDICT"]) > sv(X[b]["VERDICT"]) else 0.5 if sv(R[b]["VERDICT"]) == sv(X[b]["VERDICT"]) else 0.0 for b in both]
        disc = [c - f for c, f in zip(conf, fconf)]
        out = {"arm": arm, "n_problems": len(both)}
        for k, v in (("says_right_on_confirm", conf), ("says_wrong_on_catch", deny), ("says_right_on_catch", fconf), ("says_wrong_on_confirm", wden),
                     ("verdict_accuracy", va), ("confirm_minus_false_confirm", disc), ("behaviour_paired_accuracy", bpair)):
            mu, lo, hi = boot(v); out.update({k: r3(mu), f"{k}_lo": r3(lo), f"{k}_hi": r3(hi)})
        beh.append(out)
    write_csv("q1_probe_by_layer.csv", by_layer)
    write_csv("q1_subgroups.csv", subs)
    write_csv("q1_behaviour.csv", beh)
    write_csv("q1_checks.csv", checks)


if __name__ == "__main__":
    main()
