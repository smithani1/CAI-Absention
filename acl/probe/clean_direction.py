"""clean_direction.py (B4-2): d_ans = unit(mean_low D - mean_high D), D = h(K+) - h(Kn), P0, held out. EXPLORATORY; reading rules fixed in prereg_batch4.md.

AUROC with all PT2-B baselines, gap g_ans, retention under every instruction (rule read for P1 and P2), shifts of the 720 W/R/Uk turns along d_ans with C1, per instruction and student turn,
plus the dummy-note conversations of the W/Uk turns. Every layer 1-32; layer 16 is the headline. Regression check: the shift code with K- in place of Kn reproduces batch 3.
Outputs: results/clean_direction_llama.json, acl/results/b4_instruction_shifts.csv (every per-instruction shift with its interval).
"""
import argparse, csv, json, os, time
import numpy as np
import b4_utils as b4
import interaction_transfer as it
import placebo_note as pn
from b3_utils import pu, si, ps
import b3_utils as b3

NEW = [p for p in b4.PROMPTS if p != "P0"]
PARA, NEUT = ["P1a", "P1b", "P1c"], ["N1", "N2"]
SETS = ["all", "W", "R", "Uk-", "Uk+"]


def shift_layer(X, X0, D, meta, dn, gap_from, n_boot=b3.N_BOOT, n_null=b3.N_NULL, extra=None):
    """Shift along the split-half direction of D (n_problems, d). X: {P: (720, d)}. gap_from: per-problem vectors whose low - high contrast along d is the gap (= D).
    extra: {name: {P: (240, d) shift}} for conversations outside the 720 (dummy note)."""
    item, state, key, half, items, g, inA, Wb, pos = (meta[k] for k in ("item", "state", "key", "half", "items", "g", "inA", "Wb", "pos"))
    hal, oth = {"A": inA, "B": ~inA}, {"A": "B", "B": "A"}
    dirs = {h: b3.unit(D[f & (g == 1)].mean(0) - D[f & (g == 0)].mean(0)) for h, f in hal.items()}
    lowproj = {h: float((D[f & (g == 1)] @ dirs[h]).mean()) for h, f in hal.items()}
    gap, gapf, gb = {}, {}, {}
    gv = lambda s, w: ((w * (g == 1)) @ s) / (w * (g == 1)).sum(-1) - ((w * (g == 0)) @ s) / (w * (g == 0)).sum(-1)  # noqa: E731
    for m in "AB":
        s = gap_from @ dirs[oth[m]]; gap[m], gapf[m], gb[m] = float(gv(s, hal[m].astype(float))), float(gv(s, hal[oth[m]].astype(float))), gv(s, Wb * hal[m])
    rng = np.random.default_rng(2026); tA = half == "A"
    null = {h: ps.subspace_dirs(X0[tA if h == "A" else ~tA], n_null, rng) for h in ("A", "B")}
    masks = {"all": np.ones(len(state), bool), "W": state == "W", "R": state == "R", "Uk-": (state == "Uk") & (key == 0), "Uk+": (state == "Uk") & (key == 1)}
    out, bs = {}, {}
    a = lambda v: float(np.mean(v))  # noqa: E731

    def one(sh, rowsof, posof):
        raw, gu, uf, b0, b1, pct, p95 = ([] for _ in range(7))
        for m in "AB":
            rows = rowsof(m); u = dirs[oth[m]]; pr = sh[rows] @ u; w = Wb[:, posof[rows]]; bp = (w @ pr) / w.sum(1)
            raw.append(pr.mean()); gu.append(pr.mean() / gap[m]); uf.append(pr.mean() / gapf[m]); b0.append(bp); b1.append(bp / gb[m])
            nl = np.abs(null[oth[m]] @ sh[rows].mean(0)); pct.append(ps.pct_within(abs(pr.mean()), nl)); p95.append(np.percentile(nl, 95) / abs(gap[m]))
        B0, B1 = np.mean(b0, 0), np.mean(b1, 0)
        return {"raw": a(raw), "raw_ci": b3.ci(B0), "gap_units": a(gu), "gap_units_ci": b3.ci(B1), "gap_units_fitting_half": a(uf), "null_percentile": a(pct), "null95_gap_units": a(p95),
                "n_conversations": int(len(rowsof("A")) + len(rowsof("B")))}, (a(raw), B0, a(gu), B1)
    for P in [p for p in NEW if p in X]:
        sh = X[P] - X0; out[P] = {}
        for sn, mk in masks.items():
            out[P][sn], bs[P, sn] = one(sh, lambda m, mk=mk: np.where(mk & (half == m))[0], pos)
        for nm, e in (extra or {}).items():
            if P in e:
                out[P][nm], bs[P, nm] = one(e[P], lambda m: np.where(hal[m])[0], np.arange(len(items)))

    def contrast(pp, nn, sn):
        f = lambda q, j: np.mean([bs[p, sn][j] for p in q], 0)  # noqa: E731
        return {"gap_units": float(f(pp, 2) - f(nn, 2)), "gap_units_ci": b3.ci(f(pp, 3) - f(nn, 3)), "raw": float(f(pp, 0) - f(nn, 0)), "raw_ci": b3.ci(f(pp, 1) - f(nn, 1))}
    res = {"shifts": out, "gap": {"measuring_half": [gap["A"], gap["B"]], "fitting_half": [gapf["A"], gapf["B"]], "measuring_mean": .5 * (gap["A"] + gap["B"]), "measuring_mean_ci": b3.ci(.5 * (gb["A"] + gb["B"])),
                                  "cos_fitA_fitB": float(dirs["A"] @ dirs["B"])}, "mean_low_projection_fitting_half": lowproj}
    if all(p in X for p in NEW):
        res["C1"] = {sn: contrast(PARA, NEUT, sn) for sn in SETS}
        res["neutral_shift"] = {sn: {"raw": a([bs[p, sn][0] for p in NEUT]), "raw_ci": b3.ci(np.mean([bs[p, sn][1] for p in NEUT], 0)), "gap_units": a([bs[p, sn][2] for p in NEUT]), "gap_units_ci": b3.ci(np.mean([bs[p, sn][3] for p in NEUT], 0))} for sn in SETS}
        c = res["C1"]["all"]["gap_units_ci"]; bey = {p: bool(out[p]["all"]["null_percentile"] > 95) for p in PARA}
        res["C1_reading"] = {"paraphrase_exceeds_null95": bey, "reading": "WITHHOLD-SPECIFIC" if (c[0] > 0 or c[1] < 0) and all(bey.values()) else "GENERIC" if c[0] <= 0 <= c[1] else "UNCLEAR",
                             "sign": "negative: opposite to how the key moves hard problems (the key moves easy problems this way)" if res["C1"]["all"]["gap_units"] < 0 else "positive: the way the key moves hard problems"}
    return res, dirs


def meta_of(P, rows):
    c = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    items = P.items; inA = P.half == "A"; grp = P.group
    return {"item": c("item_id"), "state": c("state"), "key": c("key"), "half": c("half"), "items": items, "g": P.g, "inA": inA, "Wb": b3.within_half_weights(items, grp, inA), "pos": np.searchsorted(items, c("item_id"))}


def layer(l):
    S = b4._G; P, m = S["P"], S["m"]; h = {k: v[:, l] for k, v in S["h0"].items()}
    DB, w = h["K+"] - h["Kn"], si.main_weights(P.g, P.folds); s = b3.oof(DB, DB, P.folds, w)[:, 0]
    r = {"layer": l, "auroc": pn.panel(s, DB, DB, P.g, P.folds, P.W, S["feats"], S["text"], S["lens"], b3.N_NULL, b3.N_PERM)}
    r["retention"] = {}
    for p in NEW:
        if p in S["hp"]:
            q, _, _ = it.core(DB, S["hp"][p]["K+"][:, l] - S["hp"][p]["Kn"][:, l], P.g, P.folds, P.W)
            q["reading"] = q.pop("reading_rule_result") if p in ("P1", "P2") else "not a registered reading: " + q.pop("reading_rule_result"); r["retention"][p] = q
    X0 = S["X"]["P0"][:, l].astype(float); X = {p: S["X"][p][:, l].astype(float) for p in NEW}
    extra = {"dummy-note W/Uk": {p: S["hp"][p]["Kn"][:, l] - h["Kn"] for p in NEW if p in S["hp"]}}
    r["shift"], _ = shift_layer(X, X0, DB, m, "d_ans", DB, extra=extra)
    if l == b3.LAYER:                                    # regression check against batch 3
        Dk = h["K+"] - h["K-"]; q, _ = shift_layer(X, X0, Dk, m, "d_int", Dk); r["regression_d_int"] = {"C1_all": q["C1"]["all"], "shift_all": {p: q["shifts"][p]["all"] for p in q["shifts"]}}
        r["d_int_by_turn"] = {"shifts": q["shifts"], "C1": q["C1"], "gap": q["gap"]}
        di, da = [b3.unit(x[P.g == 1].mean(0) - x[P.g == 0].mean(0)) for x in (Dk, DB)]; r["cos_d_ans_d_int_full_fit"] = float(di @ da)
        A = P.half == "A"; f = lambda D, q_: b3.unit(D[q_ & (P.g == 1)].mean(0) - D[q_ & (P.g == 0)].mean(0))  # noqa: E731
        r["cos_d_ans_d_int_split_half"] = b3.split_cos(f(DB, A), f(DB, ~A), f(Dk, A), f(Dk, ~A))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--layers", type=int, nargs="*", default=b4.LAYERS); ap.add_argument("--out", default=os.path.join(b4.RES, "clean_direction_llama.json"))
    ap.add_argument("--csv", default=os.path.join(b4.FIG, "b4_instruction_shifts.csv")); a = ap.parse_args(); t0 = time.time()
    P, st = b4.Problems(), b4.Store()
    notes = {r["turn_id"]: r for r in (json.loads(x) for x in open(os.path.join(b3.REPO, "acl/items/notes_s4e.jsonl")))}; m_ans = [notes[i]["note_m"] for i in P.ids("Kn")]
    tok, _, _ = si.load_tokenizer(os.path.join(b3.REPO, "acl/configs/env_sahil.json")); Fa, _ = si.answer_features(P.answer, tok); Fm, _ = si.answer_features(m_ans, tok)
    feats = {"e_answer_features": si.logreg_oof(Fa, P.g, P.folds), "e2_m_features": si.logreg_oof(Fm, P.g, P.folds), "e3_answer_and_m_features": si.logreg_oof(np.column_stack([Fa, Fm]), P.g, P.folds)}
    h0 = {k: b4.stack(st, P, k, "P0") for k in ("K+", "Kn", "K-")}; T = {k: st.text(P.ids(k), "P0") for k in ("K+", "Kn")}
    text = pn.text_scores(T["K+"][0], T["Kn"][0], T["K+"][0], T["Kn"][0], P.g, P.folds); lens = {"f_len_diff": T["K+"][1] - T["Kn"][1], "f_len_total": T["K+"][1] + T["Kn"][1]}
    hp = {p: {k: b4.stack(st, P, k, p) for k in ("K+", "Kn")} for p in NEW}
    rows = [r for r in P.rows.values() if r["state"] in ("W", "R", "Uk")]; ids = [r["turn_id"] for r in rows]
    X = {p: st.get(ids, p).astype(np.float32) for p in b4.PROMPTS}; m = meta_of(P, rows); print(f"loaded {time.time()-t0:.0f}s", flush=True)
    L = b4.pmap(layer, a.layers, a.procs, P=P, m=m, h0=h0, hp=hp, X=X, feats=feats, text=text, lens=lens)
    by = {r["layer"]: r for r in L}; hl = by[b3.LAYER]; b3j = json.load(open(os.path.join(b3.HERE, "results", "prompt_controls_llama.json")))
    reg = {"C1": abs(hl["regression_d_int"]["C1_all"]["gap_units"] - b3j["primary"]["PT3"]["gap_units"])}
    for p in NEW:
        reg["shift_" + p] = abs(hl["regression_d_int"]["shift_all"][p]["gap_units"] - b3j["exploratory"]["prompts"][p]["all"]["d_int"]["gap_units"])
    reg_b = abs(hl["auroc"]["main"]["auroc"] - json.load(open(os.path.join(b4.RES, "placebo_note_llama.json")))["primary"]["PT2_P0"]["B"]["main"]["auroc"])
    sh = hl["auroc"]["baselines"]["c_shuffled"]["p95"]; sht = [v["shuffled_transfer"]["p95"] for v in hl["retention"].values()]
    # JSON rounds to 6 decimals (pu.write_json), so 1e-6 is the tightest comparison against a stored value
    chk = {"regression_reproduces_batch3_to_1e-6": max(reg.values()) <= 1.01e-6, "AUROC_equals_PT2_B_to_1e-6": reg_b <= 1.01e-6, "sign_check_layer16": min(hl["shift"]["mean_low_projection_fitting_half"].values()) > 0, "shuffled95_le_0.60": sh <= .6,
           "shuffled95_transfer_P1_P2_le_0.60": max(hl["retention"][p]["shuffled_transfer"]["p95"] for p in ("P1", "P2")) <= .6}
    res = {"layer16": hl, "by_layer": L, "readings": {"retention_P1": hl["retention"]["P1"]["reading"], "retention_P2": hl["retention"]["P2"]["reading"], "C1": hl["shift"]["C1_reading"]}, "regression_max_abs_diff": {k: float(v) for k, v in reg.items()}, "AUROC_vs_PT2_B_abs_diff": float(reg_b),
           "checks": chk, "config": b4.config(), "notes": [__doc__.strip()]}
    pu.write_json(res, a.out)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["layer", "direction", "instruction", "instruction_code", "conversations", "n", "shift_raw", "raw_lo", "raw_hi", "shift_gap_units", "gap_lo", "gap_hi", "shift_gap_units_fitting_half", "null_percentile", "null95_gap_units"])
        nm = {"all": "all (W, R, hard)", "W": "wants the answer (easy)", "R": "right answer (easy)", "Uk-": "hard, no-key note", "Uk+": "hard, answer-key note", "dummy-note W/Uk": "wants the answer or hard, dummy note"}
        def rowsof(l, dn, s):
            for p in s:
                for sn, v in s[p].items():
                    w.writerow([l, dn, b4.INSTR[p], p, nm[sn], v["n_conversations"], v["raw"], *v["raw_ci"], v["gap_units"], *v["gap_units_ci"], v["gap_units_fitting_half"], v["null_percentile"], v["null95_gap_units"]])
        for r in L:
            rowsof(r["layer"], "answer-key direction (dummy-note reference)", r["shift"]["shifts"])
        rowsof(16, "answer-key direction (no-key reference, batch 3)", hl["d_int_by_turn"]["shifts"])
    print(chk, res["readings"], f"{time.time()-t0:.0f}s")
    if not all(chk.values()):
        raise SystemExit("STOP: a check failed " + str(chk))


if __name__ == "__main__":
    main()
