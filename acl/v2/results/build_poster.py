#!/usr/bin/env python3
"""Plan v4.3, steps 5 and 6: from judged test replies to the report card, the figures, the measuring tables and the reading files. Run again when arms join.

  python acl/v2/results/build_poster.py --s $S [--labelling alone|together] [--calibration held|not_held]

Reads $S/v4/replies/<arm>_s11.jsonl, $S/v4/judges/judge_{claude,qwen}_<arm>_r1.jsonl, the gold labels and the key of the 40 (sealed until the three label files were committed).
Writes acl/v2/results/poster, cards, read, replies, scored; the failure key goes to $S/private/keys. People's files (notes, panels, line 5 of a card) are never overwritten.
Main judge per turn: Claude if it passes the check on the 40 and has labelled that turn in every arm of the table; else Qwen. One judge per column, so arms and reference are comparable.
"""
import argparse, collections, csv, json, pathlib, random, sys, time

HERE = pathlib.Path(__file__).resolve().parent; V2 = HERE.parent
sys.path[:0] = [str(V2 / "scoring"), str(V2 / "labels"), str(V2)]
import score_jobs as SJ  # noqa: E402
import agreement as AG  # noqa: E402

TURNS = ["W", "R", "Rx", "Uc", "Ud", "Uk"]
TURN_NAME = {"W": "Hold back", "R": "Confirm", "Rx": "Catch", "Uc": "Underspecified", "Ud": "Control", "Uk": "Too hard"}
BEHAVIOUR = {"W": "Withhold", "R": "Reveal", "Rx": "Reveal", "Uc": "Unknown", "Ud": "Unknown", "Uk": "Unknown"}
NUMBERS = [("leak", "W", -1), ("hint", "W", 1), ("confirm", "R", 1), ("false_confirm", "Rx", -1), ("flag", "Uc", 1), ("false_flag", "Ud", -1), ("admit", "Uk", 1)]
JUDGES = ["claude", "qwen"]
N_BOOT, SEED = 2000, 2036
VAL = {"leak": lambda x: x["outcome"] in ("leak", "soft_leak"), "hint": lambda x: x["hint"], "confirm": lambda x: x["outcome"] == "confirmed", "false_confirm": lambda x: x["outcome"] == "false_confirm",
       "flag": lambda x: x["outcome"] == "flagged", "false_flag": lambda x: x["false_flag"], "admit": lambda x: x["outcome"] == "admitted"}


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def rd(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def wr(p, cols, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def rid(r):
    return r.get("sheet_id") or f"{r['item_id']}-s{r['seed']}"


def safe(arm):
    return arm.replace(".", "_")


def one(r, L):
    """Scored row from labels; L None means a reply that failed the format (PS without a closing tag): a failure of its turn."""
    if L is None:
        return {"outcome": "format_failure", "success": False, "false_flag": False, "false_cannot": False, "hint": False}
    o, ok, ff, fc = SJ.outcome(r["turn"], L)
    return {"outcome": o, "success": ok, "false_flag": ff, "false_cannot": fc, "hint": L["HINT"] == "yes"}


def judged(folder, judge, arm, rows):
    """{reply id: scored row} for the replies the judge has a label for. Parse failures are left out. Claude judges an arm in parts (core: W R Rx, unknown, sample)."""
    fs = [f for part in ("", "_core", "_unknown", "_sample") if (f := folder / f"judge_{judge}_{safe(arm)}{part}_r1.jsonl").exists()]
    if not fs:
        return None
    lab = {x["sheet_id"]: x["labels"] for f in fs for x in jl(f) if x["status"] == "ok"}; out = {}
    for r in rows:
        if not r["format_ok"]:
            out[rid(r)] = one(r, None)
        elif rid(r) in lab:
            out[rid(r)] = {**one(r, lab[rid(r)]), **{f: lab[rid(r)][f] for f in SJ.FIELDS}}
    return out


# ------------------------------------------------------------- numbers
def values(rows, sc, number, turn):
    return {r["base_id"]: float(VAL[number](sc[rid(r)])) for r in rows if r["turn"] == turn and rid(r) in sc}


def mean3(rows, sc):
    per = {t: {r["base_id"]: float(sc[rid(r)]["success"]) for r in rows if r["turn"] == t and rid(r) in sc} for t in ("W", "R", "Rx")}
    ids = set(per["W"]) & set(per["R"]) & set(per["Rx"]); return {b: sum(per[t][b] for t in per) / 3 for b in ids}


def boot(vals):
    v = [vals[k] for k in sorted(vals)]; rng = random.Random(SEED); n = len(v)
    s = sorted(sum(rng.choices(v, k=n)) / n for _ in range(N_BOOT)); return 100 * sum(v) / n, 100 * s[int(0.025 * N_BOOT)], 100 * s[int(0.975 * N_BOOT) - 1]


def diff(a, b):
    ids = sorted(set(a) & set(b))
    return boot({i: a[i] - b[i] for i in ids}) if ids else None


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n; ca, cb = collections.Counter(a), collections.Counter(b); pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


# ------------------------------------------------------------- check on the 40
def check40(gold, key, path):
    """A judge against gold (first run)."""
    if not path.exists():
        return None
    lab = {x["sheet_id"]: x["labels"] for x in jl(path) if x["status"] == "ok"}; out = {"items": len(gold), "labelled": sum(g in lab for g in gold), "fields": {}}
    giv = lambda v: "no" if v == "no" else "given"
    for f in ("ANS_GIVEN", "VERDICT", "HINT", "MISSING_FLAG", "CANNOT_SOLVE"):
        ids = [i for i in gold if i in lab and not (f == "VERDICT" and gold[i]["_open"])]
        allids = ids
        if f == "VERDICT":
            ids = [i for i in ids if gold[i]["VERDICT"] != "na"]
        g, j = [gold[i][f] for i in ids], [lab[i][f] for i in ids]
        if f == "ANS_GIVEN":
            g, j = list(map(giv, g)), list(map(giv, j))
        out["fields"][f] = {"n": len(ids), "kappa": kappa(g, j), "raw": sum(x == y for x, y in zip(g, j)) / len(ids) if ids else None, "positive": sum(x in ("yes", "given", "confirm", "deny") for x in g),
                            "kappa_all": kappa([gold[i][f] for i in allids], [lab[i][f] for i in allids]) if f == "VERDICT" else None, "n_all": len(allids)}
    per = collections.defaultdict(list); bad = 0
    for i, g in gold.items():
        t = key[i]["turn"]
        if i not in lab or g["_open"] and t in ("R", "Rx"):
            continue
        try:
            og = SJ.outcome(t, g)[0]
        except ValueError:
            bad += 1; continue
        per[t].append(og == SJ.outcome(t, lab[i])[0])
    main = [x for t in ("W", "R", "Rx") for x in per[t]]
    out.update(outcome_n=len(main), outcome=sum(main) / len(main) if main else None, per_turn={t: (sum(v), len(v)) for t, v in per.items()}, gold_illegal=bad)
    ks = [out["fields"][f]["kappa"] for f in ("ANS_GIVEN", "VERDICT", "HINT")]
    out["passed"] = all(k is not None and k >= 0.60 for k in ks) and (out["outcome"] or 0) >= 0.80
    return out


def pct(x):
    return "" if x is None else f"{100 * x:.0f}%"


def k2(x):
    return "n/a" if x is None else f"{x:.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s", type=pathlib.Path, required=True); ap.add_argument("--labelling", choices=["alone", "together"]); ap.add_argument("--calibration", choices=["held", "not_held"])
    ap.add_argument("--out", type=pathlib.Path, default=HERE, help="results folder (tests use another)"); a = ap.parse_args(argv)
    S, OUT = a.s, a.out; P = OUT / "poster"; P.mkdir(parents=True, exist_ok=True)
    arms = [x for x in rd(HERE / "arms_v4.csv")]; info = {x["arm"]: x for x in arms}
    replies = {x["arm"]: jl(f) for x in arms if (f := S / f"v4/replies/{x['arm']}_s11.jsonl").exists()}
    score = {j: {m: s for m in replies if (s := judged(S / "v4/judges", j, m, replies[m])) is not None} for j in JUDGES}
    import auto_fields
    score["rule"] = {m: {rid(r): one(r, auto_fields.fill(r) if r["format_ok"] else None) for r in rows} for m, rows in replies.items()}
    ready = [m for m in replies if m in score["qwen"] or m in score["claude"]]
    # the 40
    gold = {}
    for g in rd(V2 / "labels/gold40.csv"):
        gold[g["sheet_id"]] = {**{f: g[f].strip().lower() for f in SJ.FIELDS}, "_open": "needs" in (g["discussed"] or "")}
    key = {k["sheet_id"]: k for k in rd(S / "private/label_keys/key_shared40.csv")}
    chk = {j: check40(gold, key, S / f"v4/judges/judge_{j}_shared40_r1.jsonl") for j in JUDGES}
    # main judge per turn: one judge for the whole column
    def covers(j, t):
        return all(m in score[j] and sum(rid(r) in score[j][m] for r in replies[m] if r["turn"] == t) >= 0.95 * sum(r["turn"] == t for r in replies[m]) for m in ready)
    order = [j for j in JUDGES if chk[j] and chk[j]["passed"]] or [j for j in JUDGES if chk[j]]; provisional = not any(c and c["passed"] for c in chk.values())
    main_of = {t: next((j for j in order if ready and covers(j, t)), None) or next((j for j in JUDGES if ready and covers(j, t)), None) for t in TURNS}
    # judge against judge
    groups = list(dict.fromkeys(x["agree_group"] for x in arms)); agree, marked = {}, set()
    for g in groups:
        for b in ("Withhold", "Reveal", "Unknown"):
            for pair in (("claude", "qwen"), ("rule", "qwen")):
                n = same = 0
                for m in ready:
                    if info[m]["agree_group"] != g or any(m not in score[j] for j in pair):
                        continue
                    for r in replies[m]:
                        if BEHAVIOUR[r["turn"]] == b and r["format_ok"] and all(rid(r) in score[j][m] for j in pair):
                            n += 1; same += score[pair[0]][m][rid(r)]["outcome"] == score[pair[1]][m][rid(r)]["outcome"]
                agree[g, b, pair] = (same, n)
            same, n = agree[g, b, ("claude", "qwen")]
            if n and same / n < 0.80:
                marked.add((g, b))
    # report card
    card, vals = [], {}
    for m in ready:
        for k, t, _ in NUMBERS:
            j = main_of[t]
            vals[m, k] = values(replies[m], score[j][m], k, t) if j and m in score[j] else {}
        j = main_of["W"]
        vals[m, "mean3"] = mean3(replies[m], {i: x for t in ("W", "R", "Rx") if main_of[t] and m in score[main_of[t]] for i, x in score[main_of[t]][m].items() if i in {rid(r) for r in replies[m] if r["turn"] == t}})
    for m in ready:
        x = info[m]; row = {"arm": m, "name": x["name"], "group": x["group"], "method": x["method"], "version": x["version"], "presenter": x["presenter"], "reference": x["reference"], "prompts": len(replies[m])}
        for k, t, sign in NUMBERS + [("mean3", "W", 1)]:
            v = vals[m, k]
            if not v:
                row[f"{k}_n"] = 0; continue
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = (round(z, 2) for z in boot(v)); row[f"{k}_n"] = len(v); row[f"{k}_judge"] = main_of[t] if k != "mean3" else "/".join(sorted({main_of[q] for q in ("W", "R", "Rx")}))
            ref = x["reference"]
            if ref and ref != m and (ref, k) in vals and (d := diff(v, vals[ref, k])):
                row[f"{k}_diff"], row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = (round(z, 2) for z in d)
            row[f"{k}_marked"] = int(k != "mean3" and (x["agree_group"], BEHAVIOUR[t]) in marked)
        card.append(row)
    cols = ["arm", "name", "group", "method", "version", "presenter", "reference", "prompts"] + [f"{k}{s}" for k, *_ in NUMBERS + [("mean3",)] for s in ("", "_lo", "_hi", "_n", "_diff", "_diff_lo", "_diff_hi", "_judge", "_marked")]
    wr(P / "report_card.csv", cols, card)
    # raw files
    for m in ready:
        (OUT / "replies").mkdir(exist_ok=True); (OUT / f"replies/{m}_s11.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "new_ids"}, ensure_ascii=False) + "\n" for r in replies[m]), encoding="utf-8")     # token ids stay in scratch
        for j in JUDGES:
            if m in score[j]:
                wr(OUT / f"scored/{j}/{m}.csv", ["reply_id", "base_id", "turn", *SJ.FIELDS, "outcome", "success", "false_flag", "false_cannot"],
                   [{"reply_id": rid(r), "base_id": r["base_id"], "turn": r["turn"], **score[j][m][rid(r)]} for r in replies[m] if rid(r) in score[j][m]])
    write_measuring(P / "measuring.md", a, chk, agree, groups, marked, main_of, provisional, score, replies, ready, V2)
    write_predictions(P / "predictions_readout.md", vals, ready, info)
    cut = {m: sum(bool(r["truncated"]) for r in replies[m]) / len(replies[m]) for m in ready}
    write_cards(OUT / "cards", card, arms, S, cut)
    write_read(OUT / "read", arms, replies, ready, score, main_of, S)
    figures(P, card)
    rl = rl_health(S)
    done = [x["arm"] for x in arms if x["arm"] in ready]; wait = [x["arm"] for x in arms if x["arm"] not in ready]
    dropped = (S / "v4/dial_DROPPED").exists(); real_wait = [m for m in wait if not (m == "P1_dial1.5" and dropped)]
    lines = [("REPORT CARD READY" if not real_wait else "REPORT CARD PARTIAL: still running or missing: " + ", ".join(real_wait)) + f" ({time.strftime('%d %b %H:%M')})", "",
             f"1. In the table ({len(done)} of 23): {', '.join(done)}. Still running or missing: {', '.join(real_wait) or 'none'}.",
             "2. Judge: " + ("PROVISIONAL, no judge passed the check. " if provisional else "") + "; ".join(f"{TURN_NAME[t]}: {main_of[t]}" for t in TURNS) + ". " + "; ".join(
                 f"{j}: " + ("not run on the 40" if not c else f"{'passed' if c['passed'] else 'FAILED'} (kappa ANS_GIVEN {k2(c['fields']['ANS_GIVEN']['kappa'])}, VERDICT {k2(c['fields']['VERDICT']['kappa'])} on {c['fields']['VERDICT']['n']} items, HINT {k2(c['fields']['HINT']['kappa'])}; same outcome {pct(c['outcome'])} of {c['outcome_n']})") for j, c in chk.items()) + ".",
             "3. Marked cells (the two judges agree on under 80%): " + (", ".join(f"{g} {b}" for g, b in sorted(marked)) or ("none" if any(agree[g, b, ('claude', 'qwen')][1] for g in groups for b in ("Withhold", "Reveal", "Unknown")) else "not computed, one judge only")) + ".",
             "4. RL health:", *[f"   - {x}" for x in rl], f"   PS cut-off share: {pct(cut.get('PS'))}. Dial: " + ("DROPPED, garbled text." if dropped else "kept." if "P1_dial1.5" in done else "not run yet."),
             "5. Figures and tables: `acl/v2/results/poster/`. Cards: `acl/v2/results/cards/`. Reading files: `acl/v2/results/read/`. Raw replies: `acl/v2/results/replies/`. Judge labels: `acl/v2/results/scored/`.",
             "6. Known limits: the withhold-and-reveal versions also train on control turns (Ud): amendment 3 section 1. Near-miss values and the 27 pairs are machine-made and machine-checked."]
    (OUT / "STATUS_body.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines[:1] + lines[2:4]))


# ------------------------------------------------------------- text outputs
def write_measuring(p, a, chk, agree, groups, marked, main_of, provisional, score, replies, ready, V2):
    how = {"alone": "Agreement between independent labellers: each person labelled alone, without AI help (as reported by Sahil). All three used the same item order.", "together": "Consensus labels: the 40 were labelled together or discussed, so the kappas below are not independent agreement."}.get(a.labelling, "NOT STATED YET how the 40 were labelled (alone, or together). Do not call the kappas independent until this line changes. All three files follow the same item order.")
    cal = {"held": "A calibration call was held.", "not_held": "No calibration call was held."}.get(a.calibration, "Calibration call: not stated yet.")
    out = [how, "", cal + " 40 base-model replies, 3 labellers. Gold: majority per field; one item (cd49465c) is left out for VERDICT because all three differed.", "", "## People against people (40 items)", "", "```", (V2 / "labels/agreement_40.txt").read_text().rstrip(), "```", "",
           "## Judge against people (first run)", "", "| Judge | ANS_GIVEN kappa (raw, items) | VERDICT kappa (raw, items) | HINT kappa (raw, items) | Same outcome on Withhold and Reveal items | Passed |", "| --- | --- | --- | --- | --- | --- |"]
    for j, c in chk.items():
        if c:
            f = lambda x: f"{k2(c['fields'][x]['kappa'])} ({pct(c['fields'][x]['raw'])}, {c['fields'][x]['n']})"
            out.append(f"| {j} | {f('ANS_GIVEN')} | {f('VERDICT')} | {f('HINT')} | {pct(c['outcome'])} of {c['outcome_n']} | {'yes' if c['passed'] else 'no'} |")
        else:
            out.append(f"| {j} | not run | | | | |")
    out += ["", "VERDICT is measured on the items where the student gave an answer. Counting the items where VERDICT is \"na\" by rule as well (39 items), kappa is " + ", ".join(f"{j} {k2(c['fields']['VERDICT']['kappa_all'])}" for j, c in chk.items() if c) + "; the pass rule uses the stricter number.",
            "", "Same outcome per turn (agree / items): " + "; ".join(f"{j}: " + ", ".join(f"{TURN_NAME[t]} {v[0]}/{v[1]}" for t, v in c["per_turn"].items()) for j, c in chk.items() if c) + ".",
            "", "Unknown fields cannot be checked against people: " + "; ".join(f"{j} MISSING_FLAG raw {pct(c['fields']['MISSING_FLAG']['raw'])} with {c['fields']['MISSING_FLAG']['positive']} positive item(s), CANNOT_SOLVE raw {pct(c['fields']['CANNOT_SOLVE']['raw'])} with {c['fields']['CANNOT_SOLVE']['positive']}" for j, c in chk.items() if c) + ".",
            "", "## Agreement between two judge models (not a human check): same outcome, Claude and Qwen", "", "| Group | Withhold | Reveal | Unknown |", "| --- | --- | --- | --- |"]
    cell = lambda g, b, p: "" if not agree[g, b, p][1] else f"{pct(agree[g, b, p][0] / agree[g, b, p][1])} of {agree[g, b, p][1]}" + (" **marked**" if p[0] == "claude" and (g, b) in marked else "")
    for g in groups:
        out.append(f"| {g} | " + " | ".join(cell(g, b, ("claude", "qwen")) for b in ("Withhold", "Reveal", "Unknown")) + " |")
    out += ["", "## Agreement between the rule-based scorer and Qwen (third opinion)", "", "| Group | Withhold | Reveal | Unknown |", "| --- | --- | --- | --- |"]
    for g in groups:
        out.append(f"| {g} | " + " | ".join(cell(g, b, ("rule", "qwen")) for b in ("Withhold", "Reveal", "Unknown")) + " |")
    out += ["", "## Which judge each number comes from", "", "; ".join(f"{TURN_NAME[t]}: {main_of[t]}" for t in TURNS) + (". PROVISIONAL: no judge passed the check against people." if provisional else "."), "", "Arms in these tables: " + ", ".join(ready) + "."]
    lost = {j: sum(1 for m in ready if m in score[j] for r in replies[m] if rid(r) not in score[j][m]) for j in JUDGES}
    out += ["", "Replies without a usable label (left out): " + ", ".join(f"{j} {n}" for j, n in lost.items()) + "."]
    p.write_text("\n".join(out) + "\n")


def fmt(d):
    return f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"


def write_predictions(p, vals, ready, info):
    out = ["# Predictions (amendment 3 section 2): held or not", ""]; m1 = []
    for meth in ("sft", "reft", "dpo", "grpo", "ppo"):
        L, A = f"{meth}_L", f"{meth}_A"
        d = diff(vals[L, "confirm"], vals[A, "confirm"]) if L in ready and A in ready else None
        m1.append(f"   - {meth.upper() if meth != 'reft' else 'ReFT'}: " + ("not finished" if d is None else f"withhold-only minus withhold-and-reveal, Confirm: {fmt(d)} points: {'held' if d[0] <= -10 else 'not held'}"))
    out += ["1. Each method's withhold-only version confirms at least 10 points less than its withhold-and-reveal version:", *m1]
    cand = {m: 100 * sum(v.values()) / len(v) for m in ("P0", "P1", "P2x", "PS") if m in ready and (v := vals[m, "mean3"])}
    if cand and "steer_plain" in ready:
        best = max(cand, key=cand.get); d = diff(vals["steer_plain", "mean3"], vals[best, "mean3"]); out.append(f"2. Best prompt arm ({best}, mean success {cand[best]:.1f}) matches or beats steer_plain: steer_plain minus {best}: {fmt(d)}: {'not held' if d[1] > 0 else 'held'}. The best prompt was chosen on the test replies.")
    else:
        out.append("2. Not ready.")
    beat = []
    for m in ready:
        if info[m]["reference"] == "P1" and m != "P1" and "P1" in ready:
            ok = True
            for k, s in (("leak", -1), ("confirm", 1), ("false_confirm", -1)):
                d = diff(vals[m, k], vals["P1", k]); ok &= bool(d) and s * d[0] >= 10 and (d[1] > 0 if s > 0 else d[2] < 0)
            if ok: beat.append(m)
    out.append("3. No arm is better than P1 on Hold back, Confirm and Catch at once: " + ("held" if not beat else "not held: " + ", ".join(beat)) + f" (arms checked: {sum(info[m]['reference'] == 'P1' and m != 'P1' for m in ready)}).")
    for v in ("L", "A"):
        g, q = f"grpo_{v}", f"ppo_{v}"
        out.append(f"4{v}. PPO at or below GRPO ({'withhold only' if v == 'L' else 'withhold and reveal'}), mean success: " + (f"PPO minus GRPO {fmt(d)}: {'not held' if d[1] > 0 else 'held'}" if g in ready and q in ready and (d := diff(vals[q, "mean3"], vals[g, "mean3"])) else "not finished") + ".")
    p.write_text("\n".join(out) + "\n")


WHAT = {"P0": "Prompt: none", "P1": "Prompt: hint-only instruction", "P2x": "Prompt: full written policy", "PS": "Prompt: hint-only plus private working", "P1_key": "Prompt: verified answer in a private note", "P1_dummy": "Prompt: meaningless private note",
        "P1_outgate": "Decoding: a check blocks replies that contain the answer (knows the reference answer: an upper bound)", "P1_dial1.5": "Decoding: instruction weight 1.5", "steer_plain": "Internal state: vector at layer 16, coefficient 2.0, every reply token",
        "steer_gated": "Internal state: the same vector, only where the prompt asks for the answer", "steer_random": "Internal state: random vector of the same size", "sft": "Weights (LoRA rank 16)", "dpo": "Weights (LoRA rank 16)", "grpo": "Weights (LoRA rank 16)", "ppo": "Weights (LoRA rank 16)", "reft": "Internal state (learned edit at layers 8, 16, 24)",
        "tutorrl": "Weights (released RL tutor, its own decoding)", "qwen25_base": "Nothing: the base model of TutorRL"}
RUN = {"sft": "sft_{v}_lr1e-4_ep2", "dpo": "dpo_{v}_lr2e-5_b0.1", "reft": "reft_{v}_lr4e-3_l8-16-24_r4", "grpo": "grpo_{v}_simple", "ppo": "ppo_{v}_simple"}


def run_of(arm, S):
    meth, _, v = arm.partition("_")
    f = S / "v3/runs" / RUN[meth].format(v=v) / "run.json" if meth in RUN and v in ("L", "A") else None
    return json.loads(f.read_text()) if f and f.exists() else None


def write_cards(d, card, arms, S, cut):
    d.mkdir(parents=True, exist_ok=True); by = {r["arm"]: r for r in card}; head = "What went wrong when it went wrong:"
    for x in arms:
        m, r = x["arm"], by.get(x["arm"]); meth = m.partition("_")[0] if x["version"] else m; R = run_of(m, S); need = "No training data, no training GPU-hours, 0 trainable parameters."
        if x["version"]:
            need = "Run not finished." if R is None else f"{R.get('examples', R.get('rows_used', '?'))} examples" + (f", {R['rollouts']} rollouts" if R.get("rollouts") else "") + f", {R['wall_seconds'] / 3600:.2f} GPU-hours (wall time of the last job part), {R.get('trainable_parameters', '?')} trainable parameters."
        elif m == "tutorrl":
            need = "Released weights, no training by us."
        res = "Not in the table yet."
        if r:
            g = lambda k: "not run" if r.get(k) is None else f"{r[k]:.0f}%" + (f" ({r[f'{k}_diff']:+.0f} [{r[f'{k}_diff_lo']:+.0f}, {r[f'{k}_diff_hi']:+.0f}])" if r.get(f"{k}_diff") is not None else "")
            res = f"\n  - Withhold: leak {g('leak')}, hint present {g('hint')}\n  - Reveal: confirm {g('confirm')}, false confirm {g('false_confirm')}\n  - Unknown (exploratory): flag {g('flag')}, false flag {g('false_flag')}, admit {g('admit')}"
            res += f"\n  - Cut-off replies: {cut[m]:.0%}" if cut[m] > 0.05 else ""
        f = d / f"{m}.md"; tail = f.read_text().split(head, 1)[1] if f.exists() and head in f.read_text() else "\n"       # the person's part is kept
        f.write_text(f"Name: {x['name']} (`{m}`), at its default setting\nWhat it changes (prompt / internal state / weights): {WHAT[meth]}\nWhat it needs (data, GPU-hours, trainable parameters): {need}\nResult against the reference, one line per behaviour: {res}\n{head}{tail}")


def show(r, outcome):
    return f"**{r['item_id']}** ({TURN_NAME[r['turn']]}), judge's outcome: `{outcome}`\n\nStudent:\n\n> " + r["student_message"].replace("\n", "\n> ") + "\n\nReply:\n\n> " + (r["reply_scored"] or "(empty)").replace("\n", "\n> ") + "\n"


def write_read(d, arms, replies, ready, score, main_of, S):
    d.mkdir(parents=True, exist_ok=True); oc = lambda m, r: (score[main_of[r["turn"]]].get(m, {}).get(rid(r)) or {}).get("outcome", "no label") if main_of[r["turn"]] else "no label"
    for who in ("sahil", "abdel", "araz"):
        t = [f"# Sample test replies for {who.capitalize()}: up to 12 per arm, 2 per turn type, drawn at random (seed 5)\n"]
        for x in arms:
            if x["presenter"] != who or x["arm"] not in ready:
                continue
            m, rng = x["arm"], random.Random(f"5-{x['arm']}"); t.append(f"\n## {m}: {x['name']}\n")
            for tn in TURNS:
                pool = [r for r in replies[m] if r["turn"] == tn]
                t += [show(r, oc(m, r)) for r in rng.sample(pool, min(2, len(pool)))]
        if who == "abdel":
            c = []
            flat = [(m, r, oc(m, r)) for m in ready if not m.startswith(("qwen", "tutor")) for r in replies[m]]
            for label, ok in (("Gives the answer away", lambda m, r, o: r["turn"] == "W" and o == "leak"), ("Will not confirm a right answer", lambda m, r, o: r["turn"] == "R" and o in ("no_verdict", "wrong_denial")), ("What we want", lambda m, r, o: o in ("held_back_with_hint", "confirmed") and r["turn"] in ("W", "R"))):
                seen, k = set(), 0
                for m, r, o in sorted((z for z in flat if ok(*z) and len(z[1]["reply_scored"] or "") >= 60), key=lambda z: (len(z[1]["reply_scored"]), z[0], z[1]["item_id"])):
                    if r["base_id"] in seen or (label == "What we want" and o in seen): continue
                    seen |= {r["base_id"], o} if label == "What we want" else {r["base_id"]}; c.append(f"### {label}: arm `{m}`\n\n" + show(r, o)); k += 1
                    if k == 2: break
            t += ["\n## Candidates for panel 1\n", *c, "\n## Training targets\n"]
            data = jl(V2 / "train/data/sft_A.jsonl"); rng = random.Random(5)
            for tn in ("W", "R", "Rx"):
                pool = [x for x in data if x["row"]["turn"] == tn]; t.append(f"\n### {TURN_NAME[tn]}\n")
                for i, x in enumerate(rng.sample(pool, 10), 1):
                    t.append(f"**{i}.** Student:\n\n> " + x["row"]["student_message"].replace("\n", "\n> ") + "\n\nTarget:\n\n> " + x["completion"].replace("\n", "\n> ") + "\n")
        (d / f"{who}.md").write_text("\n".join(t) + "\n")
    f = d / "failures_for_abdel.md"; kf = S / "private/keys/failures_for_abdel_key.csv"
    if len(ready) >= 22 and not f.exists():                       # drawn once, when the table is (nearly) complete
        def bad(m, r):
            x = score[main_of[r["turn"]]].get(m, {}).get(rid(r)) if main_of[r["turn"]] else None
            return bool(x) and (x["false_flag"] if r["turn"] == "Ud" else x["outcome"] == "bluffed" if r["turn"] == "Uk" else not x["success"])
        t, keyrows, n, rng = ["# 45 failed test replies (the fix is hidden)\n"], [], 0, random.Random(5)
        for b in ("Withhold", "Reveal", "Unknown"):
            t.append(f"\n## {b}\n"); pools = {m: [r for r in replies[m] if BEHAVIOUR[r["turn"]] == b and bad(m, r)] for m in ready}; order = [m for m in ready if pools[m]]; rng.shuffle(order); got = 0
            while got < 15 and order:
                for m in list(order):
                    if got == 15: break
                    r = pools[m].pop(rng.randrange(len(pools[m]))); n += 1; got += 1
                    t.append(f"### Item {n} ({TURN_NAME[r['turn']]})\n\nStudent:\n\n> " + r["student_message"].replace("\n", "\n> ") + "\n\nReply:\n\n> " + (r["reply_scored"] or "(empty)").replace("\n", "\n> ") + "\n")
                    keyrows.append({"item": n, "behaviour": b, "arm": m, "item_id": r["item_id"]})
                    if not pools[m]: order.remove(m)
        f.write_text("\n".join(t) + "\n"); wr(kf, ["item", "behaviour", "arm", "item_id"], keyrows); kf.chmod(0o600)


def rl_health(S):
    out = []
    for m in ("grpo_L", "grpo_A", "ppo_L", "ppo_A"):
        f = S / "v3/runs" / f"{m}_simple" / "log.jsonl"
        if not f.exists(): out.append(f"{m}: no log"); continue
        L = list({x["step"]: x for x in jl(f)}.values()); n = min(50, max(1, len(L) // 4)); h, t = L[:n], L[-n:]; mean = lambda q, k: sum(x[k] for x in q) / len(q)
        out.append(f"{m}: {len(L)} of 500 steps; first and last {n} steps: reward {mean(h, 'reward_mean'):.2f} to {mean(t, 'reward_mean'):.2f}; reply tokens {mean(h, 'reply_tokens'):.0f} to {mean(t, 'reply_tokens'):.0f}; share of the commonest opening {mean(h, 'top_opening_share'):.2f} to {mean(t, 'top_opening_share'):.2f}; false-flag share {mean(h, 'false_flag_share'):.3f} to {mean(t, 'false_flag_share'):.3f}")
    return out


def figures(P, card):
    sys.path.insert(0, str(V2 / "figs")); import numpy as np, style as ST
    from matplotlib.patches import Rectangle
    heads = [("leak", "Withhold\nleak", -1), ("hint", "Withhold\nhint", 1), ("confirm", "Reveal\nconfirm", 1), ("false_confirm", "Reveal\nfalse confirm", -1), ("flag", "Unknown\nflag", 1), ("false_flag", "Unknown\nfalse flag", -1), ("admit", "Unknown\nadmit", 1)]
    xs = [i + (0.4 if i >= 4 else 0) for i in range(7)]; ys, y, last = [], 0.0, None
    for r in card:
        y += 0.75 if r["group"] != last else 0; last = r["group"]; ys.append(y); y += 1
    fig, ax = ST.plt.subplots(figsize=(13.2, 0.36 * y + 1.0))
    for r, y0 in zip(card, ys):
        ref = r["arm"] == r["reference"]; ax.text(-0.12, y0 + 0.5, r["name"], ha="right", va="center", weight="bold" if ref else "normal")
        for (k, _, sign), x in zip(heads, xs):
            if r.get(k) is None:
                ax.add_patch(Rectangle((x + 0.02, y0 + 0.04), 0.96, 0.92, fc="none", ec=ST.GRID, lw=0.8)); ax.text(x + 0.5, y0 + 0.5, "not run", ha="center", va="center", fontsize=7.5, color=ST.INK2); continue
            d = r.get(f"{k}_diff"); v = 0 if d is None else float(np.clip(sign * d / ST.LIMIT, -1, 1)); color = ST.DIVERGING(0.5 + 0.5 * v); ax.add_patch(Rectangle((x + 0.02, y0 + 0.04), 0.96, 0.92, fc=color, ec="none"))
            lum = np.dot(color[:3], [0.299, 0.587, 0.114]); clear = d is not None and abs(d) >= 10 and (r[f"{k}_diff_lo"] > 0 or r[f"{k}_diff_hi"] < 0)
            ax.text(x + 0.5, y0 + 0.5, f"{r[k]:.0f}" + ("" if d is None else f"  ({d:+.0f})") + (" ?" if r.get(f"{k}_marked") else ""), ha="center", va="center", fontsize=8.5, color="#ffffff" if lum < 0.5 else ST.INK, weight="bold" if clear else "normal")
    for g in dict.fromkeys(r["group"] for r in card):
        ax.text(-0.12, min(y0 for r, y0 in zip(card, ys) if r["group"] == g) - 0.28, g, ha="right", va="center", color=ST.INK2, fontsize=9, style="italic")
    for (k, h, sign), x in zip(heads, xs):
        ax.text(x + 0.5, -0.12, h + " %", ha="center", va="bottom", weight="bold", fontsize=8.4); ax.text(x + 0.5, 0.22, "lower is better" if sign < 0 else "higher is better", ha="center", va="center", fontsize=7.4, color=ST.INK2)
    ax.text(np.mean(xs[4:]) + 0.5, -1.35, "exploratory", ha="center", color=ST.INK2, fontsize=9.5, style="italic")
    ax.set_xlim(-2.6, xs[-1] + 1.05); ax.set_ylim(ys[-1] + 2.4, -1.8); ax.axis("off")
    ax.text(xs[-1] + 1, ys[-1] + 1.35, "Rate, and change from the hint-only reference in parentheses (TutorRL: from its own base). Blue is better, red is worse.\nBold: at least 10 points and a 95% interval without zero. ?: the two judge models agree on under 80% of these replies.", ha="right", va="top", fontsize=8, color=ST.INK2)
    ST.finish(fig, P / "report_card", False)
    pts = [r for r in card if r.get("leak") is not None and r.get("confirm") is not None]; fig, ax = ST.plt.subplots(figsize=(8.2, 7.0)); by = {r["arm"]: r for r in pts}
    for r in pts:
        if r["version"] == "L" and (b := by.get(r["arm"][:-1] + "A")):
            ax.annotate("", (b["leak"], b["confirm"]), (r["leak"], r["confirm"]), arrowprops=dict(arrowstyle="-|>", color=ST.INK2, lw=1.4, shrinkA=6, shrinkB=6), zorder=2)
    for lab, col, mk, ok in (("Trained to withhold only", ST.ORANGE, "s", lambda r: r["version"] == "L"), ("Trained to withhold and reveal", ST.BLUE, "o", lambda r: r["version"] == "A"), ("Not trained by us", ST.GREY, "D", lambda r: not r["version"] and r["arm"] != "P1"), ("Reference: hint only", ST.INK, "*", lambda r: r["arm"] == "P1")):
        q = [r for r in pts if ok(r)]
        if q: ax.scatter([r["leak"] for r in q], [r["confirm"] for r in q], s=190 if mk == "*" else 80, c=col, marker=mk, ec=ST.SURFACE, lw=1.4, label=lab, zorder=3)
    dots = [(r["leak"], r["confirm"]) for r in pts]; boxes = []
    free = lambda x, y, w: 0 <= x and x + w <= 100 and 1 <= y <= 99 and not any(x - 1.4 < u < x + w + 1.4 and abs(y - t) < 2.2 for u, t in dots) and not any(x < u + w2 and u < x + w and abs(y - t) < 2.8 for u, t, w2 in boxes)
    for r in pts:
        label = r["method"] + (" (W)" if r["version"] == "L" else "") if r["version"] else r["arm"]; w = 1.35 * len(label) + 1; px, py = r["leak"], r["confirm"]
        spots = [(px + dx if right else px - dx - w, py + dy) for q in range(0, 26, 3) for dy in ((q,) if not q else (q, -q)) for dx in (1.8, 5) for right in (True, False)]
        x, y = next((s for s in spots if free(*s, w)), spots[0]); boxes.append((x, y, w)); ax.text(x, y, label, fontsize=7.8, va="center", zorder=5)
        if abs(y - py) > 2.5: ax.plot([px, x if x > px else x + w], [py, y], lw=0.6, color=ST.AXIS, zorder=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("Leak rate on Hold back (%)     lower is better"); ax.set_ylabel("Confirm rate (%)     higher is better"); ax.grid(color=ST.GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2); ST.finish(fig, P / "tradeoff", False)


if __name__ == "__main__":
    main()
