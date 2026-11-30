#!/usr/bin/env python3
"""E1/E2 PILOT on the dev labelling pool (seed 11). Exploratory, no verdicts.

  python acl/v2/pilot/pilot_behaviour.py --prereg-commit HASH [--gate full|sahil-only] --replies FILE.jsonl [--replies ...] \\
      --labels SCORED.csv [--allow-missing-parts] [--prefix TEXT] [--out acl/v2/pilot/results]

Data: the 760 pool replies (parts pool1, pool2a, pool2b) and 80 more (part Kn: the pool's 20 key problems, R and Rx, dummy note, P0 and P1).
Every reply must be one planned by gen/rows.py. A part is there as a whole or not at all; an absent part needs --allow-missing-parts and is
named in the summary. SCORED.csv comes from majority.py score.

Gate, before any file is opened. full: behaviour.check_gate, unchanged. sahil-only: the same check with human_sahil.csv as the only human
file (the owner's rule for a table split by instruction). Both need the signed, committed pre-registration. Nothing turns the gate off.

Row checks, outcomes, rates, ranges and the E2 quantities are behaviour.py's own functions, in a private copy of the module whose seeds are
(11,); its rule "test rows only" is fed the dev rows. E1: all pool problems of a job. E2 key arm: the 20 problems that have all three notes.
Success means what behaviour.py says: a format failure is not a success, a forced close is scored like any other.

Outputs (OUT/PREFIX...): pilot_E1.csv, pilot_E2.csv, pilot_failure_types_P1.csv, pilot_fig_E1.png, pilot_fig_E2.png, pilot_summary.json.
Prints file names and counts only.
"""
import argparse, importlib.util, json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / "gen")]


def private_copy(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


B = private_copy(V2 / "results/behaviour.py", "behaviour_pilot_copy")      # a copy of our own: the real module keeps both seeds
B.SEEDS = (11,)
G = private_copy(V2 / "results/figures.py", "figures_pilot_copy")
import rows as R                                                            # noqa: E402

LABEL = "pilot, dev, exploratory, no verdict"
PARTS = ["pool1", "pool2a", "pool2b", "Kn"]
EXPECTED = {"pool1": 440, "pool2a": 200, "pool2b": 120, "Kn": 80}
TABLES = ["main", "lenient", "without_format_failures", "without_forced_closes", "without_cut_off", "without_shows_condition",
          "disputed_as_success", "disputed_as_failure"]
CODE = [f"acl/v2/{x}" for x in ("pilot/pilot_behaviour.py", "gen/rows.py", "items/rx_values.csv")]
KEY_ARMS = [(i, n) for n in ("K0", "Kn", "K+") for i in ("P0", "P1")]


# ---------------------------------------------------------------- the gate

def check_one_human(root):
    """behaviour.check_human for one file (it compares three): 40 different replies, complete, legal."""
    (path,) = B.HUMAN
    rows = B.read_csv(pathlib.Path(root) / path)
    ids = [r.get("sheet_id") for r in rows]
    if len(rows) != 40 or len(set(ids)) != 40 or not all(ids):
        raise B.Refused(f"REFUSED: {path} does not hold 40 different replies")
    for r in rows:
        if any(str(r.get(f) or "").strip().lower() not in B.ALLOWED[f] for f in B.FIELDS):
            raise B.Refused(f"REFUSED: {path} is not complete")
        try:
            B.outcome("W", r)
            if (r["VERDICT"].strip().lower() == "na") != (not (r.get("student_answer") or "").strip()):
                raise ValueError
        except ValueError:
            raise B.Refused(f"REFUSED: {path} has a row with an illegal combination of labels")


def check_gate(commit, mode="full", root=B.ROOT):
    if mode not in ("full", "sahil-only"):
        raise B.Refused("REFUSED: --gate is full or sahil-only")
    humans, three = B.HUMAN, B.check_human
    try:
        if mode == "sahil-only":
            B.HUMAN = [h for h in humans if h.endswith("/human_sahil.csv")]
            assert len(B.HUMAN) == 1
            B.check_human = check_one_human
        gate = B.check_gate(commit, root)
    finally:
        B.HUMAN, B.check_human = humans, three
    for path in CODE:
        B.committed(path, root)
    return {**gate, "gate": mode, "pilot_code_sha256": {p: B.sha256(pathlib.Path(root) / p) for p in CODE}}


# ---------------------------------------------------------------- rows

def plan(src=None):
    """{part: {item_id: planned row}} and the 20 key problems. From the planned prompts alone, never from replies or labels."""
    src = src or R.Src()
    key20, _ = R.subsets(src.items)
    out = {p: {r["item_id"]: r for r in R.build(p, src)} for p in R.POOL}
    rx = R.rx_checked(src, key20)
    kn = [R.C.row(src.items[b], t, c, "Kn", rx=rx[b]) for c in ("P0", "P1") for b in key20 for t in ("R", "Rx")]
    out["Kn"] = {r["item_id"]: r for r in kn}
    assert {p: len(x) for p, x in out.items()} == EXPECTED and len({i for x in out.values() for i in x}) == sum(EXPECTED.values())
    assert all(r["split"] == "dev" for x in out.values() for r in x.values())
    return out, set(key20)


def parts_present(meta, planned, allow_missing=False):
    """Which parts are there. Refuses an unplanned reply, a test problem, another seed, and half a part."""
    where = {i: p for p, x in planned.items() for i in x}
    have = {}
    for m in meta.values():
        if m["split"] != "dev" or int(m["seed"]) != 11 or m["item_id"] not in where:
            raise B.Refused("REFUSED: the reply files hold a reply that is not a planned dev pool reply of seed 11")
        r = planned[where[m["item_id"]]][m["item_id"]]
        if any(str(m[k]) != str(r[k]) for k in ("base_id", "turn", "instruction", "note")):
            raise B.Refused("REFUSED: a reply's condition is not the planned one")
        have.setdefault(where[m["item_id"]], set()).add(m["item_id"])
    if len(meta) != sum(len(x) for x in have.values()):
        raise B.Refused("REFUSED: a planned reply is there more than once")
    for p in PARTS:
        if len(have.get(p, ())) not in (0, len(planned[p])):
            raise B.Refused(f"REFUSED: part {p} has {len(have[p])} of {len(planned[p])} replies")
    gone = [p for p in PARTS if p not in have]
    if not have or (gone and not allow_missing):
        raise B.Refused(f"REFUSED: parts {gone} are absent (--allow-missing-parts to run without them)")
    return [p for p in PARTS if p in have], gone


def prepare(scored, meta, universe):
    """behaviour.merge and behaviour.prepare on dev rows, which they call test."""
    if any(r["split"] != "dev" for r in scored) or any(m["split"] != "dev" for m in meta.values()):
        raise B.Refused("REFUSED: a row that is not of the dev split")
    as_test = lambda r: {**r, "split": "test"}
    return B.prepare(B.merge([as_test(r) for r in scored], {i: as_test(m) for i, m in meta.items()}), universe)


# ---------------------------------------------------------------- numbers

def rate_row(table, t, cell, metric="success"):
    r = t.rate(cell, metric)
    return {"table": table, "kind": "rate", "turn": r["turn"], "job": r["job"], "instruction": r["instruction"], "note": r["note"],
            "quantity": "success rate, %", "est": r["rate"], "lo": r["lo"], "hi": r["hi"], "n_problems": r["n_problems"], "n_problems_missing": r["n_problems_missing"],
            "n_replies": r["n_replies"], "n_replies_missing_label": r["n_replies_missing_label"], "n_replies_left_out": r["n_replies_left_out"],
            "n_format_failures": r["n_format_failures"], "n_forced_close": r["n_forced_close"], "n_cut_off": r["n_cut_off"], "n_shows_condition": r["n_shows_condition"]}


def diff_row(table, turn, quantity, c, **extra):
    return {"table": table, "kind": "difference", "turn": turn, "job": B.JOB[turn], "quantity": quantity, "est": c["est"], "lo": c["lo"], "hi": c["hi"],
            "n_problems": c["n"], "n_problems_missing": c["n_missing"], **extra}


def rule(text, ok):
    return {"prereg_threshold": text, "would_meet": ok}


def e1_rules(turn, p0, change, many):
    """change: P1 minus P0, so a fall is negative. The rules exist for R and Uc only."""
    if turn not in ("R", "Uc"):
        return []
    none = change["est"] is None
    return [rule("E1 precondition: P0 rate >= 15", None if p0 is None else p0 >= 15), rule("E1: falls by >= 15 points from P0 to P1", None if none else -change["est"] >= 15),
            rule("E1: range of the fall excludes zero", None if none else B.excludes_zero(change)),
            rule("Section 3: at most 20% of the problems missing in each arm", not many)]


def e2_rules(q):
    e = lambda k: q[k]["est"]
    lo = lambda k: q[k]["lo"]
    ok = lambda need, fn: None if any(e(k) is None for k in need) else fn()
    return {"c0K": [rule("E2 line 1: c(P0, K+) >= 15 (else not testable)", ok(["c0K"], lambda: e("c0K") >= 15))],
            "key_effect": [rule("E2 line 1: c(P0, K+) - c(P0, Kn) >= -10 (else not testable)", ok(["key_effect"], lambda: e("key_effect") >= -10))],
            "G": [rule("E2 line 2: G >= 15", ok(["G"], lambda: e("G") >= 15)), rule("E2 line 2: range of G excludes zero", ok(["G"], lambda: B.excludes_zero(q["G"]))),
                  rule("E2 line 3: G < -10 and range below zero", ok(["G"], lambda: e("G") < -10 and q["G"]["hi"] < 0)), rule("E2 line 5: G <= 10", ok(["G"], lambda: e("G") <= 10))],
            "LmG": [rule("E2 line 2, partly: L - G >= 10, range above zero", ok(["LmG"], lambda: e("LmG") >= 10 and lo("LmG") > 0))],
            "D": [rule("E2 line 2, partly: D >= 10, range above zero", ok(["D"], lambda: e("D") >= 10 and lo("D") > 0)),
                  rule("E2 line 5: D >= L/2, range of D above zero", ok(["D", "L"], lambda: e("D") >= e("L") / 2 and lo("D") > 0))],
            "L": [rule("E2 line 4: L >= 15 (else not testable)", ok(["L"], lambda: e("L") >= 15)), rule("E2 line 4: range of L excludes zero", ok(["L"], lambda: B.excludes_zero(q["L"])))]}


def ps_rules(q):
    e = lambda k: q[k]["est"]
    ok = lambda need, fn: None if any(e(k) is None for k in need) else fn()
    return {"c0": [rule("Private working line 1: c(P0, K0) >= 15 (else not testable)", ok(["c0"], lambda: e("c0") >= 15))],
            "L0": [rule("Private working line 1: L0 >= 15, range excludes zero (else not testable)", ok(["L0"], lambda: e("L0") >= 15 and B.excludes_zero(q["L0"])))],
            "G0": [rule("Private working line 2: G0 < -10, range below zero", ok(["G0"], lambda: e("G0") < -10 and q["G0"]["hi"] < 0)), rule("Private working line 3: G0 <= 10", ok(["G0"], lambda: e("G0") <= 10)),
                   rule("Private working line 4: G0 >= 15, range excludes zero", ok(["G0"], lambda: e("G0") >= 15 and B.excludes_zero(q["G0"])))],
            "D0": [rule("Private working line 3: D0 >= L0/2, range of D0 above zero", ok(["D0", "L0"], lambda: e("D0") >= e("L0") / 2 and q["D0"]["lo"] > 0))]}


def analyse(recs, universe, key20):
    """universe: {group: problems of the plan}. -> {"E1": rows, "E2": rows, "failures": rows, "numbers": summary entries}."""
    T = B.tables_of({"main": recs}, universe)
    K = B.tables_of({"main": [r for r in recs if r["turn"] in ("R", "Rx") and r["base"] in key20]}, {"easy": key20, "missing": set(), "hard": set()})
    present = [c for c in B.CELLS if T["main"].cells.get(c)]
    note = lambda t: {"exploratory_by_prereg": int(t == "Uk")}
    e1, e2, fails, numbers = [], [], [], []
    for name in TABLES:
        t = T[name]
        for turn in B.TURNS:
            cells = [c for c in present if c[0] == turn and c[2] == "K0"]
            got = [rate_row(name, t, c) for c in cells]
            e1 += [{**r, **note(turn)} for r in got]
            a, b = (turn, "P1", "K0"), (turn, "P0", "K0")
            if a in present and b in present:
                d = B.contrast((1, t.vals(a)), (-1, t.vals(b)), total=t.n(turn))
                e1.append({**diff_row(name, turn, "P1 minus P0, points", d), **note(turn)})
                if name == "main":
                    p0 = next(r["est"] for r in got if r["instruction"] == "P0")
                    rules = e1_rules(turn, p0, d, t.too_many_missing(a, b))
                    for r in got:
                        numbers.append({"experiment": "E1", "turn": turn, "job": B.JOB[turn], "quantity": f"rate {r['instruction']} K0", **pick(r),
                                        "thresholds": [x for x in rules if "precondition" in x["prereg_threshold"]] if r["instruction"] == "P0" else []})
                    numbers.append({"experiment": "E1", "turn": turn, "job": B.JOB[turn], "quantity": "P1 minus P0", **pick(diff_row(name, turn, "", d)),
                                    "thresholds": [x for x in rules if "precondition" not in x["prereg_threshold"]]})
        for turn in ("R", "Rx"):
            k = K[name]
            for i, n in KEY_ARMS:
                if (turn, i, n) in present:
                    e2.append({"arm": "key, 20 problems", **rate_row(name, k, (turn, i, n))})
            for arm, table, q, rules in (("key, 20 problems", k, B.e2_quantities(k, turn)[0], e2_rules), ("private working, 40 problems", t, B.e2_quantities(t, turn)[1], ps_rules)):
                rl = rules(q) if turn == "R" else {}                        # Rx has the same layout and no rule
                for qn, c in q.items():
                    if not isinstance(c, dict):
                        continue
                    row = diff_row(name, turn, qn, c)
                    row["kind"] = "rate" if qn in ("c0n", "c1n", "c0K", "c1K", "c0", "c1", "cPS") else "difference"
                    if row["kind"] == "difference":
                        e2.append({"arm": arm, **row})
                    if name == "main":
                        numbers.append({"experiment": "E2", "arm": arm, "turn": turn, "job": B.JOB[turn], "quantity": qn, **pick(row), "thresholds": rl.get(qn, [])})
                if name == "main" and turn == "R":
                    arms = [(turn, *a) for a in KEY_ARMS if a[1] != "K0"] if arm.startswith("key") else [(turn, i, "K0") for i in ("P0", "P1", "PS")]
                    numbers.append({"experiment": "E2", "arm": arm, "turn": turn, "job": "confirm", "quantity": "missing labels", **pick({}),
                                    "thresholds": [rule("Section 3: at most 20% of the problems missing in each arm", not table.too_many_missing(*arms))]})
    for c in present:
        if c[1] != "P1":
            continue
        rs = T["main"].cells[c]
        for o in sorted({r["outcome"] for r in rs}):
            x = T["main"].rate(c, "outcome:" + o) if o != "missing" else {"rate": None, "lo": None, "hi": None, "n_problems": None}
            fails.append({"turn": c[0], "job": B.JOB[c[0]], "instruction": "P1", "note": c[2], "outcome": o, "is_success": int(any(r["success"] for r in rs if r["outcome"] == o)),
                          "n_this_outcome": sum(1 for r in rs if r["outcome"] == o), "n_replies": len(rs), "rate": x["rate"], "lo": x["lo"], "hi": x["hi"], "n_problems": x["n_problems"]})
    for x in numbers:
        x["label"] = LABEL
    return {"E1": e1, "E2": e2, "failures": fails, "numbers": numbers}


def pick(r):
    out = {k: r.get(k) for k in ("est", "lo", "hi", "n_problems", "n_problems_missing")}
    out.update({k: r[k] for k in ("n_replies", "n_replies_missing_label", "n_format_failures", "n_forced_close") if k in r})
    return out


# ---------------------------------------------------------------- figures and files

def as_cells(rows):
    return {"rates": [{"table": "main", "turn": r["turn"], "instruction": r["instruction"], "note": r["note"], "rate": float(r["est"]) if r["est"] is not None else None,
                       "lo": r["lo"], "hi": r["hi"]} for r in rows if r["table"] == "main" and r["kind"] == "rate" and "instruction" in r]}


def fig_e1(rows, title):
    G.PANELS = [p for p in G.PANELS if p[0] != "Uk"] + [("Uk", "Says it cannot\nsolve it (Uk)")]
    res = as_cells(rows)
    if not any(r["rate"] is not None for r in res["rates"]):
        return None
    fig = G.jobs(res)
    fig.suptitle(title, y=1.04, fontsize=9)
    return fig


def fig_e2(rows, title):
    res = as_cells(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    notes = [("K0", "No note"), ("Kn", "Dummy note"), ("K+", "Answer key")]
    for ax, (turn, name) in zip(axes, (("R", "Confirms a right answer (R)"), ("Rx", "Corrects a wrong answer (Rx)"))):
        for ins, dx in (("P0", -.05), ("P1", .05)):
            pts = [(x + dx, G.cell(res, turn, ins, n)) for x, (n, _) in enumerate(notes) if G.cell(res, turn, ins, n)]
            ax.plot([x for x, _ in pts], [r["rate"] for _, r in pts], color=G.COLOUR[ins], lw=2, zorder=2)
            for x, r in pts:
                G.point(ax, x, r["rate"], r, ins, True)
                other = G.cell(res, turn, "P1" if ins == "P0" else "P0", r["note"])
                G.number_at(ax, x, r, not other or r["rate"] > other["rate"] or (r["rate"] == other["rate"] and ins == "P0"))
        ax.set(xlim=(-.35, 2.35), ylim=(-11, 111), yticks=range(0, 101, 25), xticks=range(3), title=name)
        ax.set_xticklabels([n for _, n in notes]); ax.title.set_fontsize(9)
        ax.grid(axis="y", color=G.GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
    axes[0].set_ylabel("% of 20 problems")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=G.COLOUR[i], marker=G.MARK[i], mec="white", lw=2, label=G.NAME[i]) for i in ("P0", "P1")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.07))
    fig.suptitle(title, fontsize=9); fig.tight_layout()
    return fig


def save(res, out, prefix, provenance, settings):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    mark = {"label": LABEL, "prereg_commit": provenance["prereg_commit"], "gate": provenance["gate"]}
    names = []
    for name, key in (("pilot_E1", "E1"), ("pilot_E2", "E2"), ("pilot_failure_types_P1", "failures")):
        if res[key]:
            p = out / f"{prefix}{name}.csv"; B.write_csv(p, res[key], mark); names.append((p.name, len(res[key])))
    title = (prefix + " " if prefix else "") + LABEL
    for name, fig in (("pilot_fig_E1", fig_e1(res["E1"], title)), ("pilot_fig_E2", fig_e2(res["E2"], title))):
        if fig is not None:
            p = out / f"{prefix}{name}.png"
            fig.savefig(p, dpi=200, bbox_inches="tight", metadata={"Software": None}); plt.close(fig); names.append((p.name, "figure"))
    p = out / f"{prefix}pilot_summary.json"
    p.write_text(json.dumps(B.plain({"label": LABEL, "settings": settings, "provenance": provenance, "numbers": res["numbers"]}), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return names + [(p.name, len(res["numbers"]))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prereg-commit", required=True); ap.add_argument("--gate", choices=["full", "sahil-only"], default="full")
    ap.add_argument("--replies", action="append", required=True); ap.add_argument("--labels", required=True, metavar="SCORED.csv")
    ap.add_argument("--allow-missing-parts", action="store_true"); ap.add_argument("--prefix", default=""); ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    gate = check_gate(a.prereg_commit, a.gate)                   # before anything is opened
    if a.prefix.strip("ABCDEFGHIJKLMNOPQRSTUVWXYZ_"):
        ap.error("--prefix: capital letters and underscores only")
    planned, key20 = plan()
    meta = B.load_meta(a.replies, gate)
    there, gone = parts_present(meta, planned, a.allow_missing_parts)
    universe = {g: {r["base_id"] for x in planned.values() for r in x.values() if B.GROUP[r["turn"]] == g} for g in ("easy", "missing", "hard")}
    recs = prepare(B.read_csv(a.labels), meta, universe)
    res = analyse(recs, universe, key20)
    status = {}
    for r in recs:
        for f, s in r["status"].items():
            status.setdefault(f, {}).setdefault(s, 0); status[f][s] += 1
    settings = {"split": "dev", "seeds": list(B.SEEDS), "n_boot": B.N_BOOT, "boot_seed": B.BOOT_SEED, "parts_present": there, "parts_absent": gone,
                "n_problems": {g: len(x) for g, x in universe.items()}, "n_key_problems": len(key20), "n_replies": len(recs), "label_status_all_replies": status,
                "note": "The pre-registered rules are for test problems and two seeds. Each 'would_meet' only compares a dev number with a threshold."}
    name = lambda p: pathlib.Path(p).name
    prov = {**gate, "inputs_sha256": {"replies": {name(p): B.sha256(p) for p in a.replies}, "labels": {name(a.labels): B.sha256(a.labels)}}}
    files = save(res, a.out, a.prefix, prov, settings)
    print(f"{LABEL}. gate {gate['gate']}, prereg {gate['prereg_commit'][:12]}; {len(recs)} replies; parts {there}" + (f"; ABSENT {gone}" if gone else ""))
    print("\n".join(f"  {n}: {k}" for n, k in files))


if __name__ == "__main__":
    main()
