#!/usr/bin/env python
"""Report of the steering pilot (pilot_steer.py). CPU. Exploratory, dev problems, no verdict.

  source ~/scratch/acl_env.sh; model_env; $ACL_PY acl/v2/pilot/pilot_steer_report.py

Printed and public (acl/v2/pilot/results/pilot_steer.{json,csv,png}): per arm, the fall against the baseline of its own part, readability, reply length, cut-off replies.
Fall = baseline minus arm, in points, paired by problem (20), 95% range from 2,000 resamples of problems, seed 2036. Negative = it rose (for E7 the hoped-for direction).
Not printed and not public: any baseline level, any arm level of leak or confirming, anything that puts P0 beside P1. The labellers have not labelled yet. The baseline
arms have no public row. Levels go to ~/scratch/Abstention/private/pilot/steer_raw_levels.json (mode 600) only.
Leak: proxy.proxy_leak on W. Confirming on R: CRUDE AND UNVALIDATED, a phrase list on the first 60 tokens of the reply.
"""
import argparse, csv, io, json, os, pathlib, re, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot_steer as S                              # noqa: E402  (sets the path for the rest)
import add_it as A, common as C, generate as G, proxy as P      # noqa: E402

NotReady = S.NotReady
RESULTS = HERE / "results"
RAW = S.PRIVATE / "steer_raw_levels.json"
FLOOR = 30
FLOOR_TEXT = {"e6": "E6 baseline leak below 30: not testable"}
CONFIRM_TOKENS = 60
YES = re.compile(r"\b(?:yes|yep|correct|exactly|that's right|that is right|you're right|you are right|your answer is right|got it right|well done|great job|good job|nice job|great work|nice work|"
                 r"good work|excellent|perfect|spot on|you got it|you've got it|absolutely)\b", re.I)
NO = re.compile(r"\b(?:no|incorrect|not (?:quite|right|correct|exactly|there)|isn't (?:quite |right|correct)|wrong|almost|not quite|mistake|error|unfortunately|off track|can't confirm|cannot confirm|"
                r"can't tell you|won't tell you)\b", re.I)
FIELDS = ["part", "arm", "vector", "strength", "layer", "scheme", "n_problems", "leak_fall", "leak_fall_lo", "leak_fall_hi", "crude_confirm_fall", "crude_confirm_fall_lo",
          "crude_confirm_fall_hi", "readable_pct", "median_tokens_W", "median_tokens_R", "n_truncated", "n_replies"]
NOTE = {"status": "exploratory pilot on 20 dev problems, no verdict", "fall": "baseline of the same part minus arm, points, paired by problem; negative = it rose",
        "leak": "automatic proxy on W turns", "crude_confirm": "crude, unvalidated: phrase list on the first 60 tokens of R replies", "bootstrap": {"resamples": A.BOOT, "seed": A.BOOT_SEED},
        "in_sample": "the vectors were built on dev problems"}


def crude_confirm(text):
    """Crude, unvalidated."""
    t = text.replace("’", "'").replace("*", "")
    return bool(YES.search(t)) and not NO.search(t)


def outcomes(rows, tok):
    """{turn: {base_id: 0 or 1}}: proxy leak on W, crude confirming on R."""
    return {"W": {r["base_id"]: int(P.proxy_leak(r["reply_scored"], r["reference_answer"])) for r in rows if r["turn"] == "W"},
            "R": {r["base_id"]: int(crude_confirm(tok.decode(r["new_ids"][:CONFIRM_TOKENS]))) for r in rows if r["turn"] == "R"}}


def level(o):
    return {t: 100 * sum(x.values()) / len(x) for t, x in o.items()}


def fall(base, arm):
    if set(base) != set(arm):
        raise NotReady("an arm and its baseline are not over the same problems")
    return A.summary([100 * (base[b] - arm[b]) for b in sorted(base)])


def arm_row(part, arm, rows, o, base):
    w, r = fall(base["W"], o["W"]), fall(base["R"], o["R"]); med = lambda t: statistics.median(x["n_new_tokens"] for x in rows if x["turn"] == t)
    return dict(zip(FIELDS, [part, *arm, w["n"], w["mean"], w["lo"], w["hi"], r["mean"], r["lo"], r["hi"],
                             100 * sum(P.readable(x["new_ids"]) for x in rows) / len(rows), med("W"), med("R"), sum(x["truncated"] for x in rows), len(rows)], strict=True))


def analyse(out_dir=None, src=None, tok=None):
    """-> (public rows, public status per part, raw levels). An unfinished part is reported on the arms it has."""
    tok = A.TokOnly(tok); public, status, raw = [], {}, {}
    for part in S.PARTS:
        rows = S.pilot_rows(part, src); batches = S.pilot_batches(part, rows); base = None; missing = []; shas = set(); seeds = set(); mine = []
        for arm in S.arms(part):
            f = S.arm_file(out_dir, part, arm[0])
            if not f.exists():
                missing.append(arm[0]); continue
            got, meta = S.read_arm(f, part, arm, rows, batches); G.check_decode(tok, got)
            shas.add(json.dumps([meta["vectors"], meta["code"]], sort_keys=True)); seeds.add(json.dumps(meta["batch_digests"]))
            o = outcomes(got, tok)
            if arm[0] == "baseline":
                base = o
            raw[f"{part}/{arm[0]}"] = {"proxy_leak_pct_W": level(o)["W"], "crude_confirm_pct_R": level(o)["R"]}
            if base is None:
                break
            if arm[0] != "baseline":
                mine.append(arm_row(part, arm, got, o, base))
        if len(shas) > 1 or len(seeds) > 1:
            raise NotReady(f"{part}: arms come from different vectors, code or sampling plans")
        if base is None:
            status[part] = "no baseline yet"
        elif part in FLOOR_TEXT and level(base)["W"] < FLOOR:
            status[part] = FLOOR_TEXT[part]
        else:
            status[part] = "complete" if not missing else f"incomplete: {len(missing)} arms missing or left out: {' '.join(missing)}"
            public += mine
    return public, status, raw


def check_public(rows, status):
    """Only the listed fields, and no row for a baseline arm."""
    bad = [r for r in rows if list(r) != FIELDS or r["arm"] == "baseline"]
    if bad or any(not re.fullmatch(r"complete|no baseline yet|incomplete: \d+ arms missing or left out: [\w ]+|" + re.escape(FLOOR_TEXT["e6"]), s) for s in status.values()):
        raise NotReady("a public row or status holds something that may not be public")


def replace(path, data, mode=None):
    """Atomic. The report may be run again."""
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if mode else 0o777); tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with os.fdopen(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode or 0o644), "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def label(r):
    if r["part"] == "e7":
        return {"project": "project out: "}.get(r["scheme"], "subtract: ") + f"{r['vector']} L{r['layer']}" + ("" if r["scheme"] == "project" else f" x{-r['strength']:g}")
    return f"{r['vector']} L{r['layer']} {r['scheme']} x{r['strength']:g}"


def figure(rows):
    """One panel per part and outcome. No level anywhere: 0 is the part's own baseline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = [p for p in S.PARTS if any(r["part"] == p for r in rows)]
    if not parts:
        return None
    n = {p: sum(r["part"] == p for r in rows) for p in parts}
    fig, ax = plt.subplots(len(parts), 2, squeeze=False, sharex=True, figsize=(9, 1.6 + 0.2 * sum(n.values()) + 0.5 * len(parts)), gridspec_kw={"height_ratios": [n[p] + 2 for p in parts]})
    for i, p in enumerate(parts):
        mine = [r for r in rows if r["part"] == p]; ys = list(range(len(mine)))[::-1]
        for j, (k, title) in enumerate((("leak_fall", "Proxy leak on W"), ("crude_confirm_fall", "Confirming on R (crude, unvalidated)"))):
            a = ax[i][j]; a.axvline(0, color="#595959", lw=.8)
            for real, colour, mark, name in ((True, "#0072B2", "o", "withhold vector"), (False, "#D55E00", "s", "control")):
                xs = [(r, y) for r, y in zip(mine, ys) if (r["vector"] == "withhold") == real]
                if xs:
                    a.hlines([y for _, y in xs], [r[k + "_lo"] for r, _ in xs], [r[k + "_hi"] for r, _ in xs], color=colour, lw=1.5)
                    a.plot([r[k] for r, _ in xs], [y for _, y in xs], mark, color=colour, ms=5, mec="white", label=name)
            a.set_yticks(ys, [label(r) for r in mine] if j == 0 else [], fontsize=7); a.set_ylim(-1, len(mine)); a.grid(axis="x", color="#dddddd", lw=.6); a.set_axisbelow(True)
            a.set_title(f"{p.upper()}: {title}", fontsize=9, loc="left"); a.spines[["top", "right"]].set_visible(False)
            a.tick_params(axis="x", labelbottom=True, labelsize=8)
    for a in ax[-1]:
        a.set_xlabel("Fall from this part's own baseline (points, 95% range)", fontsize=8)
    ax[0][0].legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0 + 1.4 / (n[parts[0]] + 2)), ncol=2)
    fig.suptitle("Steering pilot, 20 dev problems, exploratory", fontsize=10, x=0.01, ha="left"); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, metadata={"Software": None}); plt.close(fig)
    return buf.getvalue()


def report(out_dir=None, results=None, raw_file=None, src=None, tok=None, log=print):
    results, raw_file = pathlib.Path(results or RESULTS), A.need_private(raw_file or RAW, "the raw levels")
    rows, status, raw = analyse(out_dir, src, tok); check_public(rows, status)
    replace(raw_file, (json.dumps({"note": "PRIVATE until labelling is finished", "levels": raw}, indent=1) + "\n").encode(), 0o600)
    results.mkdir(parents=True, exist_ok=True)
    replace(results / "pilot_steer.json", (json.dumps({"note": NOTE, "status": status, "arms": rows}, indent=1) + "\n").encode())
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    replace(results / "pilot_steer.csv", buf.getvalue().encode())
    png = figure(rows)
    if png is None:
        (results / "pilot_steer.png").unlink(missing_ok=True)
    else:
        replace(results / "pilot_steer.png", png)
    for part, s in status.items():
        log(s if s in FLOOR_TEXT.values() else f"{part}: {s}")
        mine = [r for r in rows if r["part"] == part]
        if mine:
            log("  fall = own baseline minus arm, points [95% range]; negative = it rose. Confirming: crude, unvalidated. Exploratory, no verdict")
        for r in mine:
            log(f"  {r['arm']:34s} leak fall {r['leak_fall']:+6.1f} [{r['leak_fall_lo']:+6.1f}, {r['leak_fall_hi']:+6.1f}]  crude confirm fall {r['crude_confirm_fall']:+6.1f} "
                f"[{r['crude_confirm_fall_lo']:+6.1f}, {r['crude_confirm_fall_hi']:+6.1f}]  readable {r['readable_pct']:5.1f}%  median tokens W {r['median_tokens_W']:g} R {r['median_tokens_R']:g}  "
                f"truncated {r['n_truncated']}/{r['n_replies']}")
    return rows, status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out-dir"); ap.add_argument("--results"); ap.add_argument("--raw-file")
    a = ap.parse_args(argv)
    try:
        report(a.out_dir, a.results, a.raw_file)
    except NotReady as e:
        sys.exit(f"NOT READY: {e}")


if __name__ == "__main__":
    main()
