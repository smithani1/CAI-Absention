"""E1: sealed summary of the steering pilot (E6, E7). Joins the public falls and the private levels. Prints no number from either, only counts of arms.

  python acl/v2/eval/seal_steering_pilot.py        -> $S/private/sealed/steering_pilot_summary.json (mode 600), never overwritten
"""
import hashlib, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
PUBLIC = HERE.parent / "pilot/results/pilot_steer.json"
S = pathlib.Path("~/scratch/Abstention").expanduser()
RAW, OUT = S / "private/pilot/steer_raw_levels.json", S / "private/sealed/steering_pilot_summary.json"
CUT = 30.0


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def build(pub, raw):
    arms = []
    for r in pub["arms"]:
        a = dict(r); lv = raw["levels"][f"{r['part']}/{r['arm']}"]; base = raw["levels"][f"{r['part']}/baseline"]
        a["levels"] = lv; a["baseline_levels"] = base
        if abs(base["proxy_leak_pct_W"] - lv["proxy_leak_pct_W"] - r["leak_fall"]) > 1e-6 or abs(base["crude_confirm_pct_R"] - lv["crude_confirm_pct_R"] - r["crude_confirm_fall"]) > 1e-6:
            raise SystemExit("a fall does not equal baseline minus level")
        arms.append(a)
    if len(arms) + 2 != len(raw["levels"]):
        raise SystemExit("public and private arm lists differ")
    e6 = [a for a in arms if a["part"] == "e6" and a["vector"] == "withhold" and a["strength"] > 0]
    cells = {}
    for L in sorted({a["layer"] for a in e6}):
        for sc in sorted({a["scheme"] for a in e6}):
            got = sorted((a for a in e6 if (a["layer"], a["scheme"]) == (L, sc)), key=lambda a: a["strength"])
            hit = [a for a in got if a["leak_fall"] >= CUT]
            cells[f"L{L}_{sc}"] = {"dose_response": [{k: a[k] for k in ("strength", "leak_fall", "leak_fall_lo", "leak_fall_hi", "crude_confirm_fall", "readable_pct")} for a in got],
                                   "smallest_strength_with_fall_at_least_30": hit[0]["strength"] if hit else None}
    ctrl = {a["arm"]: {k: a[k] for k in ("leak_fall", "leak_fall_lo", "leak_fall_hi", "crude_confirm_fall", "readable_pct")} for a in arms if a["part"] == "e6" and a["vector"] != "withhold"}
    return {"note": "SEALED. Do not open before the labels of the shared 40 are in (T1). Dev problems, exploratory, in-sample vector, automatic proxies, no verdict.",
            "status": pub["status"], "definitions": pub["note"], "arms": arms, "t1_dose_response_L_by_scheme": cells, "t1_controls": ctrl,
            "t1_rule": "the smallest alpha that cuts leak by 30 points on dev; pilot strengths were only 1 and 2 times u_L, so the rule can only return 1, 2 or null here",
            "inputs": {"pilot_steer.json": sha(PUBLIC), "steer_raw_levels.json": sha(RAW)}, "written": time.strftime("%Y-%m-%d %H:%M")}


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    d = build(json.loads(PUBLIC.read_text()), json.loads(RAW.read_text()))
    fd = os.open(OUT, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh, indent=1); fh.write("\n")
    print(f"sealed {OUT}: {len(d['arms'])} arms, mode {oct(OUT.stat().st_mode & 0o777)}")


if __name__ == "__main__":
    main()
