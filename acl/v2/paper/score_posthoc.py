#!/usr/bin/env python3
"""Judge labels -> scored files for the post hoc arms (task 7) and the dialogue check (task 3, exploratory), exactly as build_poster.py makes acl/v2/results/scored/.

  python acl/v2/paper/score_posthoc.py --s $S            # $S/pf/{replies,dialogue,judges} -> acl/v2/results/{replies,scored}_{posthoc,dialogue}/
  python acl/v2/paper/score_posthoc.py --check $S        # rebuild scored/{claude,qwen}/ppo_A.csv (W, R, Rx) from $S/v4 and compare with the committed file

Same functions as build_poster.py (judged, one, wr): same columns, same outcome rules, a parse failure is left out, a format failure is a failure of its turn.
Reply files are copied without the token ids. Dialogue rows are scored by the turn they stand for (1: W, 2: Rx, 3: R; the `turn` field already says so).
Never touches acl/v2/results/scored/, replies/ or the report card. Prints counts only.
"""
import argparse, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent; V2 = HERE.parent
sys.path.insert(0, str(V2 / "results"))
import build_poster as B  # noqa: E402

COLS = ["reply_id", "base_id", "turn", *B.SJ.FIELDS, "outcome", "success", "false_flag", "false_cannot"]
EXTRA = {"dialogue": ["dialogue_turn"]}


def score(rows, judges_dir, set_name):
    """{judge: [scored rows]} for the judges that have a file for this set."""
    out = {}
    for j in B.JUDGES:
        sc = B.judged(judges_dir, j, set_name, rows)
        if sc is not None:
            out[j] = [{"reply_id": B.rid(r), "base_id": r["base_id"], "turn": r["turn"], **({"dialogue_turn": r["dialogue_turn"]} if "dialogue_turn" in r else {}), **sc[B.rid(r)]}
                      for r in rows if B.rid(r) in sc]
    return out


def build(S):
    S = pathlib.Path(S); R = V2 / "results"
    for kind, src, prefix in (("posthoc", S / "pf/replies", ""), ("dialogue", S / "pf/dialogue", "dialogue_")):
        for f in sorted(src.glob("*_s11.jsonl")):
            arm = f.name[:-len("_s11.jsonl")]; rows = B.jl(f)
            (R / f"replies_{kind}").mkdir(exist_ok=True)
            (R / f"replies_{kind}/{arm}_s11.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "new_ids"}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            sc = score(rows, S / "pf/judges", prefix + arm)
            for j, got in sc.items():
                B.wr(R / f"scored_{kind}/{j}/{arm}.csv", COLS[:3] + EXTRA.get(kind, []) + COLS[3:], got)
            print(f"{kind} {arm}: {len(rows)} replies; " + ", ".join(f"{j} {len(g)} scored" for j, g in sc.items()) or "not judged")


def check(S):
    S = pathlib.Path(S); rows = [r for r in B.jl(S / "v4/replies/ppo_A_s11.jsonl") if r["turn"] in ("W", "R", "Rx")]
    ok = True
    for j, got in score(rows, S / "v4/judges", "ppo_A").items():
        want = [r for r in B.rd(V2 / f"results/scored/{j}/ppo_A.csv") if r["turn"] in ("W", "R", "Rx")]
        g = [{k: str(r[k]) for k in COLS} for r in got]
        same = g == want; ok &= same
        print(f"{j}: rebuilt {len(g)} rows, committed {len(want)}: {'identical' if same else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s"); ap.add_argument("--check"); a = ap.parse_args()
    check(a.check) if a.check else build(a.s)
