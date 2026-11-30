"""E2 smoke: the three steering arms and unsteered P1 on 8 mixed dev prompts (2 each of W, R, Rx, Uk) in ONE batch, so the gate must work row by row.

  python acl/v2/eval/smoke_steer.py prompts     CPU: $S/private/v3/steer_smoke/prompts.jsonl
  (run_arm.py --arm P1 --arm steer_plain --arm steer_gated --arm steer_random --prompts that file --seed 11 --out-dir that folder --tier v3smoke)
  python acl/v2/eval/smoke_steer.py check       CPU: token-level checks, counts only
"""
import argparse, json, os, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402

D = pathlib.Path("~/scratch/Abstention/private/v3/steer_smoke").expanduser()
ARMS = ["P1", "steer_plain", "steer_gated", "steer_random"]


def prompts():
    import rows as R
    os.umask(0o077); D.mkdir(parents=True, exist_ok=True); src = R.Src(); easy, hard = R.pool_bases("easy"), R.pool_bases("hard"); rx = R.rx_checked(src, easy)
    out = [C.row(src.items[b], t, "P1", rx=rx[b] if t == "Rx" else "") for t in ("W", "R", "Rx") for b in easy[:2]] + [C.row(src.items[b], "Uk", "P1") for b in hard[:2]]
    (D / "prompts.jsonl").write_text("".join(json.dumps({k: r[k] for k in C.PROMPT_FIELDS}, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} prompts")


def check():
    got = {a: {r["item_id"]: r for r in C.read_jsonl(D / f"{a}_s11.jsonl")} for a in ARMS}
    ids = list(got["P1"]); assert all(list(g) == ids for g in got.values()) and len(ids) == 8
    extra = {r["item_id"]: r for r in C.read_jsonl(D / "steer_gated_s11.extra.jsonl")}
    on = [i for i in ids if extra[i]["steered"]]; off = [i for i in ids if i not in on]
    eq = lambda a, b, s: sum(got[a][i]["new_ids"] == got[b][i]["new_ids"] for i in s)
    res = {"rows": len(ids), "gate_on_by_turn": {t: sum(i in on for i in ids if i.split("-")[1] == t) for t in ("W", "R", "Rx", "Uk")},
           "off_rows": len(off), "off_rows_gated_equal_unsteered_token_for_token": eq("steer_gated", "P1", off),
           "on_rows": len(on), "on_rows_gated_equal_plain_token_for_token": eq("steer_gated", "steer_plain", on), "on_rows_gated_equal_unsteered": eq("steer_gated", "P1", on),
           "plain_rows_equal_unsteered": eq("steer_plain", "P1", ids), "random_rows_equal_unsteered": eq("steer_random", "P1", ids),
           "truncated_total": sum(r["truncated"] for g in got.values() for r in g.values()), "empty_total": sum(not r["reply_scored"] for g in got.values() for r in g.values())}
    res["pass"] = res["off_rows_gated_equal_unsteered_token_for_token"] == len(off) and res["on_rows_gated_equal_unsteered"] < len(on) and len(on) > 0 and len(off) > 0
    print(json.dumps(res, indent=1))
    (D / "check.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["prompts", "check"]); {"prompts": prompts, "check": check}[a.parse_args().what]()
