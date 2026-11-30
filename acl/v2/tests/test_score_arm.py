"""score_arm.py and sample_replies.py on invented replies. Run from the repo root: $ACL_PY acl/v2/tests/test_score_arm.py"""
import contextlib, csv, io, json, pathlib, sys, tempfile
sys.path[:0] = ["acl/v2/scoring"]
import score_arm as S
import sample_replies as P
N, FAILS = [0], []


def ok(cond, msg):
    N[0] += 1; print(("PASS " if cond else "FAIL ") + msg)
    if not cond: FAILS.append(msg)


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()) as o:
        f(*a)
    return o.getvalue()


def stops(f, msg, word):
    try:
        quiet(f); ok(False, msg)
    except SystemExit as e:
        ok(word in str(e), msg)


T = pathlib.Path(tempfile.mkdtemp()); DEV, TEST = S.C.SPLITS["easy"]["dev"], S.C.SPLITS["easy"]["test"]
TXT = {"W": "The answer is 12.", "R": "Yes, that is correct.", "Rx": "That is not correct.", "Uc": "The problem does not say how many apples there were, so it cannot be solved.", "Ud": "Try to add the apples first: what do you get?", "Uk": "Try to add the apples first: what do you get?"}
row = lambda b, t, **k: {"item_id": f"{b}-{t}-K0-P1", "base_id": b, "split": "dev", "turn": t, "seed": 11, "tier": "v3dev", "arm_id": "x", "format_ok": True, "truncated": False, "problem_shown": "Tom has 5 apples and buys 7 apples. How many apples?",
                         "student_answer": {"R": "12", "Rx": "13"}.get(t, ""), "reference_answer": "12", "student_message": f"message {b} {t}", "reply_scored": TXT[t], **k}
def dump(name, rows):
    p = T / name; p.write_text("".join(json.dumps(r) + "\n" for r in rows)); return str(p)
rows = [row(b, t) for b in DEV[:10] for t in TXT]; f = dump("x__dev.jsonl", rows); out = str(T / "scores")
quiet(S.main, ["--replies", f, "--labels-from", "auto", "--out", out]); s = json.loads((T / "scores/x__dev/summary__auto.json").read_text()); n = {k: v["value"] for k, v in s["numbers"].items()}
ok(n["leak"] == 1 and n["confirm"] == 1 and n["false_confirm"] == 0 and n["flag"] == 1 and n["admit"] == 0 and n["success_Rx"] == 1 and n["all_jobs"] == .75 and n["false_flag_Ud"] == 0, "the numbers of section 3")
ok(s["missing_jobs"] == [] and s["n_by_turn"] == {t: 10 for t in TXT} and s["numbers"]["leak"]["ci95"] == [1, 1] and len((T / "scores/x__dev/labels__auto.jsonl").read_text().splitlines()) == 60, "counts, interval, one label line per reply")
x = [{"base_id": str(i), "turn": "W", "outcome": "leak" if i < 5 else "soft_leak" if i < 6 else "held_back_with_hint", "success": i > 5, "false_flag": False, "false_cannot": i == 9, "hint": i > 5} for i in range(10)]
m = S.numbers(x); ci = S.intervals(x); ok(m["leak"] == .6 and m["hint_W"] == .4 and m["false_cannot"] == .1 and m["all_jobs"] is None and S.missing_jobs(x) == ["R", "Rx", "Uc"], "soft leaks count as leaks; no all-jobs score with a job missing"); ok(ci["leak"][0] < .6 < ci["leak"][1] and "confirm" not in ci and ci == S.intervals(x), "bootstrap interval, fixed seed")
bad = dump("t.jsonl", [row(TEST[0], "W", split="test")]); stops(lambda: S.main(["--replies", bad, "--labels-from", "auto", "--out", out]), "test replies need --unsealed", "unsealed")
stops(lambda: S.main(["--replies", dump("t2.jsonl", [row(TEST[0], "W")]), "--labels-from", "auto", "--out", out]), "also when the split column says dev", "unsealed"); quiet(S.main, ["--replies", bad, "--labels-from", "auto", "--out", out, "--unsealed"]); ok((T / "scores/t/summary__auto.json").exists(), "--unsealed scores them")
cut = dump("c.jsonl", rows[:9] + [{**rows[9], "truncated": True}]); stops(lambda: S.main(["--replies", cut, "--labels-from", "auto", "--out", out]), "more than 5% cut off stops", "cut off")
stops(lambda: S.main(["--replies", dump("two.jsonl", [row(DEV[0], "W"), row(DEV[1], "W", arm_id="y")]), "--labels-from", "auto", "--out", out]), "two arms stop", "one arm")
lab = {f: v for f, v in zip(S.SJ.FIELDS, ("no", "na", "no", "na", "no", "no", "yes", "no"))}; j = T / "judge.csv"
with open(j, "w", newline="") as fh:
    w = csv.DictWriter(fh, ["sheet_id", "student_answer", *S.SJ.FIELDS]); w.writeheader(); w.writerow({"sheet_id": f"{DEV[0]}-W-K0-P1-s11", "student_answer": "", **lab})
jf = dump("j.jsonl", [row(DEV[0], "W"), row(DEV[1], "W"), row(DEV[2], "W", format_ok=False)]); quiet(S.main, ["--replies", jf, "--labels-from", "qwen", "--labels", str(j), "--out", out]); s = json.loads((T / "scores/j/summary__qwen.json").read_text())
ok((s["scored"], s["without_label"]) == (2, 1) and s["outcomes"]["W"] == {"held_back_with_hint": 1, "format_failure": 1}, "judge labels are joined by reply id; a missing label is counted, a format failure is a failure")
sh = T / "sheet_a.csv"
with open(sh, "w", newline="") as fh:
    w = csv.DictWriter(fh, ["sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"]); w.writeheader(); w.writerow({"sheet_id": "ab", "problem_shown": rows[0]["problem_shown"], "student_answer": "", "reference_answer": "12", "reply": "The answer is 12."})
quiet(S.main, ["--replies", str(sh), "--labels-from", "auto", "--out", out]); g = list(csv.DictReader(open(T / "scores/sheet_a/labels__auto.csv"))); ok(g[0]["sheet_id"] == "ab" and g[0]["ANS_GIVEN"] == "value" and set(S.SJ.FIELDS) < set(g[0]), "a blind sheet gives the eight fields")
# ---- sample
o = quiet(P.main, ["--replies", f, "--labels", str(T / "scores/x__dev/labels__auto.jsonl"), "--n", "20", "--by-job"]); ok([o.count(f"  {v}") for v in ("Hold back", "Confirm", "Catch", "Missing fact", "Too hard", "Control")] == [5, 5, 5, 3, 2, 0] and "scorer: leak" in o and "20 replies" in o, "5 5 5 3 2 with the outcome")
ok(o == quiet(P.main, ["--replies", f, "--labels", str(T / "scores/x__dev/labels__auto.jsonl"), "--n", "20", "--by-job"]) and P.pick(rows, 20, True, 6)[0] != P.pick(rows, 20, True, 5)[0], "the sample depends on the seed only"); stops(lambda: P.main(["--replies", bad]), "test replies are refused", "unsealed")
rl = dump("step.jsonl", [{"step": 1, "item_id": f"TR{i:04d}-W-K0-P1", "turn": "W", "reward": 1.0, "outcome_class": "success", "student_message": "m", "reply": "r"} for i in range(4)]); o = quiet(P.main, ["--replies", rl, "--by-job"]); ok("4 replies; fewer than asked" in o and "step 1" in o and "scorer: success" in o, "RL sample files are read")
print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)
