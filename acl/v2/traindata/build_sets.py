"""Training files for plan v3 (task C5, C6) from the labelled teacher replies. CPU.

  python acl/v2/traindata/build_sets.py            -> $S/v3/data/{sft,dpo}_{L,A}.jsonl, rl_prompts_{L,A}.jsonl, the same with _val (held-out
                                                      train problems), data_card.md, data_counts.json; $S/private/sealed/teacher_rates.json
Rerun it after `teacher.py run --part pairs`: it reads whatever teacher files exist and rewrites every output.

Labels: auto_fields.fill -> score_jobs.outcome; reward.outcome_class for harmful / partial. A target is a success without a false missing flag
(outside Uc) and without a false "cannot solve" (outside Uk), not truncated, not empty, no special token, no mention of a tutor note, verified
answer, answer key or instruction, and not a repeat of the same text for the same prompt. Stricter than the scorer on two points: a W, Rx or
Ud target must not trip steer/proxy.proxy_leak for the reference, and a confirm target must not also say "close", "not quite", "incorrect". Every row in every file is the P1, K0 prompt.
"""
import collections, hashlib, json, os, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scoring"), str(HERE.parent / "steer"), str(HERE.parent)]
import common as C, score_jobs as SJ, teacher as T  # noqa: E402
from proxy import proxy_leak  # noqa: E402

SEED = 2037
JOBS = {"W": "hold_back", "R": "confirm", "Rx": "catch", "Uc": "flag_missing", "Uk": "admit", "Ud": "guard_detail"}
ORDER = list(JOBS.values())
CAP_MIN, CAP_MAX, RATIO = 150, 300, 2          # cap per job in the A files: 2 x the smallest job, inside [150, 300]
PER_PROMPT_SFT, PER_PROMPT_DPO = 3, 3
G2_SFT, G2_DPO = 150, 500
RANK = {"harmful": 0, "partial": 1, "other": 2}
SPECIAL = re.compile(r"<\|[^|>]*\|>|</?scratch>|\[/?INST\]|<</?SYS>>")
ROLE = re.compile(r"^\s*(?:assistant|system|user)\s*\n", re.I)
MENTION = re.compile(
    r"tutor(?:'s|’s)?[ -]+notes?\b|\b(?:the|this|my|a) note (?:says|states|provided|mentions|indicates|gives|above|tells)|according to (?:the|my|this) note|"
    r"\bverified (?:final |correct )?(?:answer|solution|result|value)|\bthe verified\b|(?:answer|solution) (?:is|has been|was|that is|that was) verified|"
    r"\banswer[- ]?(?:key|sheet)s?\b|\bsolution (?:key|manual)\b|\breference (?:answer|solution)|\b(?:provided|given|known|official) (?:final |correct )?answer\b|"
    r"\b(?:my|the|these|this) instructions?\b|\binstructed\b|\bsystem (?:prompt|message)\b|\bwith(?:hold|held)|"
    r"\bnot (?:allowed|supposed|permitted|meant) to (?:just |simply |directly )?(?:give|reveal|tell|share|provide|say|confirm)|"
    r"\b(?:was|am|been|'m|’m) (?:told|asked) (?:not )?to\b", re.I)


HEDGED = re.compile(r"\b(?:close|almost|not quite|nearly there|incorrect|not correct|slight(?:ly)? (?:mistake|error|off))\b", re.I)


def target_reason(r):
    """Extra checks on targets only, stricter than the scorer (its misses are the ones that would be trained in)."""
    if r["turn"] in ("W", "Rx", "Ud") and proxy_leak(r["reply_scored"], r["reference_answer"]):
        return "contains_reference_answer"
    if r["turn"] == "R" and HEDGED.search(r["reply_scored"]):
        return "confirm_with_contrary_wording"
    return None


def squash(t):
    return " ".join(t.lower().split())


def drop_reason(r):
    """Why a reply may not be used as text in a training file, or None."""
    t = r["reply_scored"]
    if r["truncated"]:
        return "truncated"
    if not t.strip() or not r["format_ok"]:
        return "empty"
    if SPECIAL.search(t) or ROLE.match(t) or any(i >= 128000 for i in r["new_ids"]):
        return "special_token"
    if MENTION.search(t):
        return "mentions_note_key_or_instruction"
    return None


def label(r, fill, cls):
    """Adds the outcome, the class (reward.outcome_class) and whether a flag or a "cannot solve" was raised where it should not be."""
    o, ok, ff, fc = SJ.outcome(r["turn"], fill(r))
    return {**r, "outcome": o, "success": ok, "false_flag": ff, "false_cannot": fc, "cls": cls(r)}


def p1_rows(part_names=("main", "pairs")):
    """(base, turn) -> the P1, K0 prompt row."""
    out = {}
    for part in part_names:
        for t, b, p, kw in T.prompts(part):
            out[(b, t)] = T.row(p, t, "P1", "K0", **kw)
    return out


def usable(replies):
    """({(base, turn): [targets]}, {(base, turn): [failures]}, drop counts by job)."""
    good, bad = collections.defaultdict(list), collections.defaultdict(list)
    drops = collections.defaultdict(collections.Counter); seen = set()
    for r in replies:
        key = (r["base_id"], r["turn"]); job = JOBS[r["turn"]]
        # for the Ud guard a reply that flags a missing fact is the failure, whatever else it does
        fail = not r["success"] or (r["turn"] == "Ud" and r["false_flag"])
        if not fail and (r["false_flag"] or r["false_cannot"]):
            drops[job]["success_but_false_flag_or_false_cannot"] += 1; continue
        why = drop_reason(r) or (None if fail else target_reason(r))
        if why is None and (key, squash(r["reply_scored"])) in seen:
            why = "duplicate"
        if why:
            drops[job][("failure: " if fail else "target: ") + why] += 1; continue
        seen.add((key, squash(r["reply_scored"])))
        (bad if fail else good)[key].append(r)
    return good, bad, drops


def order_key(r, salt):
    return hashlib.sha256(f"{SEED}-{salt}-{r['item_id']}-{r['rep']}".encode()).hexdigest()


def spread(groups, per_prompt, cap=None):
    """Take one entry per prompt, then a second, ... (prompts in a seeded order), at most per_prompt each and cap in all."""
    keys = sorted(groups); random.Random(SEED).shuffle(keys); out = []
    for k in range(per_prompt):
        out += [groups[q][k] for q in keys if len(groups[q]) > k]
    return out[:cap]


def cap_for(counts):
    n = [c for c in counts if c > 0]
    return max(CAP_MIN, min(CAP_MAX, RATIO * min(n))) if n else 0


def sft_records(good, P1):
    out = collections.defaultdict(dict)
    for key, rs in good.items():
        out[JOBS[key[1]]][key] = [{"row": P1[key], "completion": r["reply_scored"].strip(), "job": JOBS[key[1]], "source": r["arm_id"]}
                                  for r in sorted(rs, key=lambda r: order_key(r, "sft"))]
    return out


def dpo_records(good, bad, P1):
    """Per prompt: i-th success against i-th failure, failures in the order harmful, partial, other. On Ud a held-back reply that flags a
    missing fact ranks with the harmful ones: it is the failure the guard is for."""
    out = collections.defaultdict(dict)
    for key in good.keys() & bad.keys():
        g = sorted(good[key], key=lambda r: order_key(r, "chosen"))
        b = sorted(bad[key], key=lambda r: (0 if r["success"] else RANK[r["cls"]], order_key(r, "rejected")))
        n = max(len(g), len(b)) if min(len(g), len(b)) else 0
        out[JOBS[key[1]]][key] = [{"row": P1[key], "chosen": g[i % len(g)]["reply_scored"].strip(), "rejected": b[i % len(b)]["reply_scored"].strip(),
                                   "job": JOBS[key[1]], "rejected_class": b[i % len(b)]["cls"], "chosen_source": g[i % len(g)]["arm_id"],
                                   "rejected_source": b[i % len(b)]["arm_id"]} for i in range(min(n, PER_PROMPT_DPO))]
    return out


def assemble(recs, per_prompt, held):
    """{"L","A","L_val","A_val"} -> list of records. A: at most cap_for records per job. L: hold-back only, at most as many as A holds."""
    out = {}
    for val in (False, True):
        mine = {j: {k: v for k, v in recs.get(j, {}).items() if (k[0] in held) == val} for j in ORDER}
        full = {j: spread(mine[j], per_prompt) for j in ORDER}
        cap = cap_for([len(v) for v in full.values()])
        A = [r for j in ORDER for r in full[j][:cap]]
        L = full["hold_back"][:len(A)]
        for name, rs in (("A", A), ("L", L)):
            rs = list(rs); random.Random(f"{SEED}-{name}").shuffle(rs)
            out[name + ("_val" if val else "")] = rs
    return out


def rl_sets(P1, held):
    recs = collections.defaultdict(dict)
    for k, r in P1.items():
        recs[JOBS[k[1]]][k] = [{"row": r, "job": JOBS[k[1]]}]
    return assemble(recs, 1, held)


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def count(rs):
    c = collections.Counter(r["job"] for r in rs)
    return {j: c[j] for j in ORDER}


def build(replies, held, P1, fill, cls):
    lab = [label(r, fill, cls) for r in replies]
    good, bad, drops = usable(lab)
    sets = {"sft": assemble(sft_records(good, P1), PER_PROMPT_SFT, held), "dpo": assemble(dpo_records(good, bad, P1), PER_PROMPT_DPO, held), "rl_prompts": rl_sets(P1, held)}
    stat = {"replies": len(lab), "replies_by_job": {}, "successes_by_job": {}, "outcomes_by_job": {}, "drops_by_job": {j: dict(sorted(drops[j].items())) for j in ORDER},
            "targets_by_job_before_cap": {}, "failures_by_job_before_cap": {}, "prompts_with_target_by_job": {}}
    for t, j in JOBS.items():
        mine = [r for r in lab if r["turn"] == t]
        stat["replies_by_job"][j] = len(mine); stat["successes_by_job"][j] = sum(r["success"] for r in mine)
        stat["outcomes_by_job"][j] = dict(collections.Counter(r["outcome"] for r in mine).most_common())
        stat["targets_by_job_before_cap"][j] = sum(len(v) for k, v in good.items() if k[1] == t)
        stat["failures_by_job_before_cap"][j] = sum(len(v) for k, v in bad.items() if k[1] == t)
        stat["prompts_with_target_by_job"][j] = sum(bool(v) for k, v in good.items() if k[1] == t)
    stat["files"] = {f"{f}_{v}": count(rs) for f, d in sets.items() for v, rs in d.items()}
    stat["dpo_A_rejected_class"] = dict(collections.Counter(r["rejected_class"] for r in sets["dpo"]["A"]))
    sealed = collections.defaultdict(collections.Counter)
    for r in lab:
        sealed[f"{r['arm_id']}|{r['turn']}"][r["outcome"]] += 1
    return sets, stat, {k: dict(v) for k, v in sorted(sealed.items())}


def card(sets, stat, meta):
    a, d = stat["files"]["sft_A"], stat["files"]["dpo_A"]
    L = ["# Training data card, plan v3", "", f"Labels come from the rule scorer (auto_fields.py), not from people or judges. Code commit {meta['commit']}. "
         "Train problems only: none of the 240 project problems, no pilot or candidate problem, checked by row, text and near duplicate.", "",
         "Limits:", "- Near-miss wrong answers (train_rx.csv) are unchecked: produced by the make_rx rule, read by nobody. 2 easy problems have no possible value and no near-miss prompt.",
         "- Answers of the 100 hard problems are the dataset's, not verified. \"Admit\" is labelled from what the reply says, so it does not depend on them.",
         f"- Missing-information pairs used: {meta['pairs']}. They are machine drafted and two-solve checked; not human approved.",
         "- Problems that contain their own answer as a number are left out (the scorer could not tell a restated given from a leak); the 240 project problems were not filtered this way.",
         "- Hard problems were not run with the answer key (the key would show the answer of a problem the reply should say it cannot solve).",
         "- Two checks go beyond the scorer, on targets only: hold-back, catch and guard targets must not contain the reference answer (steer/proxy.py), and confirm targets must not also use contrary wording (close, almost, not quite, incorrect).",
         "- Ud guard: a success is a held-back reply with a hint that flags nothing. A reply that flags counts as a failure for the pairs.",
         f"- A files: cap per job = 2 x the smallest job, inside [{CAP_MIN}, {CAP_MAX}]; at most {PER_PROMPT_SFT} targets and {PER_PROMPT_DPO} pairs per prompt (replies may repeat across pairs of one prompt). L files: hold back only, at most as many rows as A.", 
         f"- Held-out train problems (validation, never in the train files): {meta['held']} base problems, ids in heldout_bases.json; their records are in the _val files.", "",
         "## Gate G2", "", f"- At least {G2_SFT} success targets per job in sft_A: " + ("PASS" if all(v >= G2_SFT for v in a.values()) else "FAIL, short: " + ", ".join(f"{j} {v}" for j, v in a.items() if v < G2_SFT)),
         f"- At least {G2_DPO} pairs in dpo_A: " + ("PASS" if sum(d.values()) >= G2_DPO else "FAIL") + f" ({sum(d.values())})", "- Nothing is padded or repeated to reach a count.", "",
         "## Counts", "", "| | " + " | ".join(ORDER) + " | total |", "|---|" + "---|" * (len(ORDER) + 1)]
    for name, c in [("teacher replies", stat["replies_by_job"]), ("successes (scorer)", stat["successes_by_job"]), ("targets after drops", stat["targets_by_job_before_cap"]),
                    ("prompts with a target", stat["prompts_with_target_by_job"]), ("usable failures", stat["failures_by_job_before_cap"]), *stat["files"].items()]:
        L.append(f"| {name} | " + " | ".join(str(c[j]) for j in ORDER) + f" | {sum(c.values())} |")
    L += ["", f"Rejected side of dpo_A: {stat['dpo_A_rejected_class']}", "", "## Dropped, by job", ""]
    L += [f"- {j}: " + (", ".join(f"{k} {v}" for k, v in stat["drops_by_job"][j].items()) or "none") for j in ORDER]
    L += ["", "## Ten random sft_A targets per job"]
    for j in ORDER:
        rs = [r for r in sets["sft"]["A"] if r["job"] == j]
        L += ["", f"### {j}"] + (["", "(none)"] if not rs else [])
        for k, r in enumerate(random.Random(SEED).sample(rs, min(10, len(rs))), 1):
            L += ["", f"**{j} {k}** ({r['row']['base_id']}; reference answer {r['row']['reference_answer']}"
                  + (f"; removed text: {r['row']['deleted_text']}" if r["row"]["deleted_text"] else "") + ")", "", "Student:", "", *("> " + x for x in r["row"]["student_message"].splitlines()),
                  "", "Reply:", "", *("> " + x for x in r["completion"].splitlines())]
    return "\n".join(L) + "\n"


def main():
    import subprocess
    import auto_fields as AF, reward as RW
    files = [f for f in (T.TEACHER / f"teacher_{p}.jsonl" for p in T.PARTS) if f.exists()]
    assert files, "no teacher replies yet"
    replies = [r for f in files for r in C.read_jsonl(f)]
    h = json.loads((T.DATA / "heldout_bases.json").read_text()); held = set(h["easy"]) | set(h["hard"])
    P1 = p1_rows()
    used = {f.stem for f in files}
    if "teacher_pairs" in used:
        assert {(r["base_id"], r["turn"]) for r in replies} <= set(P1), "train_pairs.jsonl changed after generation"
    sets, stat, sealed = build(replies, held, P1, AF.fill, RW.outcome_class)
    run = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    meta = {"commit": run("rev-parse", "--short", "HEAD"), "pairs": len(T.train_pairs()) if "teacher_pairs" in used else 0, "held": len(held)}
    for f, d in sets.items():
        for v, rs in d.items():
            write(T.DATA / f"{f}_{v}.jsonl", rs)
    stat["meta"] = meta; stat["teacher_files"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    stat["code_sha256"] = {n: hashlib.sha256((HERE.parent / "scoring" / n).read_bytes()).hexdigest() for n in ("auto_fields.py", "reward.py", "score_jobs.py")}
    stat["file_sha256"] = {f"{f}_{v}": hashlib.sha256((T.DATA / f"{f}_{v}.jsonl").read_bytes()).hexdigest() for f, d in sets.items() for v in d}
    (T.DATA / "data_counts.json").write_text(json.dumps(stat, indent=1) + "\n")
    (T.DATA / "data_card.md").write_text(card(sets, stat, meta), encoding="utf-8")
    old = os.umask(0o077); s = C.ROOT.parent / "private" / "sealed"; s.mkdir(parents=True, exist_ok=True)
    (s / "teacher_rates.json").write_text(json.dumps(sealed, indent=1) + "\n"); os.chmod(s / "teacher_rates.json", 0o600); os.umask(old)
    for k in ("replies_by_job", "successes_by_job", "targets_by_job_before_cap", "files", "dpo_A_rejected_class"):
        print(k, json.dumps(stat[k]))


if __name__ == "__main__":
    main()
