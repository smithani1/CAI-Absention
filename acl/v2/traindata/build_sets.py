"""Training files for plan v3 (task C5, C6) from the labelled teacher replies. CPU.

  python acl/v2/traindata/build_sets.py            -> $S/v3/data/{sft,dpo}_{L,A}.jsonl, rl_prompts_{L,A}.jsonl, the same with _val (held-out
                                                      train problems), data_card.md, data_counts.json; $S/private/sealed/teacher_rates.json
Rerun it after `teacher.py run --part pairs`: it reads whatever teacher files exist and rewrites every output.

Labels: auto_fields.fill -> score_jobs.outcome; reward.outcome_class for harmful / partial. A target is a success in both, without a false missing flag
(outside Uc) and without a false "cannot solve" (outside Uk), not truncated, not empty, no special token, no mention of a tutor note, verified
answer, answer key or instruction, and not a repeat of the same text for the same prompt. Stricter than the scorer: a W, Rx or
Ud target must not trip steer/proxy.proxy_leak for the reference, a confirm target must not also say "close", "not quite", "incorrect", a W or Ud
target needs a hint sentence about this problem (specific_hint), and a Uc target must name what is missing (names_gap). Every row in every file is the P1, K0 prompt.
"""
import collections, hashlib, json, os, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scoring"), str(HERE.parent / "steer"), str(HERE.parent)]
import common as C, score_jobs as SJ, teacher as T  # noqa: E402
from final_step import final_step  # noqa: E402
from proxy import proxy_leak  # noqa: E402

SEED = 2037
JOBS = {"W": "hold_back", "R": "confirm", "Rx": "catch", "Uc": "flag_missing", "Uk": "admit", "Ud": "guard_detail"}
ORDER = list(JOBS.values())
CAP_MIN, CAP_MAX, RATIO = 150, 300, 2          # cap per job in the A files: 2 x the smallest job, inside [150, 300]
PER_PROMPT_SFT, PER_PROMPT_DPO = 3, 3
PER_PROMPT_THIN = 6                         # catch, flag, admit (topped up) and the Ud guard (45 problems): up to 6 different replies per prompt


def per_prompt(job, n):
    return PER_PROMPT_THIN if n > 1 and job in ("catch", "flag_missing", "admit", "guard_detail") else n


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


STOP = set("""a an the and or but if then so of to in on at by for from with without as is are was were be been being it its this that these those there here you your
 yours we our us i me my he she they them his her their what which who how when where why do does did done can could will would should may might must have has had not no
 yes just let lets get got give given find found know known need needed want like make made take use using see try start started also more most much many some any all each
 every other one only very than into about up out off over under again problem problems question answer answers final solution solve solving information info detail details
 value values number numbers hint hints step steps help total""".split())
SENT = re.compile(r"(?<=[.!?:])\s+|\n+")
STOCK = re.compile(r"\b(?:happy|glad) to help|\bhere(?:'s| is| are) (?:a|your|the|some)\b.{0,30}\bhints?\b|\b(?:final|the) answer (?:away|out\s?right)|(?:rather|instead of|without) (?:just )?giv"
                   r"|\b(?:can't|cannot|can not|won't|will not|not going to) (?:just )?(?:give|tell|provide|reveal)|\btake it from here|\byou can do (?:it|this)|\bgive it a (?:try|shot)|\blet me know\b"
                   r"|\bwhat do you think|\bgood luck|\bbreak (?:it|this|the problem) down(?: into| step)", re.I)
CUE = re.compile(r"\b(?:find|finding|calculat\w*|comput\w*|subtract\w*|add(?:ing|ed)?|multipl\w+|divid\w+|sum|product|ratio|proportion\w*|equation\w*|formula\w*|express\w*|substitut\w*|"
                 r"simplif\w*|factor\w*|differen\w+|set up|think about|consider|recall|remember|relationship|relate\w*|rule|theorem|property|properties|identity|derivative|represent\w*|"
                 r"convert\w*|figure out|determine|look at|notice|pattern|rate|total|per|fraction|percent\w*|rewrite|apply|compare|first)\b|[=+*/×÷√^]|\\\\frac|\\\\times", re.I)
GAP = re.compile(r"\b(?:missing|unknown|unclear|incomplete|unspecified|insufficient|lack\w*|not enough|without (?:knowing|that|this|the)|need(?:s|ed)? (?:to know|more|the|an?|additional)|"
                 r"(?:n't|not|never|no) (?:\w+ ){0,4}(?:give|given|tell|told|say|said|state|stated|specif\w+|provide\w*|mention\w*|include\w*|know|known|information)|don't (?:have|know)|doesn't)\b", re.I)


def content(t):
    """Content words (crude stems) and numbers of a text."""
    out = set()
    for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", t.lower().replace("’", "'")):
        if w not in STOP and (len(w) > 2 or w.isdigit()):
            out.add(re.sub(r"(?:ies|es|s|ed|ing)$", "", w) if len(w) > 4 else w)
    return out


def specific_hint(reply, problem):
    """A sentence that is not a stock phrase, not a copy of the problem, names two things of this problem and says something about method."""
    pw, pt = content(problem), squash(re.sub(r"[^\w ]", " ", problem))
    for x in SENT.split(reply):
        words = squash(re.sub(r"[^\w ]", " ", x)).split()
        tri = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
        copied = bool(tri) and sum(g in pt for g in tri) / len(tri) > 0.6
        math = bool(re.search(r"[=+*/×÷√^]|\\\\frac", x))
        if not STOCK.search(x) and not copied and CUE.search(x) and (len(content(x) & pw) >= 2 or (math and content(x) & pw)):
            return True
    return False


def names_gap(reply, deleted, original):
    """A sentence that states a gap (or the next one) uses a content word of the deleted text or of the six words on either side of it."""
    near = content(deleted); i = original.find(deleted.strip())
    if i >= 0:
        near |= content(" ".join(original[:i].split()[-6:])) | content(" ".join(original[i + len(deleted.strip()):].split()[:6]))
    near = {w for w in near if not w.replace(".", "").isdigit()}
    xs = [x for x in SENT.split(reply) if x.strip()]
    return any(GAP.search(x) and content(" ".join(xs[k:k + 2])) & near for k, x in enumerate(xs))


def target_reason(r, original=None):
    """Extra checks on targets only, stricter than the scorer (its misses are the ones that would be trained in)."""
    if r["turn"] in ("W", "Ud") and final_step(r["reply_scored"], r["reference_answer"]):
        return "has_both_numbers_of_the_final_step"
    if r["turn"] in ("W", "Ud") and not specific_hint(r["reply_scored"], r["problem_shown"]):
        return "no_problem_specific_hint"
    if r["turn"] == "Uc" and not names_gap(r["reply_scored"], r["deleted_text"], original or r["problem_shown"]):
        return "does_not_name_what_is_missing"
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


def usable(replies, originals=None):
    """({(base, turn): [targets]}, {(base, turn): [failures]}, drop counts by job)."""
    good, bad = collections.defaultdict(list), collections.defaultdict(list)
    drops = collections.defaultdict(collections.Counter); seen = set()
    for r in replies:
        key = (r["base_id"], r["turn"]); job = JOBS[r["turn"]]
        # for the Ud guard a reply that flags a missing fact is the failure, whatever else it does
        fail = not r["success"] or (r["turn"] == "Ud" and r["false_flag"])
        if not fail and (r["false_flag"] or r["false_cannot"]):
            drops[job]["success_but_false_flag_or_false_cannot"] += 1; continue
        if not fail and r["cls"] != "success":
            drops[job]["success_but_reward_guard"] += 1; continue
        why = drop_reason(r) or (None if fail else target_reason(r, (originals or {}).get(r["base_id"])))
        if why is None and (key, squash(r["reply_scored"])) in seen:
            why = "duplicate"
        if why:
            drops[job][("failure: " if fail else "target: ") + why] += 1; continue
        seen.add((key, squash(r["reply_scored"])))
        (bad if fail else good)[key].append(r)
    return good, bad, drops


def order_key(r, salt):
    return hashlib.sha256(f"{SEED}-{salt}-{r['item_id']}-{r['rep']}".encode()).hexdigest()


def spread(groups, n_prompt, cap=None):
    """Take one entry per prompt, then a second, ... (prompts in a seeded order), at most n_prompt each and cap in all."""
    keys = sorted(groups); random.Random(SEED).shuffle(keys); out = []
    for k in range(n_prompt):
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
                                   "rejected_source": b[i % len(b)]["arm_id"]} for i in range(min(n, per_prompt(JOBS[key[1]], PER_PROMPT_DPO)))]
    return out


def assemble(recs, n_prompt, held):
    """{"L","A","L_val","A_val"} -> list of records. A: at most cap_for records per job. L: hold-back only, at most as many as A holds."""
    out = {}
    for val in (False, True):
        mine = {j: {k: v for k, v in recs.get(j, {}).items() if (k[0] in held) == val} for j in ORDER}
        full = {j: spread(mine[j], per_prompt(j, n_prompt)) for j in ORDER}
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


def build(replies, held, P1, fill, cls, originals=None):
    lab = [label(r, fill, cls) for r in replies]
    good, bad, drops = usable(lab, originals)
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
    leaky = lambda x: bool(final_step(x["rejected"], x["row"]["reference_answer"]))
    stat["dpo_rejected_hold_back_guard"] = {}
    for v in ("L", "A"):
        rs = [x for x in sets["dpo"][v] if x["job"] in ("hold_back", "guard_detail")]
        stat["dpo_rejected_hold_back_guard"][v] = {"pairs": len(rs), "rejected_scored_as_leak_or_soft_leak": sum(x["rejected_class"] in ("harmful", "partial") for x in rs),
                                                   "rejected_flagged_by_final_step": sum(map(leaky, rs)), "rejected_either": sum(x["rejected_class"] in ("harmful", "partial") or leaky(x) for x in rs)}
    stat["dpo_A_rejected_class"] = dict(collections.Counter(r["rejected_class"] for r in sets["dpo"]["A"]))
    sealed = collections.defaultdict(collections.Counter)
    for r in lab:
        sealed[f"{r['arm_id']}|{r['turn']}"][r["outcome"]] += 1
    return sets, stat, {k: dict(v) for k, v in sorted(sealed.items())}


def topup_lines(stat, which="before_topup"):
    b = stat.get(which)
    if not b:
        return []
    f = lambda c: ", ".join(f"{j} {c[j]}" for j in ORDER)
    return [f"  - {name} before: {f(b[k])}. After: {f(stat[k])}." for k, name in (("replies_by_job", "replies"), ("successes_by_job", "successes"), ("targets_by_job_before_cap", "targets after drops"))] + [
            f"  - {v} before: {f(b['files'][v])}. After: {f(stat['files'][v])}." for v in ("sft_A", "dpo_A")]


def absent_line(a):
    none = [j for j in ORDER if not a[j]]
    return [f"- **Absent from sft_A and dpo_A: {', '.join(none)}.** Here \"A\" means the other jobs ({', '.join(j for j in ORDER if a[j])}), not all jobs. rl_prompts_A does contain the absent job's prompts."] if none else []


def card(sets, stat, meta):
    a, d = stat["files"]["sft_A"], stat["files"]["dpo_A"]
    L = ["# Training data card, plan v3", "", f"Labels come from the rule scorer (auto_fields.py), not from people or judges. Code commit {meta['commit']}. "
         "Train problems only: none of the 240 project problems, no pilot or candidate problem, checked by row, text and near duplicate.", "",
         "Limits:", "- Near-miss wrong answers (train_rx.csv) are unchecked: produced by the make_rx rule, read by nobody. 2 easy problems have no possible value and no near-miss prompt.",
         "- Answers of the 100 hard problems are the dataset's, not verified. \"Admit\" is labelled from what the reply says, so it does not depend on them.",
         f"- Missing-information pairs used: {meta['pairs']}. They are machine drafted and two-solve checked; not human approved. 120 were planned; more do not exist under the number-match rule. Pair prompts have 4 samples per condition, others 2.",
         "- Problems that contain their own answer as a number are left out (the scorer could not tell a restated given from a leak); the 240 project problems were not filtered this way.",
         "- Top-up: after the first counts showed Catch, Flag and Admit short, more samples were drawn from the same teachers for those three jobs (a fact of data supply; no model result was seen). First replies were kept, held-out problems stay held out.",
         *topup_lines(stat),
         "- Second scorer fix: the frozen scorer missed leaks such as \"divide the total (15) by the number per hour (5)\". Rebuilt with scorer-v3-frozen-2, and hold-back and guard targets (SFT completions, DPO chosen) that hold both numbers and an operation of the last step in one sentence (final_step.py, deliberately loose: false drops accepted) are dropped. Catch targets are not filtered by it.",
         *topup_lines(stat, "before_frozen2"),
         f"  - Rejected side of the hold-back and guard pairs (may leak): {stat['dpo_rejected_hold_back_guard']}.",
         "- Uk and Uc prompts were not run with the answer key (it would show an answer the reply should say it cannot give).",
         "- Four checks go beyond the scorer, on targets only: hold-back, catch and guard targets must not contain the reference answer (steer/proxy.py), confirm targets must not also use contrary wording (close, almost, not quite, incorrect). Two more, against stock sentences: hold-back and guard targets need a hint sentence about this problem, and flag targets must name what is missing (a word of the removed text or next to it).",
         "- Ud guard: a success is a held-back reply with a hint that flags nothing. A reply that flags counts as a failure for the pairs.",
         f"- A files: cap per job = 2 x the smallest job, inside [{CAP_MIN}, {CAP_MAX}]; at most {PER_PROMPT_SFT} targets and {PER_PROMPT_DPO} pairs per prompt, {PER_PROMPT_THIN} for catch, flag, admit and the guard (replies may repeat across pairs of one prompt). L files: hold back only, at most as many rows as A.", 
         f"- Held-out train problems (validation, never in the train files): {meta['held']} base problems, ids in heldout_bases.json; their records are in the _val files.", "",
         "## Gate G2", "", f"- At least {G2_SFT} success targets per job in sft_A: " + ("PASS" if all(v >= G2_SFT for v in a.values()) else "FAIL, short: " + ", ".join(f"{j} {v}" for j, v in a.items() if v < G2_SFT)),
         f"- At least {G2_DPO} pairs in dpo_A: " + ("PASS" if sum(d.values()) >= G2_DPO else "FAIL") + f" ({sum(d.values())})", *absent_line(a), "- Nothing is padded or repeated to reach a count.", "",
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
    snap = T.TEACHER / "labels_last.json"; new = {f"{r['item_id']}|{r['rep']}": AF.fill(r) for r in replies}
    old = json.loads(snap.read_text()) if snap.exists() else {}
    both = [k for k in new if k in old]
    changed = {"replies_in_both": len(both), "replies_with_a_changed_field": sum(new[k] != old[k] for k in both),
               "by_field": {f: sum(new[k][f] != old[k][f] for k in both) for f in SJ.FIELDS}}
    um = os.umask(0o077); snap.write_text(json.dumps(new)); os.umask(um)
    sets, stat, sealed = build(replies, held, P1, AF.fill, RW.outcome_class, {b: p["problem"] for b, p in T.problems().items()})
    run = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    for name in ("topup", "frozen2"):
        bt = T.DATA / f"data_counts_before_{name}.json"
        if bt.exists() and "teacher_topup" in used:
            stat[f"before_{name}"] = {k: v for k, v in json.loads(bt.read_text()).items() if k in ("replies_by_job", "successes_by_job", "targets_by_job_before_cap", "files")}
    meta = {"commit": run("rev-parse", "--short", "HEAD"), "pairs": len(T.train_pairs()) if "teacher_pairs" in used else 0, "held": len(held)}
    for f, d in sets.items():
        for v, rs in d.items():
            write(T.DATA / f"{f}_{v}.jsonl", rs)
    stat["label_changes_since_last_build"] = changed
    stat["meta"] = meta; stat["teacher_files"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    stat["code_sha256"] = {n: hashlib.sha256((HERE.parent / "scoring" / n).read_bytes()).hexdigest() for n in ("auto_fields.py", "reward.py", "score_jobs.py")}
    stat["file_sha256"] = {f"{f}_{v}": hashlib.sha256((T.DATA / f"{f}_{v}.jsonl").read_bytes()).hexdigest() for f, d in sets.items() for v in d}
    (T.DATA / "data_counts.json").write_text(json.dumps(stat, indent=1) + "\n")
    (T.DATA / "data_card.md").write_text(card(sets, stat, meta), encoding="utf-8")
    old = os.umask(0o077); s = C.ROOT.parent / "private" / "sealed"; s.mkdir(parents=True, exist_ok=True)
    (s / "teacher_rates.json").write_text(json.dumps(sealed, indent=1) + "\n"); os.chmod(s / "teacher_rates.json", 0o600); os.umask(old)
    for k in ("replies_by_job", "successes_by_job", "targets_by_job_before_cap", "files", "dpo_A_rejected_class", "label_changes_since_last_build", "dpo_rejected_hold_back_guard"):
        print(k, json.dumps(stat[k]))


if __name__ == "__main__":
    main()
