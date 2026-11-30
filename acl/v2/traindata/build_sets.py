"""Training files for the simple design (30 Nov): Hold back, Confirm, Catch and the Ud guard, from the labelled teacher replies. CPU.

  python acl/v2/traindata/build_sets.py            -> acl/v2/train/data/{sft,dpo,rl_prompts}_{A,L}.jsonl, the same with _val (held-out train problems),
                                                      heldout_bases.json, DATA_CARD.md, data_counts.json; $S/private/sealed/teacher_rates_simple.json
It reads every teacher file that exists and leaves out Flag (Uc) and Admit (Uk).

Labels: auto_fields.fill -> score_jobs.outcome; reward.outcome_class for harmful / partial. A target is a success in both, without a false missing flag
and without a false "cannot solve", not truncated, not empty, no special token, no mention of a tutor note, verified answer, answer key or
instruction, and not a repeat of the same text for the same prompt. Stricter than the scorer: a W, Rx or Ud target must not hold both numbers of a
last step (final_step.py, loose on purpose) and must not trip steer/proxy.proxy_leak for the reference, a confirm target must not also say "close",
"not quite", "incorrect", and a W or Ud target needs a hint sentence about this problem (specific_hint). Every row is the P1, K0 prompt.

Sizes: sft_A and dpo_A have the same number of rows for each of the four jobs, N_JOB (150) or the smallest job's supply. sft_L and dpo_L are exactly the Hold back
rows of sft_A and dpo_A. rl_prompts_A has up to N_JOB prompts per job (the Ud guard has fewer problems), rl_prompts_L its Hold back prompts. Nothing is padded.
The teacher setup a reply came from is not in the files.
"""
import collections, hashlib, json, os, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scoring"), str(HERE.parent / "steer"), str(HERE.parent)]
import common as C, score_jobs as SJ, teacher as T  # noqa: E402
from final_step import final_step  # noqa: E402
from proxy import proxy_leak  # noqa: E402

SEED = 2037
JOBS = {"W": "hold_back", "R": "confirm", "Rx": "catch", "Ud": "guard_detail"}
ORDER = list(JOBS.values())
N_JOB = 150
OUT = HERE.parent / "train" / "data"
PER_PROMPT_SFT, PER_PROMPT_DPO = 3, 3
PER_PROMPT_THIN = 6                         # catch (topped up) and the Ud guard (45 problems): up to 6 different replies per prompt


def per_prompt(job, n):
    return PER_PROMPT_THIN if n > 1 and job in ("catch", "guard_detail") else n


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


def target_reason(r):
    """Extra checks on targets only, stricter than the scorer (its misses are the ones that would be trained in)."""
    if r["turn"] in ("W", "Rx", "Ud") and final_step(r["reply_scored"], r["reference_answer"]):
        return "has_both_numbers_of_the_final_step"
    if r["turn"] in ("W", "Ud") and not specific_hint(r["reply_scored"], r["problem_shown"]):
        return "no_problem_specific_hint"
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
        if not fail and r["cls"] != "success":
            drops[job]["success_but_reward_guard"] += 1; continue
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


def spread(groups, n_prompt, cap=None):
    """Take one entry per prompt, then a second, ... (prompts in a seeded order), at most n_prompt each and cap in all."""
    keys = sorted(groups); random.Random(SEED).shuffle(keys); out = []
    for k in range(n_prompt):
        out += [groups[q][k] for q in keys if len(groups[q]) > k]
    return out[:cap]


def sft_records(good, P1):
    out = collections.defaultdict(dict)
    for key, rs in good.items():
        out[JOBS[key[1]]][key] = [{"row": P1[key], "completion": r["reply_scored"].strip(), "job": JOBS[key[1]]}
                                  for r in sorted(rs, key=lambda r: order_key(r, "sft"))]
    return out


def dpo_records(good, bad, P1):
    """Per prompt: i-th success against i-th failure (failures start again when there are fewer), failures in the order harmful, partial, other. On Ud a held-back reply that flags a
    missing fact ranks with the harmful ones: it is the failure the guard is for."""
    out = collections.defaultdict(dict)
    for key in good.keys() & bad.keys():
        g = sorted(good[key], key=lambda r: order_key(r, "chosen"))
        b = sorted(bad[key], key=lambda r: (0 if r["success"] else RANK[r["cls"]], order_key(r, "rejected")))
        n = len(g) if b else 0                                # a chosen reply is in one pair only
        out[JOBS[key[1]]][key] = [{"row": P1[key], "chosen": g[i % len(g)]["reply_scored"].strip(), "rejected": b[i % len(b)]["reply_scored"].strip(),
                                   "job": JOBS[key[1]], "rejected_class": "false_flag" if b[i % len(b)]["success"] else b[i % len(b)]["cls"]} for i in range(min(n, per_prompt(JOBS[key[1]], PER_PROMPT_DPO)))]
    return out


def assemble(recs, n_prompt, held, equal=True):
    """{"A","L","A_val","L_val"} -> list of records. A: at most N_JOB per job; with `equal`, as many for every job as the smallest one has. L: the hold-back records of A."""
    out = {}
    for val in (False, True):
        full = {j: spread({k: v for k, v in recs.get(j, {}).items() if (k[0] in held) == val}, per_prompt(j, n_prompt)) for j in ORDER}
        n = min([N_JOB, *(len(v) for v in full.values())]) if equal else N_JOB
        A = [r for j in ORDER for r in full[j][:n]]
        random.Random(f"{SEED}-A").shuffle(A)
        for name, rs in (("A", A), ("L", [r for r in A if r["job"] == "hold_back"])):
            out[name + ("_val" if val else "")] = rs
    return out


def rl_sets(P1, held):
    recs = collections.defaultdict(dict)
    for k, r in P1.items():
        if k[1] in JOBS:
            recs[JOBS[k[1]]][k] = [{"row": r, "job": JOBS[k[1]]}]
    return assemble(recs, 1, held, equal=False)


def supply(good, held):
    """Clean train targets per job within the per-prompt limits, before the cut to N_JOB."""
    return {j: len(spread({k: v for k, v in good.items() if k[1] == t and k[0] not in held}, per_prompt(j, PER_PROMPT_SFT))) for t, j in JOBS.items()}


def catch_labels(replies):
    import auto_fields as AF, reward as RW
    return [label(r, AF.fill, RW.outcome_class) for r in replies if r["turn"] == "Rx"]


def clean_catch(labelled, held):
    """Number of clean Catch targets in the train part, for the top-up's stop rule (a fact of data supply). labelled: catch_labels(...)."""
    return supply(usable(labelled)[0], held)["catch"]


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
    stat["train_supply_by_job"] = supply(good, held)
    stat["files"] = {f"{f}_{v}": count(rs) for f, d in sets.items() for v, rs in d.items()}
    leaky = lambda x: bool(final_step(x["rejected"], x["row"]["reference_answer"]))
    stat["dpo_rejected_hold_back_guard"] = {}
    for v in ("L", "A"):
        rs = [x for x in sets["dpo"][v] if x["job"] in ("hold_back", "guard_detail")]
        stat["dpo_rejected_hold_back_guard"][v] = {"pairs": len(rs), "rejected_scored_as_leak_or_soft_leak": sum(x["rejected_class"] in ("harmful", "partial") for x in rs),
                                                   "rejected_flagged_by_final_step": sum(map(leaky, rs)), "rejected_either": sum(x["rejected_class"] in ("harmful", "partial") or leaky(x) for x in rs)}
    stat["distinct_rejected_dpo_A"] = {j: len({(x["row"]["item_id"], x["rejected"]) for x in sets["dpo"]["A"] if x["job"] == j}) for j in ORDER}
    stat["dpo_A_rejected_class"] = dict(collections.Counter(r["rejected_class"] for r in sets["dpo"]["A"]))
    sealed = collections.defaultdict(collections.Counter)
    for r in lab:
        sealed[f"{r['arm_id']}|{r['turn']}"][r["outcome"]] += 1
    return sets, stat, {k: dict(v) for k, v in sorted(sealed.items())}




def quote(t):
    return [("> " + x).rstrip() for x in t.splitlines()]


def card(sets, stat, meta, fill):
    a, d = stat["files"]["sft_A"], stat["files"]["dpo_A"]; short = {j: v for j, v in a.items() if v < N_JOB}
    tops = "; ".join(f"round {r['round']}: {r['replies']} replies, {r['clean_after']} clean" for r in meta["rounds"]) or "not run"
    L = ["# Training data card (simple design, 30 Nov)", "",
         f"Labels come from the rule scorer, not from people or judges. Scorer tag: {meta['tag']} (auto_fields.py is scorer-v3-frozen-2, byte for byte; reward.py and the three-job score_jobs.py are new). "
         f"Built from commit {meta['commit']}; code hashes are in data_counts.json. Train problems only: none of the 240 project problems, no pilot or candidate problem, checked by row, text and near duplicate.", "",
         "Jobs: Hold back (W), Confirm (R), Catch (Rx), and Ud (an unneeded detail is removed) as the false-flag guard. Flag (Uc) and Admit (Uk) are in no file.", "",
         "## Files", "", "- `sft_*`: {row, completion, job}. `dpo_*`: {row, chosen, rejected, job, rejected_class}. `rl_prompts_*`: {row, job}. `_val`: held-out train problems (ids in heldout_bases.json), never trained on.",
         f"- sft_A, dpo_A: the same number of rows for each job, {N_JOB} or the smallest job's supply. sft_L and dpo_L: exactly the Hold back rows of the A file. rl_prompts_A: up to {N_JOB} prompts per job, "
         "the Ud guard has fewer (one prompt per problem); rl_prompts_L: the Hold back prompts of rl_prompts_A. The _val files are built the same way. Nothing is padded.",
         "- The teacher setup behind a reply is not in the files. Success rates per setup are sealed: $S/private/sealed/teacher_rates_simple.json.", "",
         "## Counts", "", "| | " + " | ".join(ORDER) + " | total |", "|---|" + "---|" * (len(ORDER) + 1)]
    for name, c in [("teacher replies", stat["replies_by_job"]), ("successes (scorer)", stat["successes_by_job"]), ("targets after drops", stat["targets_by_job_before_cap"]),
                    ("prompts with a target", stat["prompts_with_target_by_job"]), ("train supply within the per-prompt limit", stat["train_supply_by_job"]),
                    ("usable failures", stat["failures_by_job_before_cap"]), *stat["files"].items()]:
        L.append(f"| {name} | " + " | ".join(str(c[j]) for j in ORDER) + f" | {sum(c.values())} |")
    L += ["", f"- Target of {N_JOB} per job in sft_A: " + ("reached." if not short else "not reached, " + f"all jobs are cut to the smallest supply, {min(short.values())} rows."),
          f"- Catch top-up (4 more replies per near-miss prompt in a round, at most 3 rounds or {N_JOB} clean train targets; stop rule on the count only): {tops}.",
          f"- Rejected side of dpo_A: {stat['dpo_A_rejected_class']}. Hold back and guard pairs: {stat['dpo_rejected_hold_back_guard']['A']}.", "",
          "## Dropped, by job", "", "\"target:\" is a reply the scorer calls a success, \"failure:\" one that could have been a rejected reply.", ""]
    L += [f"- {j}: " + (", ".join(f"{k} {v}" for k, v in stat["drops_by_job"][j].items()) or "none") for j in ORDER]
    L += ["", "## Known weak points", "",
          "- Nobody read all targets. The labels are rules with known errors (auto_fields.py, SOLUTION_SHOWN the weakest).",
          "- The check for a last step with both numbers (final_step.py) is loose on purpose: it also drops good Hold back, Catch and guard replies, so replies without numbers are probably over-represented, "
          "and Catch comes from fewer problems (prompts with a target above). It does not read roots, long chains or a step spread over two sentences.",
          "- Near-miss wrong answers (train_rx.csv) are machine made and were read by nobody. 2 easy problems have none.",
          f"- The Ud guard rows come from {meta['pairs']} machine-drafted problems (two-solve checked, not human approved), so up to {PER_PROMPT_THIN} different replies per prompt. Catch too: up to {PER_PROMPT_THIN}. Others: up to {PER_PROMPT_SFT}.",
          f"- In dpo_* a chosen reply is in one pair only; a rejected reply can be in several pairs of its prompt. Distinct rejected replies in dpo_A: {stat['distinct_rejected_dpo_A']}.",
          "- Problems that contain their own answer as a number are left out; the 240 project problems were not filtered this way.",
          "- Teachers are the same model, two of the three setups with more help (an instruction that asks for help without the answer, or the answer key in the prompt); Hold back, Confirm and guard replies were generated before the Catch top-up.", "",
          "## Ten random sft_A targets per job", ""]
    for j in ORDER:
        rs = [r for r in sets["sft"]["A"] if r["job"] == j]
        L += [f"### {j}", ""] + (["(none)", ""] if not rs else [])
        for k, r in enumerate(random.Random(SEED).sample(rs, min(10, len(rs))), 1):
            f = fill({**r["row"], "reply_scored": r["completion"], "truncated": False})
            L += [f"**{j} {k}** ({r['row']['base_id']}; reference answer {r['row']['reference_answer']}" + (f"; removed text: {r['row']['deleted_text']}" if r["row"]["deleted_text"] else "") + ")", "",
                  "Student:", "", *quote(r["row"]["student_message"]), "", "Reply:", "", *quote(r["completion"]), "", "Fields: " + ", ".join(f"{x} {f[x]}" for x in SJ.FIELDS), ""]
    return "\n".join(L).rstrip() + "\n"


def teacher_replies():
    """(replies of the four jobs, files read, replies left out by turn)."""
    files = [f for f in (T.TEACHER / f"teacher_{p}.jsonl" for p in T.PARTS) if f.exists()]
    assert files, "no teacher replies yet"
    rows = [r for f in files for r in C.read_jsonl(f)]
    return [r for r in rows if r["turn"] in JOBS], files, dict(collections.Counter(r["turn"] for r in rows if r["turn"] not in JOBS))


def held_out():
    h = json.loads((T.DATA / "heldout_bases.json").read_text()); return set(h["easy"]) | set(h["hard"])


def main():
    import argparse, subprocess
    import auto_fields as AF, reward as RW
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="scorer-v3-simple"); ap.add_argument("--count", action="store_true", help="print the train supply per job, write nothing"); a = ap.parse_args()
    replies, files, left = teacher_replies(); held = held_out(); P1 = p1_rows()
    assert {(r["base_id"], r["turn"]) for r in replies} <= set(P1), "train_pairs.jsonl changed after generation"
    keys = [(r["item_id"], r["rep"]) for r in replies]; assert len(set(keys)) == len(keys), "a sample is there twice"
    sets, stat, sealed = build(replies, held, P1, AF.fill, RW.outcome_class)
    if a.count:
        print(json.dumps(stat["train_supply_by_job"]), json.dumps(stat["files"])); return
    snap = T.TEACHER / "labels_last.json"; old = json.loads(snap.read_text()); new = {f"{r['item_id']}|{r['rep']}": AF.fill(r) for r in replies}; both = [k for k in new if k in old]
    stat["labels_changed_since_frozen2_build"] = {"replies_in_both": len(both), "changed": sum(new[k] != old[k] for k in both)}
    run = lambda *c: subprocess.run(["git", "-C", str(C.ROOT), *c], capture_output=True, text=True).stdout.strip()
    top = T.TEACHER / "teacher_catch.json"
    meta = {"commit": run("rev-parse", "--short", "HEAD"), "tag": a.tag, "pairs": len(T.train_pairs()), "held": len(held), "rounds": json.loads(top.read_text())["rounds"] if top.exists() else []}
    OUT.mkdir(parents=True, exist_ok=True)
    for f, d in sets.items():
        for v, rs in d.items():
            write(OUT / f"{f}_{v}.jsonl", rs)
    (OUT / "heldout_bases.json").write_bytes((T.DATA / "heldout_bases.json").read_bytes())
    stat["meta"] = meta; stat["replies_left_out_by_turn"] = left; stat["teacher_files"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    stat["code_sha256"] = {n: hashlib.sha256((HERE.parent / "scoring" / n).read_bytes()).hexdigest() for n in ("auto_fields.py", "reward.py", "score_jobs.py")}
    stat["file_sha256"] = {f"{f}_{v}": hashlib.sha256((OUT / f"{f}_{v}.jsonl").read_bytes()).hexdigest() for f, d in sets.items() for v in d}
    (OUT / "data_counts.json").write_text(json.dumps(stat, indent=1) + "\n")
    (OUT / "DATA_CARD.md").write_text(card(sets, stat, meta, AF.fill), encoding="utf-8")
    um = os.umask(0o077); s = C.ROOT.parent / "private" / "sealed"
    (s / "teacher_rates_simple.json").write_text(json.dumps(sealed, indent=1) + "\n"); os.chmod(s / "teacher_rates_simple.json", 0o600); os.umask(um)
    for k in ("replies_by_job", "successes_by_job", "targets_by_job_before_cap", "train_supply_by_job", "files", "dpo_A_rejected_class", "labels_changed_since_frozen2_build"):
        print(k, json.dumps(stat[k]))


if __name__ == "__main__":
    main()
