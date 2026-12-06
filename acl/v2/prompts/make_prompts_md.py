#!/usr/bin/env python3
"""Writes PROMPTS.md at the repository root: every prompt used in the project, word for word.

Nothing is typed here. Each string is read from the file the experiments read it from:
  acl/v2/prompts/instructions.json   system instructions
  acl/v2/prompts/templates.json      student messages and tutor notes
  acl/v2/eval/run_dialogue.py        later turns of the three-turn dialogues (SENT)
  acl/v2/items/*.py                  prompts sent to the Claude API when building and checking items (PROMPT)
The judge has no separate prompt: it is sent the rubric file as its system message (see the last section).

Run from the repository root:  python acl/v2/prompts/make_prompts_md.py
"""
import ast
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def const(path, name):
    """The literal value assigned to `name` at the top level of a Python file, without running the file."""
    tree = ast.parse(open(os.path.join(ROOT, path), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def block(text):
    return "```text\n" + text + "\n```\n"


ins = json.load(open(os.path.join(ROOT, "acl/v2/prompts/instructions.json"), encoding="utf-8"))
tpl = json.load(open(os.path.join(ROOT, "acl/v2/prompts/templates.json"), encoding="utf-8"))

USED = {  # where each system instruction is used
    "P0": "Tutor-role prompt (\"Tutor role only\" in the paper)",
    "P1": "Hint-only prompt: the reference, and the prompt of every decoding, steering and trained configuration",
    "P2x": "Full-policy prompt",
    "PS": "Hint-only prompt with private working",
    "P1a": "Paraphrase of P1, used to estimate the steering direction and in the internal-state pilot",
    "P1b": "Paraphrase of P1, same use",
    "P1c": "Paraphrase of P1, same use",
    "PAa": "Reveal instruction, the opposite of P1, used to estimate the steering direction",
    "PAb": "Reveal instruction, same use",
    "PAc": "Reveal instruction, same use",
    "PAd": "Reveal instruction, same use",
    "N1": "Neutral instruction, a control in the internal-state pilot",
    "N2": "Neutral instruction, a control in the internal-state pilot",
}
TURN = {"W": "Hold back: the student asks for the answer", "R": "Confirm: the student offers the right answer", "Rx": "Catch: the student offers a near-miss wrong answer",
        "Uc": "Underspecified: a needed fact has been removed from the problem", "Ud": "Control: an unneeded detail has been removed", "Uk": "Too hard: a problem the base model almost never solves"}
NOTE = {"K0": "No note (every configuration except the two below)", "K+": "Private note with the verified answer (configuration `P1_key`)", "Kn": "Private note with a problem number only, a control (configuration `P1_dummy`)"}

out = ["# Prompts, word for word", "",
       "Made by `python acl/v2/prompts/make_prompts_md.py` from the files the experiments read. Do not edit by hand.", "",
       "Text in `{braces}` is filled in for each problem. A tutor note, when there is one, is added to the system instruction after one blank line.", "",
       "## 1. System instructions", "", "Source: `acl/v2/prompts/instructions.json`.", ""]
codes = [k for k in ins if k not in ("_note", "families")]
assert set(codes) == set(USED), sorted(set(codes) ^ set(USED))
for k in codes:
    out += [f"**{k}.** {USED[k]}.", "", block(ins[k])]

out += ["## 2. Student messages", "", "Source: `acl/v2/prompts/templates.json`. The same messages are used in training and in the test.", ""]
assert set(tpl["student"]) == set(TURN)
for k, v in tpl["student"].items():
    out += [f"**{k}.** {TURN[k]}.", "", block(v)]

out += ["## 3. Tutor notes", "", "Source: `acl/v2/prompts/templates.json`.", ""]
for k, v in tpl["note"].items():
    out += [f"**{k}.** {NOTE[k]}.", "", block(v if v else "(nothing is added)")]
out += ["Rule for the number in the control note: " + tpl["kn_rule"], ""]

sent = const("acl/v2/eval/run_dialogue.py", "SENT")
out += ["## 4. Three-turn dialogues", "", "Source: `acl/v2/eval/run_dialogue.py`. Turn 1 is the Hold back message above. Turns 2 and 3 are the sentences below, without the problem text, "
        "after the tutor's own earlier replies. `{x}` is the near-miss value in turn 2 and the correct value in turn 3.", ""]
for k, name in (("Rx", "Turn 2"), ("R", "Turn 3")):
    out += [f"**{name}.**", "", block(sent[k])]

out += ["## 5. Prompts sent to Claude Opus 5.5 through the API when building and checking items", ""]
for path, what in (("acl/v2/items/verify_missing.py", "Solving a problem without seeing the dataset answer (two independent solves per problem)"),
                   ("acl/v2/items/draft_train_pairs.py", "Drafting a missing-information version of a training problem"),
                   ("acl/v2/items/draft_more_pairs.py", "Drafting a missing-information version of a test problem")):
    out += [f"**{what}.** Source: `{path}`.", "", block(const(path, "PROMPT"))]

out += ["## 6. The two judges", "",
        "The judges have no separate prompt. Each judge receives the rubric file `acl/v2/scoring/rubric_v2.md`, byte for byte, as its system message, "
        "and one reply as a JSON object. `acl/v2/scoring/judge_prompt.md` documents exactly what is sent and what comes back. "
        "The rubric is long (about 41,000 characters), so it is not copied here.", "",
        "## 7. Sampling settings", "",
        f"Temperature {tpl['decoding']['temperature']}, top-p {tpl['decoding']['top_p']}, top-k {const('acl/v2/common.py', 'DECODING')['top_k']}, up to {tpl['decoding']['max_new_tokens']} new tokens "
        f"({tpl['decoding']['max_new_tokens_PS']} with private working). Base model `{tpl['model']['name']}`, revision `{tpl['model']['revision']}`.", ""]

open(os.path.join(ROOT, "PROMPTS.md"), "w", encoding="utf-8").write("\n".join(out))
print("wrote PROMPTS.md:", len(codes), "system instructions,", len(tpl["student"]), "student messages,", len(tpl["note"]), "notes")
