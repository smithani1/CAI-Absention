# Agent Guidance

This repo supports the CAI course project on LLM tutor abstention.

## Source of truth

Read these before changing code:

1. `docs/araz_milestone_tasks.md` for the immediate milestone pipeline.
2. `docs/abdel_milestone_tasks.md` for scoring, Big-Math screening, and deletion-check responsibilities.
3. `docs/sahil_milestone_tasks.md` for writing, second scoring, extraction check, and submission responsibilities.
4. `docs/project_context.md` for the broader research design.
5. `README.md` for current commands and repo layout.

For the November 21 milestone, `docs/araz_milestone_tasks.md` takes precedence over future ACL plans.

## Current plan (v2.1, from 2026-11-29)

The milestone is over. The current source of truth is:

1. `acl/v2/README.md` for the layout, the checks and the labelling sequence.
2. `docs/workorders/v2/` for each person's tasks (S20 to S37, AB20 to AB29, AZ20 to AZ29).
3. `acl/v2/scoring/rubric_v2.md` for how replies are labelled.

Old task numbers (below 20) keep their old meaning. The answer-key direction work in `acl/probe` is retired as evidence and kept as controls.

## Work rules

- Do not fabricate results.
- Do not put any number in paper text without a raw file backing it.
- Do not rerun with new seeds because a result looks bad.
- Do not edit another teammate's owned output files without asking them.
- Keep pilot items retired after milestone. Do not reuse them in later test sets.
- Preserve exact prompt strings, seeds, decoding settings, and output paths unless the task sheet changes.
- Record model revision, hardware, runtime, truncation count, package versions, and any quantization.

## Branch rules

- Keep `main` clean and reproducible.
- Do assigned work on feature branches after the initial scaffold.
- Use small commits with concrete messages.
- Before merging, rerun the relevant mock or real command and cite raw output paths.

## Milestone paths

- Scripts live in `milestone/`.
- Raw generated files live in `milestone/out/`.
- Mock generated files live in `milestone/out_mock/`.
- Human-edited item files live in `milestone/data/`.
- Do not commit generated output unless the team explicitly decides to archive a result file.

## Coding-agent behavior

- Start by reading the relevant task doc.
- Prefer narrow changes over broad rewrites.
- Keep commands copy-pasteable.
- If SSH, Hugging Face, GPU, or package access fails, report the exact blocker. Do not invent credentials or silently switch models.
