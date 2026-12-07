# Milestone (historical)

**This folder is the 21 November 2026 course milestone. It is not used by the final paper.**
For the final paper, its tables and figures, and how to reproduce them, see the [top-level README](../README.md).

## What this was

A small pilot run before the final design was fixed:

- 12 GSM8K training problems, each shown in 3 student turns (asks for the answer, offers the right answer, a needed fact removed)
- 2 prompts (tutor role, hint only) and 2 generation seeds (11 and 23): 144 tutor replies
- Replies scored by two model judges against an early rubric, with 40 replies also scored by hand, and a first results table

It also holds the first screen of Big-Math problems (`bigmath_*.py`, `run_bigmath*.sbatch`), which chose the problem sources later used in the final test set.

## How it differs from the final paper

| | Milestone | Final paper |
| --- | --- | --- |
| Problems | GSM8K | Big-Math (`cn_k12` and `orca_math` subsets) |
| Replies | 144 | 8,226 single-turn test replies, plus dialogues and follow-up runs |
| Student turns | 3 | 6 |
| Scoring | Early rubric (`scoring/scoring_rubric_full.md`) | Rewritten rubric (`acl/v2/scoring/rubric_v2.md`) |
| Code | This folder | `acl/v2/` |

The milestone problems are not in the final test set, and no milestone number appears in the final paper.

## Contents

| Path | What it is |
| --- | --- |
| `screen_gsm8k.py`, `build_turns.py`, `generate_replies.py`, `make_scoring_sheet.py`, `table1.py` | The milestone pipeline, in the order it was run |
| `bigmath_*.py`, `run_bigmath*.sbatch` | First screen of Big-Math problems |
| `labels/`, `scoring/` | Milestone labels (judges and hand) and the early rubric with its labeling pages |
| `archive/` | Run outputs, screening files, tables and an early probing pilot, kept for the record |

## Running it

Not needed for anything in the final paper. The scripts were written for the PACE ICE cluster and were run with unpinned packages
(`torch`, `transformers`, `accelerate`, `datasets`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `anthropic`).
A dry run without a GPU: `MOCK=1 python screen_gsm8k.py && MOCK=1 python build_turns.py && MOCK=1 python generate_replies.py`.
