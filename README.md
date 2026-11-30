# CAI-Absention

Course project on LLM tutors (Sahil, Abdel, Araz). Model: Llama-3.1-8B-Instruct.

## The project now (plan v3, from 30 November 2026)

A tutor has several jobs: hold back the answer when asked for it, confirm a right answer, catch a wrong one, flag a missing fact, and admit that a problem is too hard. We compare fixes (prompting, steering, ReFT, SFT, DPO, GRPO, PPO, and a published RL tutor) and ask:

1. Which fix best produces each behaviour?
2. What does a fix aimed at one behaviour cost the others?
3. Do steering and ReFT carry over to tutoring, and do trained fixes move the model's internal state the same way?

Read in this order: `docs/plan_v3/01_PLAN_v3_shared.md` (wins over every other document), `docs/plan_v3/WHAT_WE_RAN.md` (earlier results and what failed), your two files `docs/plan_v3/WP1_*` and `WP2_*`, then `AGENTS.md`.

## Folder layout

| Path | What it is |
| --- | --- |
| `docs/plan_v3/` | Shared plan, work plans, what we ran, run-cards |
| `acl/v2/common.py` | Prompt rows, decoding, seeds, reply schema. Every prompt goes through it |
| `acl/v2/prompts/`, `acl/v2/items/` | Instructions, templates, splits, near-miss values, missing-information pairs |
| `acl/v2/eval/` | Evaluation set, arm files (`arms/<arm_id>.yaml`), `run_arm.py` |
| `acl/v2/scoring/` | Rubric, `score_jobs.py`, rule-based scorer and reward |
| `acl/v2/labels/`, `acl/v2/judges/` | Blind sheets, agreement, judge runner |
| `acl/v2/steer/`, `acl/v2/vectors/`, `acl/v2/pilot/` | Steering hooks, withhold vector, dev pilot (E3 to E9) |
| `acl/v2/paper/` | Signed predictions and amendments. Do not edit |
| `acl/v2/tests/` | Tests, run before every merge |
| `acl/probe`, `acl/gen`, `acl/items`, `acl/screen`, `acl/steer` | Batches 1 to 4. Kept as background; `acl/v2` imports a few of these files |
| `milestone/` | The November milestone pipeline (`milestone/HANDOFF.md`) |

Parts of `acl/v2/eval` and the scorer arrive with the v3 branches. Not in git: model states, adapters, training data, replies, sealed outputs, label keys.

## Set up and check

```
pip install -r requirements.txt
python acl/v2/check_layout.py                              # prints: layout ok
for t in acl/v2/tests/test_*.py acl/steer/test_steer.py; do python $t || echo FAILED $t; done
```

The layout check needs only the standard library; some tests need numpy, torch, transformers and the offline Llama tokenizer. Generation needs the Llama weights and one GPU.

On PACE, load the model offline from the shared cache:

```
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## Run one arm

An arm is a yaml file in `acl/v2/eval/arms/` with these fields: `arm_id`, `base_model`, `revision`, `instruction` (a code from `instructions.json`), `note`, `lora` (path or null), `reft` (path or null), `steering` (null, or `vector`, `layer`, `coef`, `scheme`, `gate`), `guidance_scale`, `output_gate`, `max_new_tokens`.

```
python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/<arm_id>.yaml --prompts dev --seed 11 --out <folder outside the repo>/<arm_id>_s11.jsonl
```

`--prompts` is `eval`, `dev` or a prompt file. Use `dev` for choosing settings. `eval` is run once per final setting, its output goes to a sealed folder, and nobody scores or tabulates it before the judge pipeline is validated. Replies use the shared schema plus `arm_id`; they are not committed.

## Rules

- No number without a raw file. No reruns with new seeds because a result looks bad.
- Test problems are touched once per final setting. Labelling is blind.
- API keys come from environment variables, never from a file in the repo.
- Feature branches; `main` stays runnable. Do not edit another person's output files without asking.
- Scripts were drafted with coding-agent help; log it in `acl/paper/ai_use_log.md`.
