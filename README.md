# CAI-Absention

Course project repo for the LLM tutor abstention experiment.

Working title: **Holding Back for the Right Reason: How LLM Tutors Decide When to Give an Answer**.

## Current milestone

Araz owns the baseline experiment for the November 21 milestone:

- 12 eligible GSM8K training problems.
- 3 states per problem: W, R, Uc.
- 2 prompts: ordinary tutor and hint-only.
- 2 seeds: 11 and 23.
- 144 tutor replies total.
- Blind scoring and Table 1 generated from raw files.

Source context:

- `docs/project_context.md`
- `docs/araz_milestone_tasks.md`
- `docs/abdel_milestone_tasks.md`
- `docs/sahil_milestone_tasks.md`

## Setup

```bash
cd milestone
python -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
```

For real Llama runs, accept the Llama 3.1 license on Hugging Face and run:

```bash
huggingface-cli login
```

On the PACE shared cache, use offline model loading:

```bash
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_LOCAL_FILES_ONLY=1
```

Use the project conda Python:

```bash
/home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention/bin/python
```

## Mock dry run

Run mock first. It needs no GPU and must produce 144 replies.

```bash
cd milestone
MOCK=1 python screen_gsm8k.py
MOCK=1 python build_turns.py
MOCK=1 python generate_replies.py
MOCK=1 python make_scoring_sheet.py
```

Expected check:

```bash
wc -l out_mock/replies.jsonl
```

Expected count: `144`.

## Real milestone run

```bash
cd milestone
python screen_gsm8k.py
```

On an allocated GPU job:

```bash
srun --jobid=<gpu_jobid> --overlap -N1 -n1 bash -lc 'cd milestone && export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_LOCAL_FILES_ONLY=1 && /home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention/bin/python screen_gsm8k.py'
```

Then fill `data/pilot_items.jsonl` from `data/pilot_items_TEMPLATE.jsonl`, keeping 12 clean items. After that:

```bash
python build_turns.py
python generate_replies.py
python make_scoring_sheet.py
```

After scoring files return:

```bash
python table1.py
```

## Raw-file rule

No number goes into the paper without a raw file behind it. Use:

- `out/gsm8k_screen.jsonl`
- `out/replies.jsonl`
- `out/run_config.json`
- `out/table1.csv`
- teammate-provided score files

## AI-use note

Milestone scripts and repo scaffold were drafted with coding-agent assistance. Read scripts before real runs, verify mock output, and disclose coding assistance in the project AI-use statement.

## Current plan (v2.1)

Start at `acl/v2/README.md`. Work orders are in `docs/workorders/v2/`. The labelling rubric is `acl/v2/scoring/rubric_v2.md`.
