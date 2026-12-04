# Does Teaching a Tutor to Hold Back Cost It Anything Else?

Code, prompts, replies, judge labels and paper source for the ECE 6256 / CS 6604 (Fall 2026) final project by
Sahil Mithani, Abdel Rahman Musleh and Araz Shafiyev (Georgia Tech).

One model (Llama-3.1-8B-Instruct), 23 arms (prompts, decoding controls, activation steering, SFT, ReFT, DPO, GRPO, PPO, TutorRL),
three behaviours on the same 80 test problems: hold back the answer, confirm a right answer, catch a wrong one.

- Paper: `acl/v2/paper/latex/main.tex` (compiled: `acl/v2/paper/latex/main.pdf`)
- Data statement: `DATA_STATEMENT.md`
- AI-use log: `acl/paper/ai_use_log.md`
- Plans committed before their runs: `acl/v2/paper/prereg_v2.md` (primary), `multiturn_plan.md` (dialogues), `posthoc_plan.md` (post hoc runs)
- The 21 Nov milestone README is kept at `docs/README_milestone.md`

## 1. Setup

Reading the results and rebuilding the paper needs no GPU, no model and no API key.

```bash
git clone https://github.com/smithani1/CAI-Absention.git && cd CAI-Absention
python -m venv .venv && source .venv/bin/activate          # Python 3.12
pip install numpy==2.5.4 pandas==3.0.6 matplotlib==3.11.2   # the pinned versions; enough for section 2
```

The full environment that made every run (generation, training, judging) is pinned, 100 packages, exact versions:

```bash
bash acl/v2/env/setup_env.sh        # on PACE ICE: conda env with Python 3.12, then pip install --no-deps -r acl/v2/env/requirements_v3.txt
```

API keys are read from environment variables only (`ANTHROPIC_API_KEY` for the main judge). No key is in any file of this repository.

## 2. One command per table and figure

Run from the repository root. Everything in this table reads only files committed here.

| Paper item | Command | Reads | Writes |
| --- | --- | --- | --- |
| Figure 2 (report card), Figure 3 (withhold-only against withhold-and-reveal), Figure 5 (outcomes), Figure 9 (RL curves), Tables 4 to 6, 10 and 12, and every `\val`, `\dif`, `\LA` number | `python acl/v2/paper/make_paper.py --out acl/v2/paper/latex` | `acl/v2/results/poster/report_card.csv`, `acl/v2/results/scored/`, `acl/v2/paper/inputs/{train_runs,rl_curves}.csv` (from the run folders on scratch) | `gen/{numbers,tab_primary,tab_unknown,tab_LA,tab_judges,tab_compute}.tex`, `figs/fig_{report_card,dumbbell,outcomes,rl_curves}.pdf`; also `gen/numbers.json`, `.png` copies, `fig_tradeoff` and `poster_fig_*`, which are not in the paper and not committed |
| Figure 4 (two trade-off planes), Table 3 (failure types with real replies), Figure 6 and Table 7 (results by topic and source), Table 9 (dialogues, turn 3 by what the tutor had already said), Table 11 (judge agreement), the DPO pair statistics of Section 6.2, every `\xv` number that is not post hoc, and a check of 207 rates of the paper against the judge labels | `python acl/v2/paper/make_paper_extra.py --out acl/v2/paper/latex` | `acl/v2/results/scored/`, `scored_dialogue/`, `replies/`, `paper_analysis/{compute,dpo_margins,multiturn}.csv`, `poster/repr_fix_projection_all.csv`, `acl/v2/train/data/`, `acl/v2/items/splits.json`, `acl/items/items_v2.jsonl` | `acl/v2/paper/latex/gen/{numbers_extra,tab_errors,tab_subgroups,tab_kappa,tab_dialogue_cond}.tex`, `figs/fig_planes.pdf`, `figs/fig_subgroups.pdf`, `acl/v2/results/paper_analysis/*.csv` |
| Dialogue check: Table 8, Figure 7 and the paragraph "Dialogues" of Section 5 (plan: `acl/v2/paper/multiturn_plan.md`) | `python acl/v2/paper/make_multiturn.py --out acl/v2/paper/latex` | `acl/v2/results/scored_dialogue/`, `acl/v2/results/scored/` | `gen/{multiturn,tab_multiturn}.tex`, `figs/fig_multiturn.pdf`, `paper_analysis/multiturn.csv` |
| Post hoc runs: Table 16, Figure 12, the "Results" paragraph of Appendix I and every `\xv{ph...}` number (plan: `acl/v2/paper/posthoc_plan.md`) | `python acl/v2/paper/make_posthoc.py --out acl/v2/paper/latex` | `acl/v2/results/scored/`, `acl/v2/results/scored_posthoc/` | `gen/{tab_posthoc,posthoc,numbers_posthoc}.tex`, `figs/fig_planes_posthoc.pdf`, `paper_analysis/posthoc.csv` |
| DPO margins paragraph of Appendix G | `python acl/v2/paper/dpo_margins.py summary --out acl/v2/paper/latex` (the per-pair margins, step `pairs`, needed a GPU) | `paper_analysis/dpo_margins_pairs.csv` | `gen/dpo_check.tex`, `paper_analysis/dpo_margins.csv` |
| Figures 10 and 11 (internal states) and the numbers of Appendix H that come from them | `python acl/v2/paper/repr_figures.py fig1` and `python acl/v2/paper/repr_figures.py fig2 --all` (CPU; `extract` made the states on a GPU) | layer-16 states on scratch (`$ACL_S/states/v2_pilot/`, `$ACL_S/states_v2_confirm/`; see the script's docstring); the outputs are committed | `acl/v2/results/poster/repr_instruction_turn.{csv,json,png}` (copied to `figs/fig_instruction_turn.png`), `repr_fix_projection_all.{csv,json,png}` (copied to `figs/fig_fix_projection.png`) |
| Compute record | `python acl/v2/paper/make_compute.py` (reads `sacct` on the cluster) | Slurm accounting, judge ledger | `paper_analysis/{compute,compute_jobs}.csv` |
| The PDF | `cd acl/v2/paper/latex && latexmk -pdf main.tex` | `main.tex`, `gen/`, `figs/` | `main.pdf` |

Order after new judge labels: `make_paper.py`, `make_multiturn.py`, `make_posthoc.py`, `make_paper_extra.py`, then the PDF.

`make_paper_extra.py` stops with an error if a quoted reply is not found word for word in the stored reply file, or if a quoted reply's judged outcome is not the one the table claims.

## 3. From nothing to the reply files (GPU)

These steps need one GPU with 80 GB (we used one NVIDIA H100 per job on PACE ICE), the Llama 3.1 licence accepted on Hugging Face, and the pinned environment.

| Step | Command | Output |
| --- | --- | --- |
| Replies of a prompt, decoding or steering arm | `python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/<arm>.yaml --prompts eval --seed 11 --out <dir>/<arm>_s11.jsonl` | one reply per test prompt |
| Train an arm | `sbatch --export=ALL,ARGS="train_sft.py --config acl/v2/train/configs/<config>.yaml" acl/v2/train/run_train.sbatch` (also `train_dpo.py`, `train_reft.py`, `train_rl.py`) | adapter on scratch, then `run_arm.py` as above |
| Second judge (Qwen, local) | `sbatch acl/v2/judges/run_qwen.sbatch` | eight labels per reply |
| Main judge (Claude, API) | `python acl/v2/judges/run_judge.py --provider claude --input <replies>.jsonl --set <name> --run 1` | eight labels per reply |
| Labels to outcomes and the report card | `python acl/v2/results/build_poster.py --s $S` | `acl/v2/results/{scored,replies,poster,cards}` |

## 4. What is fixed

| What | Value | Where |
| --- | --- | --- |
| Base model | `meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659` | `acl/v2/prompts/templates.json` |
| Decoding | temperature 0.7, top-p 0.9, top-k 50, up to 768 new tokens (1,024 with private working) | `acl/v2/common.py` |
| Generation seed | 11 | reply files `*_s11.jsonl` |
| Training seed | 13 | `acl/v2/train/configs/*.yaml` |
| Split seed | 2031 (40 development and 80 test problems per group) | `acl/v2/items/splits.json` |
| Bootstrap | 2,000 resamples of problems; seed 2036 in the report card, seed 0 in `make_paper_extra.py` | the scripts |
| Every system instruction, word for word | 13 codes | `acl/v2/prompts/instructions.json` (also Appendix D of the paper) |
| Student messages and tutor notes, word for word | | `acl/v2/prompts/templates.json` |
| Judge prompt | the rubric, byte for byte, as the system message | `acl/v2/scoring/rubric_v2.md`, `acl/v2/scoring/judge_prompt.md` |
| Reward of GRPO and PPO | outcome table and guards | `acl/v2/scoring/reward.py` |
| Predictions, written before any test reply was scored | | `acl/v2/paper/prereg_v2.md`, `prereg_v2_amendment3.md` |
| Dependencies | exact versions | `acl/v2/env/requirements_v3.txt` |

## 5. Compute

From `acl/v2/results/paper_analysis/compute.csv` (Slurm accounting and the judge ledger).

- Hardware: one NVIDIA H100 (80 GB) per job on the PACE ICE cluster at Georgia Tech.
- Primary arms: 19.2 GPU-hours (training 13.8, second judge 4.3, generation 1.1). Per trained arm: 0.03 to 0.08 GPU-hours for SFT, ReFT and DPO, 2.9 to 3.7 for GRPO and PPO (Table 12 of the paper).
- Dialogue check and post hoc runs: 13.1 GPU-hours (training 10.7).
- Development runs before the primary arms: 19.4 GPU-hours. Interactive sessions are not counted.
- Main judge (Claude Opus 5.5 through the API), whole project: 78 US dollars.

## 6. Layout

| Path | What it is |
| --- | --- |
| `acl/v2/` | Everything for the final paper: prompts, items, generation, training, judges, scoring, results, paper |
| `acl/v2/results/replies/<arm>_s11.jsonl` | Every test reply of every arm |
| `acl/v2/results/scored/{claude,qwen}/<arm>.csv` | The eight labels and the outcome of every reply, per judge |
| `acl/v2/results/poster/report_card.csv` | Rates and differences with intervals |
| `acl/v2/results/paper_analysis/` | CSV files behind the tables and figures of the `make_*` scripts |
| `acl/v2/results/{replies,scored}_dialogue/`, `{replies,scored}_posthoc/` | Replies and labels of the dialogue check and the post hoc runs |
| `acl/v2/train/data/` | Training files and their data card |
| `acl/v2/labels/` | The 40 replies labelled by three people, and agreement |
| `acl/probe`, `acl/gen`, `acl/items`, `milestone/` | Earlier work, kept as it was (the probing results of Appendix G come from `acl/probe`) |
| `docs/` | Plans, work orders and status files |
