# Can a Math Tutor Hold Back and Still Say "That's Right"?

Code, data, prompts, model replies, judge labels and paper source for the ECE 6256 / CS 6604 (Fall 2026) final project by
Sahil Mithani, Abdel Rahman Musleh and Araz Shafiyev (Georgia Tech).

We take one model (Llama-3.1-8B-Instruct) and ask which way of changing it makes a good math tutor: prompts, decoding controls,
activation steering, or training (SFT, ReFT, DPO, GRPO, PPO). A good tutor holds back the answer when a student asks for it,
confirms a right answer, and corrects a wrong one without giving the answer away.

**Paper:** [`acl/v2/paper/latex/main.pdf`](acl/v2/paper/latex/main.pdf) (source: `main.tex` in the same folder)

## Where each required item is

| Requirement | Where |
| --- | --- |
| Setup steps | [Section 1](#1-setup) |
| One command per table or figure | [Section 2](#2-reproduce-every-table-and-figure) |
| Fixed seeds | [Section 3](#3-seeds-and-fixed-settings) |
| Pinned dependencies | `requirements-paper.txt` (tables and figures, 3 packages) and `acl/v2/env/requirements_v3.txt` (all runs, 97 packages) |
| Every prompt, word for word | [`PROMPTS.md`](PROMPTS.md) |
| Data statement: sources, licences, personal data, handling | [`DATA_STATEMENT.md`](DATA_STATEMENT.md) |
| Compute: hardware, GPU-hours, API spend | [Section 4](#4-compute) |
| Team contribution statement | Appendix J of the paper |
| AI-use disclosure | Acknowledgements of the paper; full log in `acl/paper/ai_use_log.md` |

## 1. Setup

Rebuilding the paper's numbers, tables and figures needs no GPU, no model download and no API key. Every reply and every label is in this repository.

```bash
git clone https://github.com/smithani1/CAI-Absention.git && cd CAI-Absention
python -m venv .venv && source .venv/bin/activate          # Python 3.12 or 3.13
pip install -r requirements-paper.txt                      # numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2
```

A LaTeX installation (`pdflatex`, `bibtex`) is needed only to build the PDF.

## 2. Reproduce every table and figure

One command rebuilds everything and then the PDF:

```bash
bash acl/v2/paper/build_paper.sh
```

Or one command per item, run from the repository root:

| Paper item | Command |
| --- | --- |
| **Table 2** (main results), **Figure 2** (two trade-offs), **Table 4** and **Table 6** (failures with real replies), **Table 10** (by topic and source), **Table 11** (dialogues, by what the tutor had already said), **Table 12** (judge agreement) | `python acl/v2/paper/make_paper_extra.py --out acl/v2/paper/latex` |
| **Table 3** (three-turn dialogues) | `python acl/v2/paper/make_multiturn.py --out acl/v2/paper/latex` |
| **Figure 3** (report card), **Figure 4** (the two training sets, with intervals), **Figure 5** (outcomes), **Table 7** (all configurations with intervals), **Table 8** (uncertainty checks), **Table 9** (differences between the two training sets), **Table 13** (training cost) | `python acl/v2/paper/make_paper.py --out acl/v2/paper/latex` |
| **Table 15** (follow-up runs) | `python acl/v2/paper/make_posthoc.py --out acl/v2/paper/latex` |
| DPO margins paragraph in Appendix G | `python acl/v2/paper/dpo_margins.py summary --out acl/v2/paper/latex` |
| The PDF | `cd acl/v2/paper/latex && pdflatex main && bibtex main && pdflatex main && pdflatex main` |

Notes:

- **No number in the paper is typed by hand.** The scripts write LaTeX files into `acl/v2/paper/latex/gen/`, and `main.tex` reads them.
- **The scripts check themselves.** `make_paper_extra.py` stops with an error if any of 207 rates in the paper differs from the judge labels, or if a quoted reply is not found word for word in the stored replies.
- **Written directly in `main.tex`:** Figure 1 (three real replies to one problem), Table 1 (the design), Table 5 (the list of configurations) and Table 14 (the internal-state pilot). Comments marked `% SRC` beside them name the source files.
- The scripts read `acl/v2/results/` (replies and labels) and write `acl/v2/paper/latex/{gen,figs}/` and `acl/v2/results/paper_analysis/` (the CSV behind each table).

## 3. Seeds and fixed settings

| What | Value | Where it is set |
| --- | --- | --- |
| Base model | `meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659` | `acl/v2/prompts/templates.json` |
| Sampling | temperature 0.7, top-p 0.9, top-k 50, up to 768 new tokens | `acl/v2/common.py` |
| Generation seed | 11 | reply files `*_s11.jsonl` |
| Training seed | 13 (17 for the second-seed runs) | `acl/v2/train/configs/*.yaml` |
| Split of problems into development and test | seed 2031 | `acl/v2/items/splits.json` |
| Bootstrap intervals | 2,000 resamples of problems; seed 2036 for the report card (`acl/v2/results/poster/report_card.csv`), seed 0 in `make_paper_extra.py` | the scripts |
| Dependencies | exact versions of all 97 packages (torch 2.9.0, transformers 4.57.1, ...) | `acl/v2/env/requirements_v3.txt` |
| Predictions, written before any test reply was scored | | `acl/v2/paper/prereg_v2.md` |
| Plans for the follow-up runs and dialogues, written before they ran | | `acl/v2/paper/posthoc_plan.md`, `multiturn_plan.md` |

## 4. Compute

From `acl/v2/results/paper_analysis/compute.csv`, which is read from the cluster's job accounting.

| | |
| --- | --- |
| Hardware | One NVIDIA H100 (80 GB) per job, PACE ICE cluster, Georgia Tech |
| Primary runs (generation, training, second judge) | 19 GPU-hours |
| Follow-up runs and dialogues | 13 GPU-hours |
| Development before them (pilots, sweeps, failed runs) | 19 GPU-hours |
| **All batch jobs** | **52 GPU-hours** |
| Main judge, Claude Opus 5.5 through the Anthropic API | 78 US dollars |

Training one model took 0.03 to 0.08 GPU-hours for SFT, ReFT and DPO, and 2.9 to 3.7 for GRPO and PPO (Table 13 of the paper).
Interactive sessions reserved a further 96 GPU-hours that are not counted as experiment time.

## 5. Rerunning the experiments (GPU)

Not needed to check the paper. These steps need one 80 GB GPU, the Llama 3.1 licence accepted on Hugging Face, and the full environment:

```bash
bash acl/v2/env/setup_env.sh        # Python 3.12, then the pinned packages of acl/v2/env/requirements_v3.txt
```

| Step | Command |
| --- | --- |
| Replies for a prompt, decoding or steering configuration | `python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/<name>.yaml --prompts eval --seed 11 --out <dir>/<name>_s11.jsonl` |
| Train a model | `sbatch --export=ALL,ARGS="train_sft.py --config acl/v2/train/configs/<config>.yaml" acl/v2/train/run_train.sbatch` (also `train_reft.py`, `train_dpo.py`, `train_rl.py`) |
| Three-turn dialogues | `python acl/v2/eval/run_dialogue.py` (see its docstring) |
| Second judge (Qwen3.8-27B, local) | `sbatch acl/v2/judges/run_qwen.sbatch` |
| Main judge (Claude Opus 5.5, API) | `python acl/v2/judges/run_judge.py --provider claude --input <replies>.jsonl --set <name> --run 1` |
| Labels to outcomes | `python acl/v2/results/build_poster.py --s $S` |

API keys are read from environment variables only (`ANTHROPIC_API_KEY`). No key is in any file of this repository.

## 6. What is in the repository

| Path | Contents |
| --- | --- |
| `acl/v2/paper/` | The paper (`latex/`), the scripts that make its tables and figures, and the plans written before the runs |
| `acl/v2/results/replies/` | Every test reply of every configuration |
| `acl/v2/results/scored/{claude,qwen}/` | The labels and outcome of every reply, from each judge |
| `acl/v2/results/{replies,scored}_dialogue/`, `{replies,scored}_posthoc/` | The same for the dialogues and the follow-up runs |
| `acl/v2/results/paper_analysis/` | The CSV file behind each table and figure |
| `acl/v2/prompts/` | Prompts and templates, as read by the experiments |
| `acl/v2/items/`, `acl/v2/train/data/` | Test problems and training files, with a data card |
| `acl/v2/eval/`, `acl/v2/train/`, `acl/v2/judges/`, `acl/v2/scoring/` | Generation, training, judging and scoring code |
| `acl/v2/labels/` | The 40 replies labeled by the three authors |
| `acl/probe/`, `acl/gen/`, `acl/items/`, `acl/screen/`, `acl/steer/` | Earlier work behind the problem screen and the internal-state pilot, kept as it was |
| `milestone/` | The 21 November course milestone (GSM8K pilot). Historical; see its own README |

In file names and tables, a configuration is called an *arm*. Short names map to the paper as follows: `P0` tutor role only, `P1` hint only,
`P2x` full policy, `P1_dial1.5` instruction dial, `P1_outgate` output gate, `steer_plain` always-on steering, `steer_gated` conditional steering,
and `<method>_L` / `<method>_A` for a model trained on answer requests only / with correct and incorrect attempts added.

Internal planning documents (work orders, task sheets, plans) were removed from the repository on 6 Dec 2026. Older files that mention a path under `docs/` refer to them.
