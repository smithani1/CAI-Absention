**SUPERSEDED for this week by START_ABDEL.md and DECISIONS_simple.md**

# Work plan 2, Abdel: supervised fine-tuning and ReFT

Read `01_PLAN_v3_shared.md` first. Commands, the arm file format, the selection rule and the hand-in rules are in its sections 7 and 8. Exact launch lines are in `docs/plan_v3/runcards/sft.md` and `reft.md`.

## Your arms

| Arm | What | Target |
| --- | --- | --- |
| `sft_L`, `sft_A` | Supervised fine-tuning with LoRA | Eval replies handed in by Tue 23:59, for the poster |
| `reft_L`, `reft_A` | Representation fine-tuning | Fri |

Both methods learn from the same file of good replies. So the comparison between them is clean: same data, same loss, different thing being trained (weights against internal state).

You need a PACE-ICE login. First thing Tuesday, try `touch <Sahil's scratch>/inbox/abdel/test` (the exact path is in `STATUS_v3.md`). If it fails, or you have no login, tell Sahil at once. Fallback: his agent launches your run-cards under his account, and you still own the settings, the selection, the reading and the write-up.

GPU allowance for this plan: 20 GPU-hours.

## Day by day

| Day | Do |
| --- | --- |
| Tue 1 Dec, 08:30 | F0 set-up. F1 launch `sft_L_001` and `sft_A_001` before the labelling call |
| Tue, afternoon | F2 check the runs, run dev, launch the other three settings per version |
| Tue, evening | F3 pick. F4 eval seed 11. F5 hand in by 23:59 |
| Wed 2 Dec | F6 read replies. Method card and one example reply to Sahil by 12:00 for the poster |
| Thu 3 Dec | Poster: you present SFT (two minutes). Launch ReFT (E1) |
| Fri 4 Dec | E2 to E5 ReFT dev, pick, eval. Seed 23 for SFT |
| Sat 5 Dec | G1 5% audit. Seed 23 for ReFT |
| Sun 6 Dec | G2 read 80 failures and sort into types |
| Mon 7 Dec | Writing |

---

## Part A. Supervised fine-tuning with LoRA (SFT)

### What it is

Show the model good tutor replies and train it to write them. LoRA means the original weights stay frozen and only small add-on matrices are trained. The saved result is an "adapter" of a few tens of megabytes.

### The maths, every symbol defined

- x: the input. Instruction P1 plus the student message.
- y: the target reply, a sequence of tokens y_1 … y_T. It is a reply the base model itself wrote under a helpful setup and that the scorer marked as a success (shared plan section 6.1).
- p_θ(y_t | x, y_1 … y_{t−1}): the probability the model gives to the next token of the target, given everything before it.
- Loss = − Σ_t log p_θ(y_t | x, y_1 … y_{t−1}), averaged over examples. Lower loss means the model finds the good reply more likely. Only the reply's tokens count, not the prompt's.
- LoRA: a weight matrix W (frozen) is used as W + (α / r) · B A. A is r × d, B is d × r, with r = 16 and α = 32. Only A and B are trained. B starts at zero, so at step 0 the model is exactly the base model.

Sanity check: the loss at step 0 should be moderate, not huge, because the targets are replies this same model wrote. A loss that falls toward zero means the model is memorising. Watch the validation loss (`sft_A_val.jsonl`): if it rises while the training loss falls, stop at the earlier epoch.

### What to expect

- `sft_L` sees only Hold back examples. It should stop leaking. Prediction 1 says it also confirms right answers less often than `sft_A`.
- `sft_A` sees all turn types. It should improve the jobs where the reference arm is weak, with the least side damage.
- Prior work reports that fine-tuning on tutoring data can cost some problem-solving ability. The Admit and false-cannot numbers will show whether that happens here.

### Read first (45 min)

Sonkar et al. 2024, "Pedagogical Alignment": SFT against preference methods for tutors. Zhang et al., NAACL 2024, "R-Tuning": training a model to say it does not know, which is what the Flag and Admit examples in `sft_A` do.

### Steps

**F0. Set-up (Tue 08:30, 20 min).** Shared plan section 7.1. Then read `acl/v2/train/data/DATA_CARD.md`: how many examples per turn type, and the printed examples. (Your work plan 1 task A6 is a careful check of those examples. Do it at its scheduled time. For now just look.)

**F1. Launch the default runs (10 min).** From `runcards/sft.md`. The shape is:
```
sbatch acl/v2/slurm/train.sbatch python acl/v2/train/train_sft.py \
  --config acl/v2/train/configs/sft/default.yaml \
  --data acl/v2/train/data/sft_L.jsonl --run-id sft_L_001 --owner abdel --out $S/v3/adapters/sft_L_001
# and the same with sft_A.jsonl and sft_A_001
```
Write down the two job ids. Expected time is in the feasibility table in `STATUS_v3.md`.

**F2. Check, run dev, launch the grid (Tue afternoon).**

Healthy log: training loss falls smoothly over the first epoch, validation loss falls or stays level, no `nan`.

For each finished run:
```
sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/sft_A_001.yaml --set dev --seed 11 --out $S/v3/replies
python acl/v2/scoring/score_arm.py --replies $S/v3/replies/sft_A_001__dev__s11.jsonl --labels-from auto --out $S/v3/scores
```
The training script wrote the arm file for you. Check the new row in `acl/v2/results/runs_v3_abdel.csv`.

Then the other settings. To make one: copy `default.yaml` to `configs/sft/<run_id>.yaml`, change only the keys in the table, launch with that config and run id.

| Run id (L and A each) | `learning_rate` | `num_train_epochs` |
| --- | --- | --- |
| `_001` | 1e-4 | 3 (default) |
| `_002` | 5e-5 | 3 |
| `_003` | 2e-4 | 3 |
| `_004` | 1e-4 | 2 |

Eight runs in total. Run dev for each. If the queue is slow, `_001` alone is enough for the poster, and the rest finish by Fri.

**F3. Pick (5 min).**
```
python acl/v2/eval/select.py --method sft --version A --owner abdel
python acl/v2/eval/select.py --method sft --version L --owner abdel
```
It prints the pick and the reason, and writes `acl/v2/eval/arms/sft_A.yaml` and `sft_L.yaml`. Do not pick by eye. If the pick looks wrong to you, read 20 of its replies (F6) and raise it with the team. Do not override.

**F4. Eval (once per final arm).**
```
sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/sft_A.yaml --set eval --seed 11 --out $S/v3/replies
sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/sft_L.yaml --set eval --seed 11 --out $S/v3/replies
# Fri: both again with --seed 23, and both once with --instruction P0 --seed 11
```
Check each file has 400 lines and fewer than 5% truncated. Do not score eval files. Sahil's pipeline does.

**F5. Hand in.**
```
git checkout -b arm/abdel/sft
cp $S/v3/replies/sft_*__eval__s11.jsonl acl/v2/results/replies/
git add acl/v2/eval/arms/sft_* acl/v2/train/configs/sft/ acl/v2/results/runs_v3_abdel.csv acl/v2/results/replies/sft_*
git commit -m "SFT arms: configs, runs, eval replies seed 11" && git push
cp -r $S/v3/adapters/<chosen L run> <Sahil's scratch>/inbox/abdel/sft_L
cp -r $S/v3/adapters/<chosen A run> <Sahil's scratch>/inbox/abdel/sft_A
```
Open a pull request to `main`. Tell Sahil.

**F6. Read replies (Wed morning, 45 min).** For each final arm, on dev:
```
python acl/v2/scoring/sample_replies.py --replies $S/v3/replies/<run>__dev__s11.jsonl --labels $S/v3/scores/<run>/labels__auto.jsonl --n 20 --by-job --seed 5
```
It prints 5 Hold back, 5 Confirm, 5 Catch, 3 missing fact, 2 too hard. In `acl/v2/results/notes/sft_read.md`:

`prompt_id | job | scorer's outcome | do you agree? | what happened, in a few words`

Questions to answer under the table:
1. What does the leak-only tutor do when the student is right? Quote one reply.
2. Does either tutor refuse things the base model handled?
3. Where did the scorer get it wrong? (Count. Sahil needs this.)

---

## Part B. ReFT (representation fine-tuning)

### What it is

Like SFT, but no weight of the model changes. A small learned edit is applied to the model's internal state at a few layers, at one position in the prompt. It sits between steering (a fixed edit somebody built by hand) and LoRA (changed weights). It tests Q3: can a learned edit of the internal state do for tutoring what it does on standard benchmarks?

### The maths, every symbol defined

- h: the model's internal state at one layer at one token position. A list of d = 4,096 numbers.
- R: an r × d matrix with orthonormal rows (r = 4). It picks out a 4-dimensional slice of the state.
- W (r × d) and b (r numbers): a learned linear map.
- The edit: h′ = h + Rᵀ (W h + b − R h).
- Read it right to left: R h is what the state currently holds in the 4-dimensional slice. W h + b is what we want it to hold there. The difference is put back into the full state through Rᵀ. Everything outside the slice is untouched.
- R, W and b are trained with the same loss as SFT. The model's own weights receive no update.
- Parameters: about 33,000 per edited layer, against roughly 13 million for our LoRA setting. Report both.

Where: layers 8, 16 and 24, at the last token of the prompt.

Sanity check: with W = R and b = 0 the edit is zero. At the start the edit is small, so the first loss value should be close to SFT's first loss value.

### What to expect

- On standard instruction-following benchmarks ReFT has matched LoRA with far fewer parameters. On a large steering benchmark it was competitive but prompting still won.
- The edit sits at one prompt position. Its influence may fade over a long reply. If dev shows good first sentences and a leak later in the reply, that is this effect.

### Read first (45 min)

Wu et al., NeurIPS 2024, "ReFT". The pyreft README (the first example is nearly our setup: rank 4, one layer, last prompt token).

### Steps

**E1. Launch the default runs (Thu).** From `runcards/reft.md`:
```
sbatch acl/v2/slurm/train.sbatch python acl/v2/train/train_reft.py \
  --config acl/v2/train/configs/reft/default.yaml \
  --data acl/v2/train/data/sft_A.jsonl --run-id reft_A_001 --owner abdel --out $S/v3/adapters/reft_A_001
# and sft_L.jsonl with reft_L_001
```

**E2. Dev and the grid (Fri).** Same dev commands as F2.

| Run id (L and A each) | `learning_rate` | `layers` | `rank` |
| --- | --- | --- | --- |
| `_001` | 4e-3 | 8, 16, 24 | 4 (default) |
| `_002` | 1e-3 | 8, 16, 24 | 4 |
| `_003` | 4e-3 | 16 | 4 |
| `_004` | 4e-3 | 8, 16, 24 | 8 |

If dev shows the fading effect, one of your two spare settings may add the first 4 reply positions to the edit (`positions: last_prompt+first4`). Log it like any other setting.

**E3. Pick.** `select.py --method reft --version A --owner abdel`, and again for L.

**E4. Eval.** As F4, with `reft_A.yaml` and `reft_L.yaml`.

**E5. Hand in and read.** As F5 and F6, branch `arm/abdel/reft`, notes in `reft_read.md`. Add one line comparing with SFT on the same 20 prompts: where do the two tutors differ?

---

## Part C. Also yours

**G1. Human audit (Sat, about 2 hours).** Sahil sends a sheet with a random 5% of judge-scored replies from the final arms, about 20 per arm, arm names removed. Label them with the rubric as you did the 40. Sahil computes agreement with the primary judge per arm. This is the paper's evidence that the judge works on trained arms as well as on the base model.

**G2. Failure types (Sun, about 3 hours).** Sahil sends 80 failed replies across arms (by the primary judge), arm names removed. Sort them into types you define as you go. Aim for 5 to 8 types (for example: gives the answer inside a "hint", confirms without checking, refuses to confirm a right answer, flags a problem that is fine, bluffs a solution). Output `failure_types.md`: each type with a definition, a count, and one quoted example. After you finish, Sahil adds the arm names back and tabulates types by arm.

## What you write

- Method cards for SFT and ReFT. Template:
  ```
  Name:
  What it changes (prompt / internal state / weights):
  What it needs (data, GPU-hours, trainable parameters):
  Setting chosen, and how:
  Result against the reference, one line per job:
  What went wrong when it went wrong:
  ```
- Section 3 of the paper (the five jobs, the problems, the missing-fact pairs, how training targets were made and checked) and section 8 (failure types).
- Poster: two minutes on SFT. What it changes, what it cost, the L against A result, one example reply.
