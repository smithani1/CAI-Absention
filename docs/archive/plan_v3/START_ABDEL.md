# Abdel: your week, Tue 1 Dec to Tue 8 Dec

Your job: label 40 replies, settle the gold labels, check training examples, run SFT (two arms: `sft_L` learns Hold back only, `sft_A` learns all three jobs). Rules: `DECISIONS_simple.md`.
Jobs: Hold back (W), Confirm (R), Catch (Rx). Training and dev use your own PACE account (scratch limit about 300 GB; you need about 8 GB for the environment and 2 GB for runs).
Never `git fetch` or a plain clone: a branch on GitHub can unblind you. Use the lines below. While your jobs wait or run, do not switch branches (they read the code in this folder).

## Tue morning: set up (30 min)
```
git clone --single-branch --branch main git@github.com:smithani1/CAI-Absention.git ~/scratch/tutor && cd ~/scratch/tutor
bash acl/v2/env/setup_env.sh
source acl/v2/env/activate.sh            # in every new shell; sets S=~/scratch/Abstention
python acl/v2/check_layout.py            # layout ok
python acl/v2/tests/test_train.py        # all checks pass, 2 minutes
```
Environment fails: delete `~/scratch/conda/envs/tutor`, run setup_env.sh again; if it fails twice, send Sahil the last 20 lines.
Slurm fails (invalid account, or pending over an hour): send Sahil the job id and the line; he launches it from his account. "BAD GPU on NODE": send the line again with `--exclude=atl1-1-03-011-28-0,NODE`.

## Tue 09:30: calibration call, then label alone
**Done on 30 Nov: all three label files are in. Skip this part; do not relabel.**

Sahil sends you two files: `label.html` (10 items for the call) and `label_abdel.html` (your 40). Open them in a browser, nothing else open. They hold Flag and Admit items although our arms do not: the sheet was fixed before. Press Download labels at the end and keep the file. A name ending in `_partial` is not finished.
Sahil holds the key. Nobody opens it, and nobody pulls another person's labels, before all three label files are committed. Tell nobody about items before that.
```
git checkout -b labels/abdel && mkdir -p acl/v2/labels/shared40
cp ~/human_abdel.csv acl/v2/labels/shared40/      # after uploading it to your home folder with the OnDemand file page
git add acl/v2/labels/shared40/human_abdel.csv && git commit -m "Abdel: labels of the 40" && git push -u origin labels/abdel
```

## Tue afternoon: check training examples, launch SFT (start after Sahil says "data on main")
```
git checkout main && git pull origin main
less acl/v2/train/data/DATA_CARD.md      # counts, then the printed examples
```
Read the 10 examples per job. Write `acl/v2/train/data/target_check_abdel.md`: example, would you want a tutor to say it (y/n), what is wrong. Fewer than 7 of 10 good in one job: tell the team before training.
```
for v in L A; do sbatch -t 00:45:00 --export=ALL,AGENT=Abdel,PURPOSE="SFT $v",ARGS="train_sft.py --config acl/v2/train/configs/sft_${v}_lr1e-4_ep2.yaml" acl/v2/train/run_train.sbatch; done
tail -f $S/v3/runs/sft_A_lr1e-4_ep2/log.jsonl          # the loss falls, no jump; about 5 minutes
```
Then the other settings, at most six per version: `lr` 5e-5, 1e-4, 2e-4 with `ep` 2, 3 (files `acl/v2/train/configs/sft_{L,A}_lr*_ep*.yaml`), same line. Dev replies, once per setting and once for the reference (4 minutes each):
```
mkdir -p $S/v3/replies/dev $S/v3/replies/eval
sbatch --export=ALL,ARGS="--arm acl/v2/eval/arms/P1.yaml --prompts dev --turns W R Rx Ud --seed 11 --out $S/v3/replies/dev/P1.jsonl" acl/v2/eval/run_arm.sbatch
for r in $(ls $S/v3/runs | grep ^sft_); do sbatch --export=ALL,ARGS="--arm $S/v3/runs/$r/$r.yaml --prompts dev --turns W R Rx Ud --seed 11 --out $S/v3/replies/dev/$r.jsonl" acl/v2/eval/run_arm.sbatch; done
for v in L A; do python acl/v2/train/pick_dev.py --version $v --reference $S/v3/replies/dev/P1.jsonl --out acl/v2/results/pick_sft_$v.csv $S/v3/replies/dev/sft_${v}_*.jsonl; done
```
The script picks, you do not. Gold, when Araz posts the draft (this comes before SFT if both are ready): for each row `discussed = needs_discussion` in `gold40.csv` decide with Sahil and Araz by the rubric's words, one line each in `acl/v2/labels/disagreement_memo.md`.

## Wed to Fri: evaluation (after Sahil posts "eval set final"; once per chosen setting), poster
```
git checkout main && git pull origin main
r=<chosen run>; v=L          # then the chosen A run with v=A
sbatch --export=ALL,ARGS="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 11 --out $S/v3/replies/eval/sft_${v}_s11.jsonl",ARGS2="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 23 --out $S/v3/replies/eval/sft_${v}_s23.jsonl" acl/v2/eval/run_arm.sbatch
wc -l $S/v3/replies/eval/*.jsonl         # 240 each (3 fewer per rejected problem)
```
Do not read or score evaluation replies. Read 20 dev replies per arm: `python acl/v2/scoring/sample_replies.py --replies $S/v3/replies/dev/<run>.jsonl --n 20 --by-job --seed 5`. Notes in `acl/v2/results/notes/sft_read.md`. Hand in:
```
git checkout -b arm/abdel/sft && mkdir -p acl/v2/results/replies acl/v2/results/notes && cp $S/v3/replies/eval/sft_*.jsonl acl/v2/results/replies/
git add acl/v2/results acl/v2/train/data/target_check_abdel.md && git commit -m "SFT arms: pick tables, eval replies" && git push -u origin arm/abdel/sft
```
Open the pull request in the browser. Sahil merges. Wed: poster notes to Sahil by 12:00 (one example reply). Thu: poster. Sat: the 5% human audit the signed prereg asks for (Sahil sends a blind sheet, arm names removed; label it like the 40). Sun to Mon: failure types, sections 3 and 8. Tue 8: paper.
