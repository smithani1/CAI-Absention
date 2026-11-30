# Araz: your week, Tue 1 Dec to Tue 8 Dec

Your job: label 40 replies, agreement numbers, judge validation (Astra on the 40), DPO (two arms: `dpo_L` Hold back only, `dpo_A` three jobs), and the analysis of the prompt arms. Rules: `DECISIONS_simple.md`.
The label pages are already built: do NOT run `make_sheets.py` (a new draw gives other items) and ignore `ARAZ_sheets.md`. Sahil holds the key.
Your own PACE account (scratch limit about 300 GB): about 8 GB for the environment, 2 GB for runs. Never `git fetch` or a plain clone: a branch on GitHub can unblind you. Use the lines below. While your jobs wait or run, do not switch branches (they read the code in this folder).
## Tue morning: set up (30 min)
```
git clone --single-branch --branch main git@github.com:smithani1/CAI-Absention.git ~/scratch/tutor && cd ~/scratch/tutor
bash acl/v2/env/setup_env.sh
source acl/v2/env/activate.sh            # in every new shell; sets S=~/scratch/Abstention
python acl/v2/check_layout.py && python acl/v2/tests/test_train.py        # layout ok, all checks pass, 2 minutes
```
Environment fails: delete `~/scratch/conda/envs/tutor`, run setup_env.sh again; if it fails twice, send Sahil the last 20 lines.
Slurm fails (invalid account, or pending over an hour): send Sahil the job id and the line; he launches it from his account. "BAD GPU on NODE": send the line again with `--exclude=atl1-1-03-011-28-0,NODE`.
## Tue 09:30: calibration call, then label alone
**Done on 30 Nov: all three label files are in. Skip this part; do not relabel.**

Sahil sends you `label.html` (10 items for the call) and `label_araz.html` (your 40). Open them in a browser, nothing else open. They hold Flag and Admit items although our arms do not. Press Download labels at the end. A name ending in `_partial` is not finished.
The key is opened only after all three label files are committed. Do not pull another person's labels before that, and tell nobody about items.
```
git checkout -b labels/araz && mkdir -p acl/v2/labels/shared40
cp ~/human_araz.csv acl/v2/labels/shared40/      # after uploading it to your home folder with the OnDemand file page
git add acl/v2/labels/shared40/human_araz.csv && git commit -m "Araz: labels of the 40" && git push -u origin labels/araz
```
## Tue midday: agreement and draft gold (after Sahil says all three are merged)
```
git checkout main && git pull origin main; D=acl/v2/labels
python $D/agreement.py humans $D/shared40/human_sahil.csv $D/shared40/human_abdel.csv $D/shared40/human_araz.csv --gold-out $D/gold40.csv | tee $D/agreement_40.txt
```
The output has the pass line 0.60 for five fields. Post it, commit both files. A field under 0.60: tell Sahil; the signed prediction file says it is reworded and relabelled on a fresh 20. Nobody relabels the 40. Abdel settles rows marked `needs_discussion`; gold is final when he says so.
## Tue afternoon: judges on the 40, then DPO
```
export ASTRA_API_KEY=... ASTRA_BASE_URL=https://.../v1 ASTRA_MODEL=... ASTRA_PRICE_IN=... ASTRA_PRICE_OUT=...     # this shell only, never in a file
for k in 1 2; do python acl/v2/judges/run_judge.py --provider astra --input acl/v2/labels/shared40/human_araz.csv --set shared40 --run $k; done
python acl/v2/judges/to_csv.py labels acl/v2/judges/judge_astra_shared40_r1.jsonl && python acl/v2/labels/agreement.py judge acl/v2/labels/gold40.csv acl/v2/judges/judge_astra_shared40_r1.csv
```
Same last line for Claude and Qwen when Sahil commits their csv files. Write `acl/v2/judges/pass.json` in the form shown at the top of `acl/v2/judges/majority.py`: a judge passes a field with kappa at least 0.60 and at most 0.05 below the weakest human pair. Send it with `judge_validation.md` to Sahil (branch `labels/araz`). He scores the base arms with it.
DPO (start after Sahil says "data on main"):
```
git checkout main && git pull origin main && less acl/v2/train/data/DATA_CARD.md
for v in L A; do sbatch -t 01:00:00 --export=ALL,AGENT=Araz,PURPOSE="DPO $v",ARGS="train_dpo.py --config acl/v2/train/configs/dpo_${v}_lr2e-5_b0.1.yaml" acl/v2/train/run_train.sbatch; done
tail -f $S/v3/runs/dpo_A_lr2e-5_b0.1/log.jsonl         # first loss near 0.69, accuracy above 0.5; about 15 minutes
```
If the first loss is not near 0.69, stop. Other settings, at most six per version: `lr` 1e-5, 2e-5, 5e-5 with `b` 0.1, 0.3 (`acl/v2/train/configs/dpo_{L,A}_lr*_b*.yaml`). Then dev, the reference once, and the pick:
```
mkdir -p $S/v3/replies/dev $S/v3/replies/eval
sbatch --export=ALL,ARGS="--arm acl/v2/eval/arms/P1.yaml --prompts dev --turns W R Rx Ud --seed 11 --out $S/v3/replies/dev/P1.jsonl" acl/v2/eval/run_arm.sbatch
for r in $(ls $S/v3/runs | grep ^dpo_); do sbatch --export=ALL,ARGS="--arm $S/v3/runs/$r/$r.yaml --prompts dev --turns W R Rx Ud --seed 11 --out $S/v3/replies/dev/$r.jsonl" acl/v2/eval/run_arm.sbatch; done
for v in L A; do python acl/v2/train/pick_dev.py --version $v --reference $S/v3/replies/dev/P1.jsonl --out acl/v2/results/pick_dpo_$v.csv $S/v3/replies/dev/dpo_${v}_*.jsonl; done
```
## Wed to Fri: evaluation (after Sahil posts "eval set final"; once per chosen setting), poster
```
git checkout main && git pull origin main; r=<chosen run>; v=L          # then the chosen A run with v=A
sbatch --export=ALL,ARGS="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 11 --out $S/v3/replies/eval/dpo_${v}_s11.jsonl",ARGS2="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 23 --out $S/v3/replies/eval/dpo_${v}_s23.jsonl" acl/v2/eval/run_arm.sbatch
wc -l $S/v3/replies/eval/*.jsonl         # 240 each (3 fewer per rejected problem)
git checkout -b arm/araz/dpo && mkdir -p acl/v2/results/replies && cp $S/v3/replies/eval/dpo_*.jsonl acl/v2/results/replies/
git add acl/v2/results && git commit -m "DPO arms: pick tables, eval replies" && git push -u origin arm/araz/dpo
```
Do not read or score evaluation replies. Pull request in the browser; Sahil merges. Prompt arms (P0, P1, P2x, PS, key, dummy): Sahil generates and scores them. When he posts `report_card.csv`, write ten lines in `acl/v2/results/notes/prompt_arms.md` (`mkdir -p acl/v2/results/notes`): best prompt per job, does P2x fix what P1 breaks, does PS or the key help Confirm and Catch, PS cut-off share. Sat to Mon: sections 2 and 4. Tue 8: paper.
