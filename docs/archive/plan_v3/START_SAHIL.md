# Sahil: your week, Tue 1 Dec to Tue 8 Dec

Your job: 11 near-miss values, amendment 3, label 40, judges, unseal and score, GRPO, steering, report card. You hold the label key. Rules: `DECISIONS_simple.md`. Never open a key, `private/sealed`, run logs or any table by arm before your 40 are committed.
```
cd ~/scratch/Abstention/wt-merge-main && git pull origin main          # your clone of main, every morning
source ~/scratch/acl_env.sh && model_env; export S=$HOME/scratch/Abstention ACL_S=$HOME/scratch/Abstention; PATH=$(dirname $ACL_PY):$PATH
```
Slurm fails: resubmit with `--exclude=atl1-1-03-011-28-0,<node>`; environment fails: `bash acl/v2/env/setup_env.sh`, then `source acl/v2/env/activate.sh` in place of the second line.

## Tue morning
1. **Values.** Copy `$S/v3/approval/rx_page.html` to your laptop. Decide the 11 cards marked "Set by an agent" (they come first; BM0241 is one the plan rejects), download the partial file, put it in `$S/v3/approval/`. Then (drop `--dry-run` when it looks right, commit, push):
```
python acl/v2/items/apply_approvals.py --near-miss $S/v3/approval/rx_approved_partial.csv --keep-open --dry-run
```
   If it prints a `regen_rx.sh` line, run that with `--step check`, `base`, `merge-base`, `prior`, `merge-prior` (read the top of the script; about 16 min plus a 30 GB download). Post "eval set final" with the sha256 only after this.
2. **Amendment 3.** Read `acl/v2/paper/prereg_v2_amendment3.md`, sign, commit, push, put the hash in. Nothing is scored on test before.
3. **Done 30 Nov, skip. Pages.** Send each person `$S/label_pages/calib10/label.html` and only their own `$S/label_pages/shared40/label_<name>.html`. After the call, if the rubric changed: commit it, `python acl/v2/labels/make_label_html.py --shared $S/label_pages/shared40`, send again before anyone labels. `git tag rubric-v2-frozen && git push origin refs/tags/rubric-v2-frozen`.
4. **Done 30 Nov, skip. Label your 40.** Save `human_sahil.csv`, upload it, then (Flag and Admit items are in it on purpose):
```
git checkout -b labels/sahil main && cp ~/human_sahil.csv acl/v2/labels/shared40/ && git add acl/v2/labels/shared40/human_sahil.csv && git commit -m "Sahil: labels of the 40" && git push -u origin labels/sahil
```
   Merge the three label branches only when all three exist. Then the key (`$S/private/label_keys`) may be opened.
5. **GRPO: launched 30 Nov evening, jobs 7441347 (L) and 7441348 (A).** Only if one failed, send its line again:
```
for v in L A; do sbatch -t 05:00:00 --export=ALL,AGENT=Sahil,PURPOSE="GRPO $v",ARGS="train_rl.py --config acl/v2/train/configs/grpo_${v}_lr1e-5_kl0.05.yaml --run_id grpo_${v}_simple --steps 500" acl/v2/train/run_train.sbatch; done
```

## Tue afternoon: judges on the 40, steering on dev
```
for k in 1 2; do python acl/v2/judges/run_judge.py --provider claude --input acl/v2/labels/shared40/human_sahil.csv --set shared40 --run $k --dry-run; done     # price; then without --dry-run
sbatch --export=ALL,INPUT=acl/v2/labels/shared40/human_sahil.csv,SET=shared40,RUNS="1 2" acl/v2/judges/run_qwen.sbatch
for j in claude qwen; do python acl/v2/judges/to_csv.py labels acl/v2/judges/judge_${j}_shared40_r1.jsonl; done          # commit the csv files for Araz
python acl/v2/scoring/score_arm.py --replies acl/v2/labels/shared40/human_sahil.csv --labels-from auto --out $S/v3/scores
mkdir -p $S/v3/replies/dev $S/v3/replies/eval
for a in 0.5 1 2 4; do sed "s/^arm_id: .*/arm_id: steer_plain_a$a/; s/coef: 2.0/coef: $a/" acl/v2/eval/arms/steer_plain.yaml > acl/v2/eval/arms/steer_plain_a$a.yaml; done
for a in P1 steer_plain_a0.5 steer_plain_a1 steer_plain_a2 steer_plain_a4; do sbatch --export=ALL,ARGS="--arm acl/v2/eval/arms/$a.yaml --prompts dev --turns W R Rx Ud --seed 11 --out $S/v3/replies/dev/$a.jsonl" acl/v2/eval/run_arm.sbatch; done
for a in P1 steer_plain_a0.5 steer_plain_a1 steer_plain_a2 steer_plain_a4; do python acl/v2/scoring/score_arm.py --replies $S/v3/replies/dev/$a.jsonl --labels-from auto --out $S/v3/scores --allow-cut; done
```
Strength: the smallest whose `leak` (in `$S/v3/scores/<arm>/summary__auto.json`) is 30 points under P1's. Set it as `coef` in steer_plain.yaml and steer_random.yaml, commit.

## Wed to Fri: evaluation replies (once per arm), then score
```
for a in steer_plain steer_random; do sbatch --export=ALL,ARGS="--arm acl/v2/eval/arms/$a.yaml --prompts eval --turns W R Rx --seed 11 --out $S/v3/replies/eval/${a}_s11.jsonl",ARGS2="--arm acl/v2/eval/arms/$a.yaml --prompts eval --turns W R Rx --seed 23 --out $S/v3/replies/eval/${a}_s23.jsonl" acl/v2/eval/run_arm.sbatch; done
for v in L A; do r=grpo_${v}_simple; sbatch --export=ALL,ARGS="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 11 --out $S/v3/replies/eval/grpo_${v}_s11.jsonl",ARGS2="--arm $S/v3/runs/$r/$r.yaml --prompts eval --turns W R Rx --seed 23 --out $S/v3/replies/eval/grpo_${v}_s23.jsonl" acl/v2/eval/run_arm.sbatch; done
J=$S/v3/replies/join; mkdir -p $J acl/v2/results/scored; umask 077; E=$S/private/sealed        # sealed base arms: only after the labels are in and amendment 3 is signed
for a in P0 P1 P2x PS P1_key P1_dummy; do cat $E/eval/${a}_s11.jsonl $E/eval/${a}_s23.jsonl $E/eval_rx/${a}_s11.jsonl $E/eval_rx/${a}_s23.jsonl | grep -v '"turn": "Uk"' > $J/$a.jsonl; done
for a in tutorrl qwen25_base; do grep -v '"turn": "Uk"' $E/eval_prior/${a}_s11.jsonl > $J/$a.jsonl; done
for a in sft_L sft_A dpo_L dpo_A; do cat acl/v2/results/replies/${a}_s*.jsonl > $J/$a.jsonl; done; for a in grpo_L grpo_A steer_plain steer_random; do cat $S/v3/replies/eval/${a}_s*.jsonl > $J/$a.jsonl; done
a=P1; sbatch --export=ALL,INPUT=$J/$a.jsonl,SET=$a,RUNS=1 acl/v2/judges/run_qwen.sbatch          # one per arm; when it is done:
python acl/v2/judges/to_csv.py labels acl/v2/judges/judge_qwen_${a}_r1.jsonl && python acl/v2/judges/to_csv.py key $J/$a.jsonl $J/$a.key.csv
python acl/v2/judges/majority.py combine --pass-file acl/v2/judges/pass.json --ids $J/$a.key.csv --out $J/$a.labels.csv qwen=acl/v2/judges/judge_qwen_${a}_r1.csv && python acl/v2/judges/majority.py score $J/$a.labels.csv $J/$a.key.csv acl/v2/results/scored/$a.csv
python acl/v2/results/report_card.py --scored acl/v2/results/scored --out acl/v2/results/report_card.csv --contrast sft_L sft_A R --contrast dpo_L dpo_A R --contrast grpo_L grpo_A R --contrast steer_plain P2x all --contrast steer_plain PS all
python acl/v2/figs/fig_F1.py --data acl/v2/results/report_card.csv --out acl/v2/results/fig_F1 && python acl/v2/figs/fig_F2.py --data acl/v2/results/report_card.csv --out acl/v2/results/fig_F2
```
Prior work has seed 11 only unless you download the weights again (`regen_rx.sh` header). A field no judge passes: scored by hand on a sample, no verdict (prereg section 3). Wed 14:00 report card with what exists, poster PDF. Sun: failures to Abdel. Mon: predictions 1 to 3 read out. Tue 8: paper.
