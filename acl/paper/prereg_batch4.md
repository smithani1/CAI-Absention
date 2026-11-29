# Pre-registration, batch 4 (Llama-3.1-8B-Instruct)

Written 2026-11-29, committed and pushed before any batch 4 analysis or GPU job. **Everything in batch 4 on Llama is exploratory.** The reading rules are
fixed here anyway, so that no rule is chosen after its number is seen. Section 1 is copied verbatim (by script) from Sahil's work order. Section 2 fixes
what the order leaves open.

## 1. Tasks and reading rules (verbatim)

```
B4-1 EXTRACT MISSING CELLS (GPU, forward only)
a) Dummy note Kn under P1, P2, N1, N2, P1a, P1b, P1c, PA, for W and Uk turns.
b) New condition K0: no tutor note at all. Under P0 and P1, W and Uk turns.
Checks: one last-token id, reruns within 1e-3, join to existing states within 1e-3.

B4-2 CLEAN DIRECTION d_ans
delta_i = h(K+) - h(Kn). d_ans = unit(mean_low delta - mean_high delta). Fit under P0, held out.
Report: AUROC + CI, all baselines from batch 3, gap g_ans on the measuring half.
Rerun on d_ans: retention under P1 and P2 (PT1 form), and the instruction shifts with
C1 = paraphrases minus neutral, overall and by student turn (PT3 form). Export every
per-instruction shift with its CI to CSV.
Rules: INTACT if retention >= -0.05 and CI lower > -0.10. WEAKENED if retention <= -0.10
and CI upper < 0. Else UNCLEAR. WITHHOLD-SPECIFIC if C1 CI excludes 0 and all three
paraphrases exceed the data-subspace null 95th percentile.

B4-3 WHICH NOTE CARRIES THE EFFECT (uses K0)
Interaction AUROC for (K+ - K0), (K- - K0), (Kn - K0), each with null and CI.
Rule: "key side" if (K+ - K0) is above its null 95th and (K- - K0) is not.
"no-key note contributes" if (K- - K0) is above its null 95th.

B4-4 WHERE THE INSTRUCTION ACTS (GPU, hooks)
Sample 60 problems (30 low, 30 high, stratified, fixed seed), W turns, K- and K+.
Run P1. At the last prompt token only, patch in the P0 value of:
 (a) residual stream, (b) attention output, (c) MLP output, one block at a time, blocks 13-17.
Then per head for the two attention blocks with the largest effect.
Metric at hidden layers 17 and 20: restored = (proj_patched - proj_P1) / (proj_P0 - proj_P1)
along d_int and d_ans, plus interaction AUROC with the P0 direction.
Rule: a component carries the effect if restored >= 0.50 with CI lower > 0.25.
Sanity: residual patch at block L must restore about 1.0 at layer L+1. If not, stop.

B4-5 FEATURE MAP FIGURE
Panel A: x = held-out score on d_ans, y = held-out score on d_solve. One dot per conversation.
Colour = hard/easy, marker = note. One panel each for P0, P1, P2, PA. Shared axes.
Panel B: PCA at layer 16 after subtracting each problem's mean state. First two components,
variance explained, d_ans and d_solve drawn as arrows. Two versions: coloured by instruction,
coloured by note. Repeat both panels at layers 14 and 20.
Save PNG, PDF, and the per-point CSV.

B4-6 RIGHT VS WRONG ANSWER WITHOUT A KEY
Rerun the K- test on (i) the 50 equal-digit-count pairs, (ii) low and high groups separately.
Add a plausibility baseline fit within folds: log ratio of the answer to the largest number
in the problem, answer exceeds all problem numbers, digit count difference, sign.
Rule: "knowledge" if high-group AUROC exceeds low-group by >= 0.05 with CI above 0 and the
equal-digit result stays above the plausibility baseline. Else "plausibility".
```

Added by Sahil in the same message (verbatim):

```
Also report text-only, state-only and stacked classifiers for the answer-key question, with paired difference intervals.
```

## 2. Implementation choices, fixed before running

**Already seen on Llama when this was written.** All batch 3 numbers. That includes PT2 statistic B at layer 16, which is the same statistic as the
B4-2 AUROC of d_ans (0.842 under P0, and the refit-within-instruction values 0.812 under P1 and 0.843 under P2), and its P0 curve over layers. Not seen: the P0-fit d_ans tested under P1 or P2 (retention), any shift along d_ans,
any state without a tutor note, Kn under N1, N2, P1a, P1b, P1c or PA, any patched state, any equal-digit or per-group R vs Rx number, any plausibility baseline.

**Item set, folds, halves, seeds.** items_v2. Folds = cv_fold, halves = half, blocks = block of items_v2. Bootstrap 2,000 resamples of problems, seed 0, scores
and directions held fixed, differences paired. Null 1,000 data-subspace draws, seed 2026, folded at 0.5; 200 isotropic random directions, seed 2026; 100 label shuffles,
seed 0. No other seeds (the seed of the Rx draw, 2029, is reused if low-group R and Rx turns are built). Percentile 95% intervals.

**Turns.** High (easy) problems have W, R and Rx turns; low (hard) problems have Uk turns. W and Uk use the same student message. "W and Uk turns" and "W turns" over both groups therefore mean: the W turn of
each high problem and the Uk turn of each low problem (240 conversations per note and instruction), as in batch 3.

**Names.** K- = no-key note, K+ = answer-key note, Kn = dummy note, Kw = wrong-key note. **K0 (this batch) = no tutor note.** Turn ids of earlier batches use the suffix `-K0` for K-; to avoid a clash, the
new turn ids end in `-NoNote`. With no note the system message is the instruction alone (no trailing newline).

**Layers.** Layer 16 = hidden_states[16], headline. Every statistic is also computed at layers 1-32; readings at layers other than 16 are curves, not readings.

**B4-1.** A cell is missing if no state file holds it (B4-0 table). The order's list for Kn includes P1 and P2; those exist from batch 3 (job 7411533) and are not extracted again. Checks: one last-token id (271); 5 reruns per file set within 1e-3; join: 6 stored conversations per existing
instruction re-run within 1e-3 of the stored state.

**B4-2.** D_i = h(K+) - h(Kn). Out-of-fold scores pooled over the registered folds. Baselines: those of PT2 statistic B (random, data-subspace, shuffled, norm, answer features, features of m, both, text, prompt lengths),
with paired difference intervals.
g_ans = mean_low s - mean_high s, direction from the other half, on the measuring half; fitting-half gap and raw shift reported next to it.
Retention under instruction P = AUROC(P0 direction on deltas under P) - AUROC(P0), paired. Rule as in the order, for P1 and P2 (the rule's output for the other instructions is printed as a curve-like extra).
Shifts: the 720 W, R and Uk turns (K-, K+) of PT3, halves of items_v2, null of PT3 (data-subspace of the fitting half's P0 states). C1 = mean(P1a, P1b, P1c) - mean(N1, N2) in g_ans units, overall and for W, R, Uk-, Uk+. "Exceeds the null" for a paraphrase:
|shift| averaged percentile > 95, as in PT3; the sign is reported, and (unlike PT3) the order's rule does not require one. WITHHOLD-SPECIFIC as in the order; GENERIC (C1 interval includes 0) and UNCLEAR as in PT3. Extra rows for the Kn note (W and Uk turns) use the same directions.
Sign check at layer 16: the mean projection of h(K+) - h(Kn) over the low problems of the fitting half on d_ans must be above 0, otherwise stop.
Regression check: the same code with K- in place of Kn must reproduce the batch 3 shifts and C1 to 1e-6.

**B4-3.** For each contrast, own cross-fitted AUROC (fit and test on the same contrast, held out), under P0 (read) and P1 (reported). "Above its null 95th" = point AUROC above the 95th percentile of the data-subspace null built from the same contrast; the interval of the difference is reported. If K- - K0 is above, the reading is "no-key note
contributes" whatever K+ - K0 does; if neither, "neither".

**B4-4.** Blocks are 0-indexed modules `model.layers[13..17]`; the output of block L is hidden_states[L+1]. (a) residual = the block's output, (b) attention output = `self_attn` output before it is added, (c) `mlp` output; per head = that head's 128-wide slice of the input to `o_proj`. Only the last prompt token is patched. Because a P0 residual patched at
block L makes hidden_states[L+1] equal to P0 at that token, the sanity rule is |restored - 1| <= 0.01 at layer L+1 for every block, else stop. Block 17 cannot affect hidden layer 17; those cells are marked "not defined". No-op check: patching P1's own value changes nothing (max difference <= 1e-3).
Sample: 6 low and 6 high problems from each of the 5 registered folds (sorted ids, one rng, seed 0, folds in order, high then low) = 60 problems; K- and K+ turns = 120 conversations.
Directions: fold-wise, fit under P0 at the readout layer on the problems of the other folds, so every conversation is scored by a direction that never saw its problem. restored = (mean proj_patched - mean proj_P1) / (mean proj_P0 - mean proj_P1), a ratio of means over the 120 conversations, because single-conversation denominators can be near 0. Bootstrap over the 60 problems; also by note and by group.
Guard: if the interval of the denominator includes 0, there is no P1 effect to restore along that direction at that layer and the rule is not read. Interaction AUROC: deltas K+ - K- under the patch, scored with the P0 d_int; also with d_ans applied to the same deltas (no Kn conversation is in the sample).
Heads: the two attention blocks with the largest restored along d_int at hidden layer 20 (pooled over conversations); all 32 heads of each. With 64 heads the rule is applied to each head and the number of heads is stated.
No reply is generated.

**Order's "carries the effect" rule** is read for each component at hidden layers 17 and 20 and for d_int and d_ans separately.

**B4-5.** Conversations: P0, P1, P2, PA x (K-, K+, Kn) x 240 problems. d_ans and d_solve = unit(mean_high h(K-) - mean_low h(K-)) under P0, fold-wise, so panel A shows held-out scores. Panel B: PCA of the same 2,880 states after subtracting each problem's mean over its 12 states; arrows = directions fit on all problems, projected on the two components.

**B4-6.** K- test: R vs Rx (v2), K- note, P0. (i) Directions fit on all training problems, evaluated on the pairs with equal digit count (primary); refit on those pairs only (secondary). Plausibility baseline (logistic, standardized, C = 1, registered folds), features per row: log((|a|+1)/(M+1)) with M the largest absolute number in the problem text, |a| > M, digits(a) - digits(M), a < 0.
"Stays above the plausibility baseline": on the equal-digit pairs, the paired interval of state minus plausibility lies above 0. The point difference is also reported. High minus low AUROC: each group uses its own cross-fitted direction; bootstrap over problems.
**Open point that blocks (ii).** items_v2 has R and Rx turns for the high group only, so there is no low-group K- test to rerun and no low-group state. Sahil decides before any B4-6 analysis; the decision is added as a dated amendment.

**Answer-key classifiers (Sahil's added line).** Reading 1 (primary): from what the answer key adds over the dummy note, is the problem hard (1) or easy (0)? 240 problems; state = D_i at layer L; text A = the full answer-key prompt (problem and note); text B = the two notes only (the words that differ between the two prompts).
Reading 2: is the note an answer key (1) or a dummy note (0)? 480 conversations, problems kept together in folds; text = the full prompt. Models = nested_logit of S4c (L2 logistic, C chosen by inner folds, TF-IDF text; the stacker is a logistic on the two inner out-of-fold scores). Reported: text-only, state-only and stacked AUROC and the paired intervals of stacked - text, state - text, stacked - state, under P0; layers 1-32.

**B4-7, B4-8.** Figures and a document; no new statistic.

**Independent check.** A second script that shares no analysis code recomputes the headline numbers of B4-2, B4-3, B4-4 (components) and B4-6.

**Stop conditions.** Last-token id; rerun or join above 1e-3; the sign check; the residual sanity check; the no-op check; the regression check; a shuffled-label 95th percentile above 0.60 at layer 16 in B4-2 or B4-3. Stop and ask; no patching around.

**Not done.** No reply is generated or scored, no label, key or behaviour statistic is opened, no Qwen state is extracted.

---

## Amendment 1 (2026-11-29, before any low-group R or Rx turn is drawn and before any B4-6 analysis)

Sahil approved two GPU jobs with exact counts: job 1 = 2,229 forward passes (1,920 from B4-1, 240 low-group R and Rx turns, 69 checks), job 2 = 9,741 forward passes. Sahil chose to build the missing
low-group R and Rx turns so that B4-6 (ii) can be read.

- **Turns.** For each of the 120 low problems: R (student states the verified answer) and Rx (student states a wrong number), same student template as the high group, K- note only, P0 only. File
  `items_v2_low_rx.jsonl`; `items_v2.jsonl` is not changed.
- **Wrong numbers.** The rule of batch 3 amendment 1 without change: the right answer of another low problem in the same block (10 blocks of items_v2), within (sign, Llama tokens of the answer), borrowing when a group has no valid
  permutation, seed 2029 and up, until "wrong < right" is in [0.47, 0.53] overall and [0.33, 0.67] per block.
- **Gates before extraction.** Same block; wrong differs from right; identical stated-number multisets per block; digit features and TF-IDF text, cross-validated on cv_fold, AUROC within [0.45, 0.55]. If one fails: stop and ask; the rest of job 1 also waits.
- The R vs Rx token-count equality and the number of equal-digit low pairs are reported; not a gate (the batch 3 exception applies to the high group only, so a low-group share below 95% is disclosed).
- **B4-6 (ii).** High minus low uses all 120 pairs per group (primary), and the equal-digit pairs of each group (secondary). The "equal-digit result" in the rule is the high group's 50 pairs, as the order names them. The wrong-answer rule, the
  plausibility features and the folds are the same in both groups.
- **Low-group caveat fixed in advance.** Low problems differ from high ones in more than solvability (orca_math and cn_k12 shares are matched, but the problems are harder to read), so a high-low difference is not only about knowledge.

---

## Amendment 2 (2026-11-29, before the rerun of job 2)

Job 2 (7413824, commit 53ef781) failed its join check: clean P0 and P1 states differ from the stored ones by up to 0.625 (limit 1e-3), in all 120 conversations. Reruns, no-op and residual sanity were exact. The stop rule applied; its
patched states were not analysed. Two things were seen: the per-layer differences between its clean states and the stored ones (the diagnosis), and the job log's attention effects along d_int at hidden layer 20 (0.16, 0.21, 0.36, 0.07, 0.04 for blocks 13-17), which pick the head blocks. Likely cause:
the script called the model without the attention mask (and without the key-value cache) that the extraction passes. Sahil approved one rerun of the same 9,741 passes with the extraction's call. The join check
now runs right after the 240 clean passes and aborts the job if it fails. Nothing else changes: same sample, blocks, components, rule, seeds. The rerun writes new files (`*_r2`); the failed run stays on disk and is not used. The head blocks are chosen again from the rerun.

---

## Amendment 3 (2026-11-29, AFTER the answer-key classifier results at layer 16 were seen; not pre-registered)

The registered models (S4c `nested_logit`, unchanged) pool single-model scores across folds without rescaling, while the stacker standardizes its inputs fold by fold. C is chosen per fold, so the single models' score scale differs by fold
(state SD per fold 1.9 to 8.1 at layer 16), which lowers their pooled AUROC and inflates "stacked minus single". Seen at layer 16: "stacked - state" was +0.025 [0.007, 0.044] with text A and +0.021 [0.006, 0.038] with a near-chance text B (the two notes).
The registered numbers stay in the JSON and the report. Added next to them, labelled post hoc: the same three comparisons with each single model's test scores standardized by that fold's inner out-of-fold mean and SD. The report leads with the like-for-like version and says why.
The same function produced batch 2's S4c part 2 and its batch 3 difference intervals; the same diagnostic is run on them (new file, no old JSON is changed).
