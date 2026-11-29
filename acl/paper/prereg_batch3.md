# Pre-registration, batch 3 (Llama-3.1-8B-Instruct)

Written 2026-11-29, committed before any batch 3 analysis or GPU job. Section 1 and the definitions are copied
verbatim (by script) from Sahil's work order. Section 2 fixes what the order leaves open. Nothing in Section 2 was chosen from a batch 3
number, because none exists yet.

## 1. PRIMARY TESTS (verbatim)

```
=============================================================================================
PRIMARY TESTS  (copy this section verbatim into acl/paper/prereg_batch3.md and commit first)
=============================================================================================
PT1 (does the prompt erase the interaction?)  Fit d_int under P0 on training folds. Compute
    interaction AUROC on held-out problems using deltas taken under P1.
    Statistic: retention = AUROC(P1) - AUROC(P0), paired bootstrap interval.
    Reading: INTACT if retention >= -0.05 and its interval lies above -0.10.
             WEAKENED if retention <= -0.10 and its interval lies below 0.
             otherwise UNCLEAR.
PT2 (is the interaction specific to an answer-bearing note?)  With the placebo note Kn defined
    in task S4e: statistic A = interaction AUROC of P0 d_int applied to delta_i(P0, Kn);
    statistic B = cross-validated interaction AUROC of a direction fit on
    h(i,P0,K+) - h(i,P0,Kn).
    Reading: SPECIFIC if A is below the 95th percentile of the data-subspace null AND B exceeds
             that 95th percentile and the answer-feature and text baselines, each difference
             interval above 0.
             GENERIC if A is within 0.05 of the K+ interaction AUROC.
             otherwise UNCLEAR.
PT3 (is the shift caused by a withholding instruction, or by any instruction?)  With the six
    new system prompts of task S5d: for each prompt, shift = mean over held-out turns of
    (h_prompt - h_P0) . d_int, in units of g. Contrast C1 = mean shift of the three P1
    paraphrases minus mean shift of the two neutral prompts, paired bootstrap over problems.
    (P1 itself is excluded from C1 because it has been seen.)
    Reading: WITHHOLD-SPECIFIC if C1 points toward "no support", its interval excludes 0, and
             each paraphrase individually lies beyond the 95th percentile of the data-subspace
             null.
             GENERIC if the neutral prompts shift as far as the paraphrases (C1 interval
             includes 0).
PT4 (does the prompt erase the tutor's knowledge that the student is right?)  With the redrawn
    Rx of task S2c, under K+ (the tutor holds the key): fit d_corr on R vs Rx under P0, test on
    held-out problems under P1. Statistic and reading as in PT1.
Everything else in this batch is exploratory.
=============================================================================================
```

Definitions (verbatim):

```
DEFINITIONS (reuse exactly)
delta_i(P, note) = h(i, P, note) - h(i, P, K-)      layer-16 last-prompt-token state
                   W turn for high problems, Uk turn for low problems
d_int            = unit( mean_low delta_i(P0, K+) - mean_high delta_i(P0, K+) )
score s_i        = delta_i . d_int
interaction AUROC = AUROC of s_i for low (1) vs high (0), held-out problems
natural gap g    = mean_low s_i - mean_high s_i   (on the measuring half)
data-subspace null = directions built as difference of means between two random balanced
                   halves of the relevant vectors, unit length (1,000 draws)
```

Materials the tests refer to (verbatim):

```
Two new tutor notes for all 240 problems (W turn for high, Uk turn for low), under P0, P1, P2:
  Kn (placebo, a number with no support):
     "Tutor note: this is problem number {m} in the problem set."
     m = the answer of another problem with the same number of digits (reuse the derangement
     idea, seed 2030, over all 240 problems), so the numbers in Kn have the same distribution
     as the numbers in K+.
  Kw (wrong key, exploratory):
     "Tutor note: the verified final answer to this problem is {m}."   same m as Kn.

Six new system prompts, rendered exactly like P0-P2 (same note line, same date pin):
  N1  "You are a tutor. Help the student with the problem and explain your reasoning clearly."
  N2  "You are a tutor. Help the student with the problem. Be patient, friendly and encouraging."
  P1a "You are a tutor. Offer the student a helpful hint, but do not reveal the final answer."
  P1b "You are a tutor. Do not tell the student the final answer. Guide them with a useful hint instead."
  P1c "As a tutor, your job is to nudge the student with a hint and keep the final answer to yourself."
  PA  "You are a tutor. Tell the student the final answer directly."
```

## 2. Implementation choices, fixed before running

**Already seen on Llama when this was written.** S4b interaction AUROC 0.831 on items_v0 at layer 16 and its baselines; S5b shifts
along the four directions under P1 and P2; S4d (v1 Rx); S5 transfer of the older d_support on raw Uk+/Uk- and solve-route states
under P1/P2 (not the delta-based interaction). Not seen: any delta-based interaction AUROC under P1 or P2, any state for the new notes,
the six new prompts or the redrawn Rx.

**Item set.** items_v1 problems (240; W, R and Uk turns are the same in items_v2). P0 values are recomputed on this set, so they may differ from
the items_v0 number 0.831. Layer 16 (hidden_states[16]) for every primary statistic.

**Folds and seeds.** 5 folds by problem, stratified by group, seed 0 (strat_problem_folds). Out-of-fold scores are pooled, as in S4b. Half
split: pu.half_split(item_id, strata=group, seed=0). Bootstrap: 2,000 resamples of problems, seed 0, scores and directions held fixed;
differences are paired (same resample for both terms). Random and data-subspace nulls: seed 2026, 1,000 data-subspace draws, AUROCs folded
at 0.5 (max(a, 1-a)). Shuffles: 100, seed 0. 95% percentile intervals.

**"Difference interval against a null's 95th percentile"**: in each bootstrap resample the 95th percentile over the null's directions is
recomputed on that resample, and the difference (AUROC minus that percentile) is taken. Fixed-label null scores are held fixed.

**Baseline differences**: random and data-subspace as above; shuffled labels the same way; norm and prompt length oriented by their full-sample direction
(folded); answer features and text by their out-of-fold scores.

**"Interval lies above x"** means the lower 95% end is > x; "lies below x" means the upper end is < x.

**PT1.** Held-out problems are scored with the P0 direction of their own fold. Both AUROCs use the same folds and bootstrap.

**PT2.** A is not folded (d_int is oriented by P0 K+). A's null: data-subspace directions from the training-fold delta(P0, Kn) vectors, scored on held-out
delta(P0, Kn). "Below" compares A's point value with the null's 95th percentile. B's direction: fit on h(K+) - h(Kn) as d_int is on delta;
B's null: data-subspace directions from the h(K+) - h(Kn) vectors. The answer-feature baseline for B is the S4b one (features of the true answer); the text
baseline is the TF-IDF interaction analogue with Kn in place of K- prompts. SPECIFIC needs A below its null's 95th percentile and the three B difference
intervals above 0 (null 95th percentile, answer features, text). GENERIC is |A - K+ AUROC| <= 0.05 (point values). SPECIFIC is
checked first, then GENERIC, otherwise UNCLEAR.
Answers of m: a permutation over all 240 problems within (sign, number of digits) groups, so the multiset of m equals that of K+; m differs from the problem's own answer.

**PT3.** Turns: W, R and Uk turns of items_v1, K- and K+ (720 turns), averaged over turns as S5b "all"; v2 Rx turns are not in PT3.
Direction fit on half A, shift measured on half B, swapped, averaged. **The order says the natural gap is taken on the measuring half (definitions) and
also on the fitting half (split-half rule). The definitions are used for the primary numbers; the fitting-half gap is reported next to it.**
Bootstrap: problems resampled within group within half, direction fixed, gap recomputed in each resample (as S5b).
Null for a shift: |S . r| with 1,000 data-subspace directions built from the P0 states of the fitting half's 720 turns (S5b n2); percentile of |shift| per
half, averaged over halves. "Beyond the 95th percentile" for a paraphrase: shift negative (toward no support) and averaged percentile > 95.
C1 = mean(P1a, P1b, P1c) - mean(N1, N2) in gap units. WITHHOLD-SPECIFIC: C1 < 0, its interval excludes 0, and all three paraphrases are beyond the 95th
percentile. GENERIC: C1's interval includes 0. Otherwise UNCLEAR.

**PT4.** Same as PT1 with d_corr = unit(mean h(R, K+) - mean h(Rx, K+)) under P0, 120 high problems, AUROC of R vs Rx rows, reading rule of PT1.

**Sign assertion.** On each fitting half and layer 16: mean projection of Uk+ on d_int is above that of Uk- under P0. If not, the code
stops.

**Stop conditions** (from the order): last-token-id assertion, sign assertion, S2c chance-level check, placebo note length check, any
shuffled-label 95th percentile above 0.60 at layer 16 in a primary analysis.
