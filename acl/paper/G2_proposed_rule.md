# G2: proposed rewording

**Status: proposal, not adopted.** Drafted 2026-11-29 by the agent for Sahil, Abdel and Araz to accept, change or reject.
The current G2 wording in the work orders is unchanged. This file gives no pass or fail verdict.

## Why the current test needs replacing
- The support half of G2 scores d_support on raw Uk+ vs Uk- states. Those two prompts differ only in the tutor
  note, and the note text alone separates them: random directions reach 0.978 at the 95th percentile
  (`directions_P0.json`). d_support was built to remove the note effect, so the score on this contrast cannot be read.
- The withhold-or-confirm half uses d_WR, whose two classes differ in the student's words (text baseline 1.000).

## Proposal A: support, by the interaction test (task S4b)
For each problem, delta_i = h(i, K+) - h(i, K-). The direction is the mean delta of the unsolvable group minus the mean delta
of the solvable group, fit on training folds. Score: held-out AUROC of delta_i . d (unsolvable vs solvable), pre-set layer.

Proposed rule (both thresholds are carried over from the current G2, not chosen from the S4b result):
1. held-out AUROC >= 0.75 at the pre-set layer (Llama: 16; second model: half depth, as S11 fixes), **and**
2. AUROC at least 0.10 above each of: text interaction baseline, answer features, prompt length (folded), **and**
3. above the 95th percentile of random directions, data-subspace random directions and shuffled labels, **and**
4. the shuffled-label 95th percentile is below 0.60 (validity check; otherwise the test is void).

The team should decide whether condition 2 applies to point estimates or to the lower end of a bootstrap interval of the
difference. The difference intervals for S4b have not been computed.

**Post hoc warning.** The Llama S4b numbers were seen before this rule was written. A rule adopted now is therefore not a
pre-registered test on Llama. The clean use is prospective: adopt the wording first, then apply it to the second model (S11). For Llama, report the numbers with all baselines and label the rule as adopted after the fact.

**What passing would and would not mean.** cos(d_key_low, d_key_high) is 0.958 at layer 16: the note moves solvable
and unsolvable problems almost identically. A high interaction AUROC says a small remaining part of the note effect differs between
the groups in a consistent direction. It does not show that this part is a "support" signal, and any group
difference in how the note is processed counts towards it.

## Proposal B: withhold-or-confirm, by d_correct (task S4d)
The R vs Rx contrast was meant to be text-matched. **As built in items_v1 it is not a valid gate.** The wrong number is
answer + 1 for 115 of 120 problems, so the stated number itself predicts the class (text baseline 0.604, digit features
0.660, "the smaller number is right" orders 0.958 of pairs; `correct_direction_diagnostics_llama.json`).

Proposed before any gate uses d_correct:
1. Redraw the wrong numbers so that the stated-number distribution is the same in R and Rx. Suggested: a seeded derangement of
   the right answers among high problems within the same (sign, number of digits, last-digit parity) stratum, with no
   problem receiving its own answer or a number in its own text. Strata of one problem need a fallback rule.
   (Cost: 240 new Rx turns x 3 prompts, about one minute of H100 time. Needs a new item version and approval.)
2. Validity check before looking at hidden states: text and digit-feature baselines within 0.50 +/- 0.05, both AUROC and pairs.
3. Gate on K-, P0, pre-set layer: share of held-out pairs ordered correctly and AUROC, each above the 95th percentile of random,
   data-subspace and shuffled controls and at least 0.10 above the text and digit baselines, plus a same-number matched
   check. K+ is only the upper reference, because the note states the answer.

## Decisions for the team
| # | Question | Options |
|---|---|---|
| 1 | Replace the support half of G2 with Proposal A? | accept / edit / reject |
| 2 | Condition 2 on point estimates or interval ends? | point / interval |
| 3 | Llama: report as post hoc, with the rule tested on the second model? | yes / no |
| 4 | Redraw Rx before d_correct is used for anything? | yes (new item version) / no (drop d_correct from G2) |
