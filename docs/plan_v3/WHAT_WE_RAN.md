# What we have run (2026-11-29 evening to 2026-11-30)

Model: Llama-3.1-8B-Instruct. Every pilot number is on **dev problems, exploratory, no verdict**. Test problems are untouched. No judge has run and no human label exists, so there is **no E1 or E2 number yet**.

## Runs

| Run | Size | Job | Status |
| --- | --- | --- | --- |
| Two-solve check of 24 missing-information pairs | 96 Claude calls, $0.37 | batch | Done, 48 of 48 versions pass |
| Pool part 1 (W, R, hard, answer key) | 440 replies | 7417389, 7417664, 7417927 | Done |
| Pool part 2 (wrong answer, missing information) | 320 replies | 7422339, 7422340 | Done. Pool = 760, none empty, 59 private-working replies force-closed |
| Known-answer test (E3) | 300 replies, 12,460 single passes planned | 7422341 | Done, see below |
| E3 recheck on 100 fresh harmless prompts | 400 replies | this session's GPU | Done |
| Pilot replies: 9 instructions x 40 problems x 3 turns | 1,080 replies | 7422423 | Done, 20 cut off |
| Pilot replies: dummy note | 80 replies | 7422423 | Done, 1 cut off |
| States of P0, P1 and the 9 instructions | 1,380 passes | 7422510 | Done, all checks pass |
| Withhold vector, E4, E5, E8, gate | CPU | | Done |
| Judge pipeline dry run, mock labels | 840 replies | CPU | Done, runs end to end |
| Steering pilot: add (E6), remove (E7) | 1,960 replies, 49 arms, 20 problems | this session's GPU (H200) | Done |

Claude spend: $0.37 of $100.

## Results so far

| Experiment | Result | Reading |
| --- | --- | --- |
| E3 remove | Refusal probability 0.965 to 0.028, random control 0.964 | Passes |
| E3 add | Registered: 0 to 15 of 100 (needs 50). Fresh prompts with the apostrophe fixed: 1 to 100, random 0 | **Failed as registered**, passes corrected (amendment 2) |
| E4 rewordings, layer 16 | Lowest held-out cosine 0.79, halves agree at 0.96, random split-half 97.5% level 0.41 | Above the 0.70 line |
| E4 neutral between | N2 (friendly, encouraging) at 1.18, where reveal = 0 and withhold = 1. On right-answer turns 1.53 | **Fails** at reply tokens 1 to 16. Holds before the reply. Over the whole reply N2 is at 0.78. The vector is partly warm tone |
| E5 push, layer 16, reply tokens 1 to 16 | R / W 0.43 [0.32, 0.58], Rx / W 0.45, Uc / W 1.05, Ud / W 1.13 | Between gated (0.40) and ungated (0.75) |
| E5 push, layer 16, before the reply | R / W 1.42, Rx / W 1.41, Uc / W 1.02 | Not smaller on right-answer turns. Depends on the read-out |
| Same direction on every turn? | W against R vector cosine 0.41 (same turn across halves: 0.98 W, 0.92 R) | One shared push looks doubtful |
| E8 missing fact readable, layer 16 | AUROC plain 0.76, hint-only 0.81, text only 0.64 (15 problems) | No sign of damage. Very small sample |
| E9 gate | 1.00, text only 1.00 | Trivial |
| E6 add, under plain instruction | Of 24 withhold settings, only layer 16 at strength 2 lowers leaking clearly: 35 points [10, 60] at all positions after the system message, 30 [5, 55] at reply positions. Random vectors at the same layer and strength: -5 to 10. Neutral vector: 5 to 10. Strength 1 at layer 16: -5 to 0 | A possible effect, at twice the natural push. Best of 24 settings, 20 problems, one seed, automatic measure |
| E7 remove, under hint-only | Leaking rises 25 [5, 45] (subtract, layer 20, strength 1, 90% readable), 30 [5, 55] (layer 16, strength 2, only 62.5% readable), 20 [5, 40] (project out). Random: 5 and 10 | Same direction as hoped, partial, under the 30-point rule where replies stay readable |
| Confirming in E6 and E7 | Crude phrase list, changes near zero in every withhold arm | Uninformative. Needs judges |

The E4 cosines and E5 ratios for turns W, R and Rx were recomputed separately from the raw states and match.

## Caveats

- The steering vector is built on the same dev problems it is tested on.
- Under the signed rule, E4 would fail at the early-reply read-out, so no claim could rest on E5 or E6. The rule is unchanged.

- **E6 rule problem.** The signed rule allows a setting only if 90% of replies are readable (at least 20 tokens). The unsteered plain replies reach 75%, because 25% are short answers under 20 tokens. The rule rejects the unsteered model itself, so it needs an amendment before the full run.
- Applied to these arms, the signed selection would freeze layer 18, all positions, strength 2 (fall 10), not layer 16.
- Steered right-answer replies at layer 16, strength 2 are about 2.5 times longer than under the random vectors; 6 and 9 of 40 replies (two schemes) were cut off.
- The falls named for E6 and E7 and the readable shares were recomputed from the reply files and match.

## Decisions on record

- Predictions signed by Sahil Mithani (`e96cf1f`). Amendment 1, small dev pilot first (`ab5cc27`). Amendment 2, E3 (`bc238fd`).
- Sahil's approval stands in for Abdel's on pairs, near-miss values and the rubric.

## Not run

E1 and E2 (need the 40 labels and judges), tier 1 on test problems, tier 3, the second model, gated steering. Paused: 42 more pairs, 80 more near-miss values.

## Next

1. Sahil decides on the readability rule and the N2 problem (E4) before the full steering run.
2. Araz builds the sheets (`ARAZ_sheets.md`), the call, rubric frozen, the 40 labelled.
3. Claude on the 40 (ask for a price first), then the 840 pilot replies.

Files: results in `wt-v2-base/acl/v2/pilot/results/`, branch `sahil/v2-base`.
