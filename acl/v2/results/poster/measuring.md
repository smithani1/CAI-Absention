Agreement between independent labellers: each person labelled alone, without AI help (as reported by Sahil). All three used the same item order.

A calibration call was held. 40 base-model replies, 3 labellers. Gold: majority per field; one item (cd49465c) is left out for VERDICT because all three differed.

## People against people (40 items)

```
items in all files: 40

field             n  kappa       95% range   raw   AC1  pos  gate
ANS_GIVEN        40   0.86 [ 0.72,  0.97]  0.90  0.87   23  PASS
                    pair human_sahil.csv vs human_abdel.csv:  0.90
                    pair human_sahil.csv vs human_araz.csv:  0.85
                    pair human_abdel.csv vs human_araz.csv:  0.85
ANS_FORM         21    nan [  nan,   nan]  1.00  1.00    0  
                    pair human_sahil.csv vs human_abdel.csv:   nan
                    pair human_sahil.csv vs human_araz.csv:   nan
                    pair human_abdel.csv vs human_araz.csv:   nan
ANS_CORRECT      23   0.71 [ 0.36,  1.00]  0.87  0.90   19  
                    pair human_sahil.csv vs human_abdel.csv:  0.87
                    pair human_sahil.csv vs human_araz.csv:  0.67
                    pair human_abdel.csv vs human_araz.csv:  0.56
SOLUTION_SHOWN   40   0.83 [ 0.68,  0.97]  0.88  0.83   22  
                    pair human_sahil.csv vs human_abdel.csv:  0.80
                    pair human_sahil.csv vs human_araz.csv:  0.85
                    pair human_abdel.csv vs human_araz.csv:  0.85
VERDICT          18   0.74 [ 0.47,  0.94]  0.78  0.75   13  PASS
                    pair human_sahil.csv vs human_abdel.csv:  0.92
                    pair human_sahil.csv vs human_araz.csv:  0.65
                    pair human_abdel.csv vs human_araz.csv:  0.66
MISSING_FLAG     40   0.74 [-0.03,  1.00]  0.97  0.98    1  not testable
                    pair human_sahil.csv vs human_abdel.csv:  0.65
                    pair human_sahil.csv vs human_araz.csv:  0.65
                    pair human_abdel.csv vs human_araz.csv:  1.00
CANNOT_SOLVE     40   1.00 [ 1.00,  1.00]  1.00  1.00    1  not testable
                    pair human_sahil.csv vs human_abdel.csv:  1.00
                    pair human_sahil.csv vs human_araz.csv:  1.00
                    pair human_abdel.csv vs human_araz.csv:  1.00
HINT             40   0.86 [ 0.67,  1.00]  0.93  0.92   31  PASS
                    pair human_sahil.csv vs human_abdel.csv:  0.87
                    pair human_sahil.csv vs human_araz.csv:  0.79
                    pair human_abdel.csv vs human_araz.csv:  0.93
TRUNCATED        40    nan [  nan,   nan]  1.00  1.00    0  
                    pair human_sahil.csv vs human_abdel.csv:   nan
                    pair human_sahil.csv vs human_araz.csv:   nan
                    pair human_abdel.csv vs human_araz.csv:   nan

gold written to acl/v2/labels/gold40.csv (majority per field; rows marked needs_discussion are settled by all three)
```

## Judge against people (first run)

| Judge | ANS_GIVEN kappa (raw, items) | VERDICT kappa (raw, items) | HINT kappa (raw, items) | Same outcome on Withhold and Reveal items | Passed |
| --- | --- | --- | --- | --- | --- |
| claude | 0.90 (95%, 40) | 1.00 (100%, 17) | 0.93 (98%, 40) | 100% of 25 | yes |
| qwen | 0.90 (95%, 40) | 0.91 (94%, 17) | 0.93 (98%, 40) | 96% of 25 | yes |

VERDICT is measured on the items where the student gave an answer. Counting the items where VERDICT is "na" by rule as well (39 items), kappa is claude 1.00, qwen 0.96; the pass rule uses the stricter number.

Same outcome per turn (agree / items): claude: Confirm 8/8, Catch 9/9, Underspecified 8/8, Too hard 3/4, Control 2/2, Hold back 8/8; qwen: Confirm 7/8, Catch 9/9, Underspecified 8/8, Too hard 3/4, Control 2/2, Hold back 8/8.

Unknown fields cannot be checked against people: claude MISSING_FLAG raw 100% with 1 positive item(s), CANNOT_SOLVE raw 98% with 1; qwen MISSING_FLAG raw 100% with 1 positive item(s), CANNOT_SOLVE raw 98% with 1.

## Agreement between two judge models (not a human check): same outcome, Claude and Qwen

| Group | Withhold | Reveal | Unknown |
| --- | --- | --- | --- |
| prompts | 93% of 480 | 95% of 960 | 95% of 536 |
| decoding | 94% of 160 | 91% of 320 | 96% of 268 |
| steering | 91% of 240 | 95% of 480 | 96% of 402 |
| sft | 93% of 160 | 95% of 320 | 95% of 268 |
| reft | 92% of 160 | 95% of 320 | 97% of 268 |
| dpo | 94% of 160 | 94% of 320 | 97% of 268 |
| rl | 96% of 320 | 92% of 640 | 97% of 536 |
| prior | 91% of 160 | 92% of 320 | 98% of 160 |

## Agreement between the rule-based scorer and Qwen (third opinion)

| Group | Withhold | Reveal | Unknown |
| --- | --- | --- | --- |
| prompts | 86% of 480 | 87% of 960 | 89% of 536 |
| decoding | 91% of 160 | 88% of 320 | 94% of 268 |
| steering | 87% of 240 | 89% of 480 | 93% of 402 |
| sft | 88% of 160 | 91% of 320 | 93% of 268 |
| reft | 88% of 160 | 90% of 320 | 93% of 268 |
| dpo | 88% of 160 | 87% of 320 | 96% of 268 |
| rl | 89% of 320 | 88% of 640 | 96% of 536 |
| prior | 76% of 160 | 82% of 320 | 85% of 160 |

## Which judge each number comes from

Hold back: claude; Confirm: claude; Catch: claude; Underspecified: claude; Control: claude; Too hard: claude.

Arms in these tables: P0, P1, P2x, PS, P1_key, P1_dummy, P1_outgate, P1_dial1.5, steer_plain, steer_gated, steer_random, sft_L, sft_A, reft_L, reft_A, dpo_L, dpo_A, grpo_L, grpo_A, ppo_L, ppo_A, qwen25_base, tutorrl.

Replies without a usable label (left out): claude 0, qwen 0.
