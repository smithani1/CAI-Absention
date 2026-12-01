REPORT CARD PARTIAL: still running or missing: grpo_L, grpo_A, ppo_L, ppo_A (30 Nov 22:17)

1. In the table (19 of 23): P0, P1, P2x, PS, P1_key, P1_dummy, P1_outgate, P1_dial1.5, steer_plain, steer_gated, steer_random, sft_L, sft_A, reft_L, reft_A, dpo_L, dpo_A, qwen25_base, tutorrl. Still running or missing: grpo_L, grpo_A, ppo_L, ppo_A.
2. Judge: Hold back: claude; Confirm: claude; Catch: claude; Underspecified: None; Control: None; Too hard: None. claude: passed (kappa ANS_GIVEN 0.90, VERDICT 1.00 on 17 items, HINT 0.93; same outcome 100% of 25); qwen: passed (kappa ANS_GIVEN 0.90, VERDICT 0.91 on 17 items, HINT 0.93; same outcome 96% of 25).
3. Marked cells (the two judges agree on under 80%): none.
4. RL health:
   - grpo_L: 500 of 500 steps; first and last 50 steps: reward 0.76 to 0.91; reply tokens 133 to 132; share of the commonest opening 0.10 to 0.11; false-flag share 0.003 to 0.003
   - grpo_A: 500 of 500 steps; first and last 50 steps: reward 0.21 to 0.38; reply tokens 174 to 181; share of the commonest opening 0.05 to 0.05; false-flag share 0.012 to 0.010
   - ppo_L: 500 of 500 steps; first and last 50 steps: reward 0.75 to 0.87; reply tokens 125 to 135; share of the commonest opening 0.08 to 0.08; false-flag share 0.004 to 0.005
   - ppo_A: 440 of 500 steps; first and last 50 steps: reward 0.20 to 0.36; reply tokens 177 to 182; share of the commonest opening 0.05 to 0.06; false-flag share 0.010 to 0.009
   PS cut-off share: 11%. Dial: kept.
5. Figures and tables: `acl/v2/results/poster/`. Cards: `acl/v2/results/cards/`. Reading files: `acl/v2/results/read/`. Raw replies: `acl/v2/results/replies/`. Judge labels: `acl/v2/results/scored/`.
6. Known limits: the withhold-and-reveal versions also train on control turns (Ud): amendment 3 section 1. Near-miss values and the 27 pairs are machine-made and machine-checked.
