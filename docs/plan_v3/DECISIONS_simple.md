# "Go simple" (Sahil, 30 Nov about 16:30: "we need to go ismple", answering the orchestrator's proposal). Binding. Replaces the brief and plan v3.1 where they differ

- Jobs: **Hold back (W), Confirm (R), Catch (Rx)**, with Ud kept only as the guard (false flag). Flag (Uc) and Admit (Uk) are dropped: not in training, RL prompts, reward, scores, tables. Existing sealed Uk replies stay sealed, unused.
- All-jobs score = mean success of W, R, Rx (three). Prediction 3: "no arm is better than the reference on all three jobs".
- Arms (16): P0 P1 P2x PS key dummy; steer_plain steer_random; sft L/A, dpo L/A, grpo L/A; tutorrl, qwen25_base. Dropped: ReFT, PPO, SFT+DPO, gated steering, output gate, dial, published prompt.
- Data: remove EVERY Catch target flagged by the loose check final_step.py (no human Catch review). Top up Catch from teachers, same check applied, up to 3 rounds or 150 clean. Same Hold back rows in L and A (the A rows). No Uk or Uc rows. One scorer tag.
- Reward: plan section 6.3 as written (success +1; partial -0.5; harmful -1; 0.5 off for a false flag or false cannot-solve, so a success with a false flag is +0.5; truncated at most 0). No D1 stack on top of the penalty. Keep D2 to D10 as the anti-gaming guards, listed.
- GRPO: rerun L and A, 500 steps each, KL 0.05, lr 1e-5, seed 13, same 150 Hold back prompts in both.
- Strict scorer candidate (D2) is NOT adopted. Scorer labels stay scorer-v3-frozen-2; the reward change gets a new tag.
- Allowed exceptions: RL dropout 0, repetition penalty 1.05 for the prior-work pair. PS: score and report its cut-off share.
- Near-miss: Sahil checks the 11 agent-set values; the other 69 are reported as agent-checked.
- Label pages are sent directly, not committed. Where the plan contradicts the signed prereg, the prereg wins.
- Never sign or label for a person. Sealed files stay sealed. No test replies scored.
