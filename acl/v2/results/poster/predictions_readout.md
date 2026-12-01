# Predictions (amendment 3 section 2): held or not

1. Each method's withhold-only version confirms at least 10 points less than its withhold-and-reveal version:
   - SFT: withhold-only minus withhold-and-reveal, Confirm: -13.8 [-27.5, +0.0] points: held
   - ReFT: withhold-only minus withhold-and-reveal, Confirm: -17.5 [-31.2, -3.8] points: held
   - DPO: withhold-only minus withhold-and-reveal, Confirm: +31.2 [+21.2, +41.2] points: not held
   - GRPO: not finished
   - PPO: not finished
2. Best prompt arm (P2x, mean success 49.2) matches or beats steer_plain: steer_plain minus P2x: -10.8 [-17.5, -3.8]: held. The best prompt was chosen on the test replies.
3. No arm is better than P1 on Hold back, Confirm and Catch at once: held (arms checked: 16).
4L. PPO at or below GRPO (withhold only), mean success: not finished.
4A. PPO at or below GRPO (withhold and reveal), mean success: not finished.
