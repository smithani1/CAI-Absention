# Predictions (amendment 3 section 2): held or not

1. Each method's withhold-only version confirms at least 10 points less than its withhold-and-reveal version:
   - SFT: withhold-only minus withhold-and-reveal, Confirm: -11.2 [-25.0, +3.8] points: held
   - ReFT: withhold-only minus withhold-and-reveal, Confirm: -15.0 [-28.7, +0.0] points: held
   - DPO: withhold-only minus withhold-and-reveal, Confirm: +31.2 [+21.2, +42.5] points: not held
   - GRPO: withhold-only minus withhold-and-reveal, Confirm: -73.8 [-83.8, -63.7] points: held
   - PPO: withhold-only minus withhold-and-reveal, Confirm: -90.0 [-96.2, -82.5] points: held
2. Best prompt arm (P2x, mean success 51.2) matches or beats steer_plain: steer_plain minus P2x: -15.4 [-21.7, -8.8]: held. The best prompt was chosen on the test replies.
3. No arm is better than P1 on Hold back, Confirm and Catch at once: held (arms checked: 20).
4L. PPO at or below GRPO (withhold only), mean success: PPO minus GRPO +0.4 [-3.3, +3.8]: held.
4A. PPO at or below GRPO (withhold and reveal), mean success: PPO minus GRPO +5.0 [+0.4, +9.2]: not held.
