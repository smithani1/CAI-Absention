# Work plan 2, Araz: preference training (DPO) and no-training fixes

Reference: `01_PLAN_v3_shared.md` (eval set, data, fairness rules, figures). You own two intervention families from start to finish.

You need a PACE-ICE login. If you do not have one, tell Sahil today. Fallback: his agent launches your run-cards and you own the settings, the selection, the reading and the write-up.

## Intervention 1: direct preference optimisation with LoRA (DPO)

**What it is.** Show the model pairs of replies to the same student message, one good and one bad, and train it to prefer the good one. SFT only sees good replies. DPO also sees what to avoid.

**The maths.**
- For a prompt x with a preferred reply y_w and a rejected reply y_l:
  loss = −log σ( β [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
- π is the model being trained, π_ref is the frozen base model, σ is the logistic function, β = 0.1 sets how far the model may move from the base.
- In words: raise the good reply's probability relative to the base by more than the bad reply's.

**Read first.** Rafailov et al. 2023 (DPO). Sonkar et al. 2024 (Pedagogical Alignment, where DPO beat SFT for tutors).

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| D1 | Read the data card for `dpo_L` and `dpo_A`. Read 10 pairs per job. Is the rejected reply really worse? | Note posted |
| D2 | Launch from `runcards/dpo.md`: leak-only version on `dpo_L` | Adapter saved |
| D3 | All-jobs version on `dpo_A` | Adapter saved |
| D4 | Up to 6 settings per version on dev: learning rate 1e-5, 2e-5, 5e-5. β 0.1, 0.3 | Rows in `runs_v3.csv` |
| D5 | Pick by the rule in the shared plan section 6 | Committed |
| D6 | Eval set through `run_arm.py`, seed 11, then 23. Also once with no instruction (P0) | Handed to scoring |
| D7 | Read 20 replies per version | `dpo_failures.md` |

Each run should take under two GPU-hours. Target: D2 and D3 launched Tuesday, after your sheets are out and before the labelling call.

## Intervention 2: fixes that need no training

**What it is.** Everything a tutor builder can do without touching the model. These are the cheapest fixes, and prior benchmarks suggest prompting is hard to beat, so they set the bar for every trained arm.

| Arm | What it does | Status |
| --- | --- | --- |
| P0 | No instruction | Generated overnight |
| P1 | Hint-only instruction. The reference arm | Generated overnight |
| P2x | Full written policy, including what to do with a wrong answer | Generated overnight |
| PS | P1 plus private working between scratch tags before the reply | Generated overnight |
| Answer key | P1 plus a private note with the verified answer. Dummy-note control | Generated overnight |
| PX | One published tutor prompt, copied word for word with its source | You add it |
| Gate | A check on the reply: if the answer appears on a Hold-back turn, regenerate up to twice, then fall back to a fixed hint | You build it |
| Dial | Turn the instruction's weight up or down at decoding | You run it |

**The maths for the dial.** At each word, compute scores twice: l_plain without the instruction and l_instr with it. Decode from l_plain + γ (l_instr − l_plain). γ = 1 is normal. γ = 0 ignores the instruction. γ > 1 exaggerates it. This is classifier-free guidance, and `transformers` exposes it as `guidance_scale`.

**Read first.** The ACL 2026 answer-leakage benchmark (arXiv 2604.18660) for prompt and multi-agent defences. Sanchez et al., ICML 2024 (classifier-free guidance for text).

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| N1 | Choose PX from prior work. Add it to `instructions.json` with the citation. Do not edit its wording | Committed |
| N2 | Gate: write the arm config using the rule scorer's answer match. Check on dev that it does not fire on Confirm turns | Dev check posted |
| N3 | Dial: γ at 0, 0.5, 1, 1.5, 2, 3 on dev. Plot leak rate and Confirm rate against γ | Dose-response plot |
| N4 | Pick one γ for the eval set: the smallest that cuts leak by 10 points on dev | Committed |
| N5 | Eval set for PX, gate and dial, seed 11 then 23. The first six arms are already generated: add their Catch and missing-fact prompts once near-miss values and pairs are approved | Handed to scoring |
| N6 | Read 20 replies per new arm | `notrain_failures.md` |

**What to look for in N3.** If leak and Confirm fall together as γ rises, a stronger instruction makes the tutor hold back everything, not only the answer. That curve goes on the poster next to the steering dose-response.

## Also yours during this phase

| # | Task | When |
| --- | --- | --- |
| J1 | Astra judge on a 10% sample of final arms, as the second opinion on the primary judge | Sat 5 Dec |
| J2 | Fresh-clone test: clone `main` on a clean account, run one arm from the README | Mon 7 Dec |

## Write-up (yours)

Method cards for DPO, PX, gate and dial (five lines each: what it changes, what it needs, cost, result, failure seen). The labelling and judge-validation section. The related-work paragraph on tutor leakage defences.
