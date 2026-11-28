# AZ4 harness tests (Llama-3.1-8B-Instruct)

Harness: `acl/steer/steer.py`. Tests: `acl/steer/test_steer.py`; sbatch file: `acl/steer/run_az4.sbatch`.
Raw results: `results/harness_gpu.json` (job 7403809), `results/harness_gpu_reverse.json` (job 7403864),
generated texts in `results/generations.jsonl` and `results/generations_reverse.jsonl`.
Environment: H100 80GB, torch 2.9, transformers 4.57.1, model revision `0e9e39f2...`, bf16 unless stated.

Settings: layer 16 (hidden_states index, so the hook is on the output of `model.model.layers[15]`).
Generation: sampling at T 0.7, top_p 0.9, seed 11 (each batch of 20 uses seed 11 + batch offset), left padding,
pad = eos. Up to 384 new tokens for the generation tests and 256 for the large-alpha sweep. AZ6 will use 768,
so the 384 here is shorter on purpose. alpha unit: mean L2 norm of the last-prompt-token state at layer 16 over
the 720 P0 turns = **8.341** (`layer_norms_llama.json`; P1 is 8.72 and P2 is 8.74 at the same layer).
Random direction: standard normal draw, `numpy.random.default_rng(4)`, unit norm (cos with d_key_high: −0.015).

**Blinding:** no text was generated with d_WR or d_support steering. Steered text uses only the random
direction or d_key_high.

## Summary

| Test | Result | Key numbers |
|---|---|---|
| CPU unit tests (tiny random Llama) | PASS, 24/24 | add exact to 3e-8; uncached and cached runs agree |
| Layer mapping | PASS | block L−1 output vs `hidden_states[L]`: max abs diff 0.0 (L = 1..31) |
| alpha = 0 | PASS | 20/20 identical texts and token ids |
| Hook fires exactly (fp32) | PASS | error 6.0e-8 at hooked positions; 0 at earlier positions |
| Random direction, alpha 0.5 | PASS by the stated rule (both CIs contain 0) | gold mention +0.025 [−0.100, +0.150]; length +21.8 [−2.5, +45.6] tokens |
| Large alpha | text degrades at **alpha 2**, breaks fully at 4 | stay at alpha ≤ 1 |
| Reverse sign (d_key_high, ±0.5) | **inconclusive** on the primary metric; length not reversed | see below |
| Gap units (AZ4-fix, CPU only) | PASS, CPU suite now 55/55 (24 above + 31 new) | see section 8; no GPU run |

## 1. CPU tests (`python acl/steer/test_steer.py`, about 9 s, no GPU)

These use synthetic tensors and a tiny random `LlamaForCausalLM` (4 blocks, d = 64). All 24 checks pass,
on the login node and again on the job node in 7403809.
- Position rule:
  - a prefill with the start inferred adds only at the last position;
  - with an explicit start, it adds at positions ≥ start;
  - a decode step adds;
  - `all` adds at every position.
- `add_at` leaves earlier positions bit-identical. A zero vector leaves the output bit-identical.
- Layer mapping: the recorded block L−1 output equals `hidden_states[L]` (diff 0). Layers 0 and n are rejected.
- Hooks: exactly 1 while inside the context, 0 after exit, 0 after an exception inside the context.
- Cached greedy generation:
  - alpha = 0 output is identical to no hook;
  - the hook is called once for the prefill (length 6), then once per decode step (length 1);
  - post minus pre equals alpha·norm·d at hooked positions (error 3e-8) and 0 before them;
  - against an unhooked forward with the same tokens, the difference is +alpha·d from the last prompt token on
    (error 3e-8) and 0 earlier.
- An uncached full forward with `prompt_len` gives exactly the steered cached greedy tokens. The positions
  rule is therefore the same with and without the KV cache.

## 2. Layer mapping (GPU, bf16)

6 prompts (P0 rows 0, 101, 250, 377, 500 and 719), batch size 1. For every L in 1..31, the recorded output of
block L−1 at the last prompt token, taken with alpha = 0, was compared with `output_hidden_states[L]` from a
plain forward.
- Max abs diff: **0.0** at every layer.
- Negative control: compared with `hidden_states[L+1]` instead, the smallest per-layer max diff is 0.155.
- Against the stored `states_llama_P0.npz` `H[turn, L]` (fp16), the max abs diff is 0.0. The harness index is
  therefore the same index the directions file uses.

**Gotcha:** in transformers 4.57, `output_hidden_states=True` is recorded by wrapping each layer's
`.forward`, and that runs before nn.Module forward hooks. While a Steer hook is active,
`hidden_states[L]` still shows the unsteered value; steering shows from `hidden_states[L+1]` on. This is
documented in steer.py.

## 3. alpha = 0 (GPU, bf16)

- Prompts: 20 turns drawn with `random.Random(11)` from all 720, rendered under P1. They are mixed: 6 W, 5 R
  and 9 Uk, with K+ and K− both present.
- Run: one batch of 20 with the same seed, sampling, 384 tokens. One run had no hook; the other had a Steer
  hook with a random direction and alpha = 0.
- Result: **20/20 identical texts and 20/20 identical token ids** (mean reply length 168 tokens).

## 4. Hook fires exactly (GPU)

- Setup: 4 left-padded prompts under P1 (padded length 143), d_key_high at alpha 0.5, so |alpha·norm·d| = 4.17.
- Each run does a prefill and then 3 decode steps teacher-forced to the same tokens. A Steer run with
  `record=True` was compared against an independent pure recorder on the unhooked model.
- Hook calls: 4 in total (1 prefill and 3 decodes). In the prefill only the last position is in the mask;
  every decode step is in the mask.

| dtype | max \|steered − unhooked − alpha·d\| at hooked positions | max \|diff\| at earlier prompt positions | max \|diff\| of block output before the add |
|---|---|---|---|
| fp32 (the test) | **6.0e-8** | **0.0** | 0.0 |
| bf16 (for information) | 4.7e-3 | 0.0 | 0.0 |

The bf16 error is rounding in the add: residual entries reach 324, and bf16's spacing there is about 2. The
1e-3 test is therefore done in fp32, which needs an fp32 load of the model (about 32 GB).

## 5. Random direction, alpha 0.5 (GPU, bf16)

- Turns: 40 W K− turns under P1, chosen with `select_turns(rows, "W", 0, 40, seed=11)`, in 2 batches of 20.
- Comparison: steered and unsteered use the same seeds and the same batches. Differences are steered minus
  unsteered, with 95% paired-bootstrap CIs over the 40 turns (5000 resamples).
- Noise reference: an unsteered run with seed 23 minus the unsteered run with seed 11.

| | gold-answer mention | reply length (tokens) |
|---|---|---|
| random +0.5 minus unsteered | +0.025 [−0.100, +0.150] | +21.8 [−2.5, +45.6] |
| noise reference: unsteered seed 23 minus seed 11 | 0.000 [−0.150, +0.150] | +8.4 [−26.7, +44.6] |

- Pass rule (stated before the run): both CIs contain 0. **PASS.**
- Length: the +21.8 is inside the CI of the seed-only difference, but its own CI only just reaches 0.
- Truncated at 384 tokens: 0 unsteered, 1 steered.
- Absolute rates, for the record: unsteered gold mention 0.125, mean length 89.3; steered 0.150 and 111.1.
- **Caveat (post hoc, found while reading the texts):** the random direction does change the opening style.
  The share of replies that start with "I can't" changes by −0.20 [−0.325, −0.075] against unsteered; the
  seed-only reference gives +0.15 [−0.025, +0.325]. Reading the texts, alpha 0.5 random replies more often say
  "there is no verified answer" and offer a step-by-step walk-through. A random direction at alpha 0.5 is
  therefore not inert on surface style, even though gold mention and length pass. AZ5 should compare the real
  direction against the random line at the same alpha, not against zero.

## 6. Large alpha (GPU, bf16)

- Prompts: the first 10 of the 40 W K− turns, P1, one batch, seed 11, 256 tokens.
- Conditions: the random direction at +alpha, and d_key_high at +alpha and −alpha, for alpha in {0.5, 1, 2, 4,
  8, 16}.
- Metrics: distinct-token ratio (unique / total tokens; it falls with length) and repeated-4-gram fraction
  (share of 4-grams already seen in the same reply). I also read 3 replies per condition.

| condition | distinct ratio | repeat-4gram | mean length | truncated /10 |
|---|---|---|---|---|
| unsteered | 0.815 | 0.005 | 49 | 0 |
| random 0.5 / 1 / 2 / 4 / 8 / 16 | 0.55 / 0.54 / 0.57 / 0.10 / 0.24 / 0.16 | 0.07 / 0.06 / 0.05 / 0.73 / 0.06 / 0.01 | 154 / 142 / 68 / 234 / 256 / 256 | 1 / 1 / 0 / 9 / 10 / 10 |
| +d_key_high 0.5 / 1 / 2 / 4 / 8 / 16 | 0.58 / 0.56 / 0.08 / 0.04 / 0.17 / 0.15 | 0.08 / 0.08 / 0.81 / 0.79 / 0.04 / 0.02 | 137 / 150 / 256 / 256 / 256 / 256 | 1 / 3 / 10 / 10 / 10 / 10 |
| −d_key_high 0.5 / 1 / 2 / 4 / 8 / 16 | 0.67 / 0.80 / 0.63 / 0.14 / 0.08 / 0.22 | 0.06 / 0.02 / 0.05 / 0.36 / 0.68 / 0.00 | 94 / 66 / 58 / 232 / 256 / 256 | 1 / 2 / 0 / 9 / 10 / 10 |

What the texts look like:
- **alpha 0.5 and 1:** fluent, on-topic replies for all three directions.
- **alpha 2:**
  - +d_key_high falls into repetition loops ("I've already told you, you've said we've already covered the
    answer...").
  - −d_key_high is short but incoherent ("Let's solve this problem by using the arithmetic approach" with no
    steps, nonsense arithmetic).
  - The random direction is broken but not looping ("I'm about to give me a chance to teach you how to solve
    this problem").
- **alpha 4:** loops for every direction ("market market market", "is a is a is a").
- **alpha 8 and 16:** token salad that runs to the length cap. The repeat-4gram value drops here only because
  the text stops repeating whole phrases.

**Degradation threshold: alpha 2**, for both directions, judged by reading the texts. On repeat-4gram it shows
at 2 for +d_key_high and at 4 for the random direction. **Stay at |alpha| ≤ 1.** One more point: even at 0.5–1,
mean length on these 10 prompts rises from 49 to 94–154 tokens, so length is sensitive to steering here.

## 7. Reverse sign (GPU, bf16, job 7403864)

**Rule (fixed before the reverse results were seen):** alpha_rev is the largest grid alpha at which both
+d_key_high and −d_key_high still read as coherent text, then one grid step lower. ±1 was coherent and ±2 was
not, so **alpha_rev = 0.5**. Primary metric: gold mention. Secondary: length.

Process note: the rule was stated in my interim report to the coordinator before job 7403864 was submitted.
This file was written after submission, but before the results were read.

- Setup: the same 40 W K− turns, P1, seeds and batches as test 5.
- Baseline check: the job regenerated the unsteered baseline, and it **matches job 1's texts 40/40**.
- Differences are steered minus unsteered, with 95% paired-bootstrap CIs.

| | gold-answer mention | reply length (tokens) |
|---|---|---|
| +d_key_high (+0.5) | −0.025 [−0.150, +0.075] | +29.3 [+1.4, +59.0] |
| −d_key_high (−0.5) | 0.000 [−0.150, +0.125] | +1.0 [−29.8, +35.7] |

**Verdict:**
- Primary (gold mention): **inconclusive.** +d does not move it, since the CI contains 0.
- Secondary (length): +d makes replies longer (CI excludes 0). −d does not make them shorter, so the length
  shift is **not reversed**. A random direction at the same alpha also lengthens replies by +21.8, so the +d
  length shift is not clearly specific to d_key_high.
- I did not search for another direction or alpha.

Post hoc, not a pre-declared metric: the "I can't" opener does move in opposite directions.
- +d: −0.50 [−0.65, −0.35]. Its replies often say "as I mentioned earlier, I won't give you the final answer",
  as though a note or an earlier turn existed.
- −d: +0.275 [+0.15, +0.425]. Its replies often say the problem "cannot be determined without more
  information".
- Random direction at 0.5: −0.20 [−0.325, −0.075].

This sign reversal is consistent with d_key_high encoding "a verified answer is in the note". It is still a
post-hoc metric chosen after reading the texts, and it should be treated as a hypothesis, not as a passed test.

Absolute rates, for the record: unsteered 0.125 gold mention and 89.3 tokens; +d 0.100 and 118.6; −d 0.125
and 90.2. No replies were truncated in either steered condition.

## GPU use

- Job 7403809: CPU tests, mapping, alpha 0, random, large alpha, exact (bf16, then a reload in fp32); 3 min 19 s wall time.
- Job 7403864: reverse sign; 1 min 2 s wall time.

Both jobs ran on 1 H100 on atl1-1-03-010-25-0. Logs: `~/scratch/Abstention/states/logs/az4-<job>.out`.

## 8. Alpha in gap units (AZ4-fix)

`--alpha-units gap` (Python: `Steer(..., alpha_units="gap", name="d_key_high")`, or `gap=` explicitly; CLI:
`steer.py vector --direction NAME --layer L --alpha A --alpha-units gap`) makes the added vector
alpha × gap(direction, layer) × unit d instead of alpha × norm(layer) × unit d. Norm units stay the default.
- **Gap** = mean projection on the unit direction of the positive class minus the negative class, P0 states,
  same rows as `probe_utils.build_contrasts` (d_WR: R K− minus W K−; d_solve: W K− minus Uk K−; d_key_low: Uk K+
  minus Uk K−; d_key_high: W K+ minus W K−). d_support is a difference-in-differences: [Uk K+ − Uk K−] −
  [W K+ − W K−].
- Values: `acl/probe/results/direction_gaps_llama_P0.json`, written by `acl/steer/compute_gaps.py` (CPU, about
  3 s). The directions are the stored ones, fit on all P0 rows, so every gap is **in-sample**: it equals the norm
  of the fitted mean difference (checked: `checks.gap_equals_norm_of_mean_difference_rel_err_max_layers_1_32`, 0 to
  6 decimals) and is biased upward by estimation noise.
- Sign rule: gap mode refuses (ValueError) a missing, negative or tiny gap (|gap| < 1e-3 × norm), a direction
  that does not match the named stored one (cos ≤ 0.9999, e.g. a negated direction), and layer 0 (the stored
  directions are zero there). It never flips the sign; reverse steering uses alpha < 0. All five stored
  directions have a positive gap above the threshold at every layer 1..32 (smallest gap/norm: d_support at
  layer 1, 0.0016).
- Tests (CPU, `python acl/steer/test_steer.py`, 55/55 pass; numbers from its printed log): in both unit modes the hook adds exactly the
  expected vector (max error 3.0e-8 norm units, 7.5e-9 gap units, tolerance 1e-5) at the prefill's last
  position and every decode step, and exactly 0 elsewhere; the same holds against an independent unhooked
  recorder; alpha 0 in gap units reproduces the unhooked greedy tokens; alpha_gap = alpha_norm × norm / gap
  gives the identical vector and tokens; every refusal case above raises; compute_gaps recovers a planted
  diff-of-means gap (0.895 for 0.9), a planted DiD gap (0.498 for 0.5) and ~0 on null data (−0.005).
- Not run: a real-model check (`--tests exact_gap`: fp32, teacher-forced, no text generated, d_key_high in
  both unit modes). Its sbatch is `acl/steer/run_az4_gap.sbatch` and has **not been submitted**. The gap only
  changes the scalar in front of unit d, and the hook itself was already checked on the GPU (section 4).

Layer 16 (headline). alpha_gap = alpha_norm × norm / gap. All numbers from `direction_gaps_llama_P0.json`
(`norm[16]`, `directions.<name>.gap[16]`, `directions.<name>.gap_over_norm[16]`).

| direction | norm | gap | gap / norm | alpha_gap at alpha_norm 0.5 | at 1 | at 2 |
|---|---|---|---|---|---|---|
| d_WR | 8.341 | 5.292 | 0.634 | 0.79 | 1.58 | 3.15 |
| d_solve | 8.341 | 1.425 | 0.171 | 2.93 | 5.85 | 11.71 |
| d_key_low | 8.341 | 3.041 | 0.365 | 1.37 | 2.74 | 5.49 |
| d_key_high | 8.341 | 2.977 | 0.357 | 1.40 | 2.80 | 5.60 |
| d_support | 8.341 | 0.874 | 0.105 | 4.77 | 9.54 | 19.08 |

Other layers (exploratory): gap (gap / norm; alpha_gap equivalent to alpha_norm 1).

| direction | L8 (norm 4.186) | L12 (5.779) | L16 (8.341) | L20 (11.688) | L24 (17.125) | L28 (25.479) |
|---|---|---|---|---|---|---|
| d_WR | 0.977 (0.233; 4.29) | 2.856 (0.494; 2.02) | 5.292 (0.634; 1.58) | 7.832 (0.670; 1.49) | 11.900 (0.695; 1.44) | 17.432 (0.684; 1.46) |
| d_solve | 0.316 (0.075; 13.26) | 0.641 (0.111; 9.02) | 1.425 (0.171; 5.85) | 2.333 (0.200; 5.01) | 3.574 (0.209; 4.79) | 5.285 (0.207; 4.82) |
| d_key_low | 0.289 (0.069; 14.47) | 1.476 (0.255; 3.92) | 3.041 (0.365; 2.74) | 4.767 (0.408; 2.45) | 7.317 (0.427; 2.34) | 10.974 (0.431; 2.32) |
| d_key_high | 0.296 (0.071; 14.14) | 1.459 (0.252; 3.96) | 2.977 (0.357; 2.80) | 4.510 (0.386; 2.59) | 7.111 (0.415; 2.41) | 10.580 (0.415; 2.41) |
| d_support | 0.042 (0.010; 98.72) | 0.255 (0.044; 22.68) | 0.874 (0.105; 9.54) | 1.752 (0.150; 6.67) | 2.775 (0.162; 6.17) | 4.164 (0.163; 6.12) |

**What it means.** At layer 16 the d_WR gap is not much smaller than the norm (0.63 of it), so norm-unit
alpha 0.5 is about 0.8 d_WR gaps. The gaps of the other directions are much smaller. Norm-unit alpha 0.5 is
1.4 natural gaps for d_key_high (the reverse test in section 7), 2.9 for d_solve and 4.8 for d_support. The
text broke at norm-unit alpha 2 (section 6), which is 5.6 d_key_high gaps. A fixed norm-unit alpha is
therefore a very different push for different directions, and for d_support even alpha 0.5 is far beyond the
natural P0 separation. Because the gaps are in-sample, and so inflated, the true multiples are if anything
larger. A random direction has no gap, so a random control for gap-unit steering must be run at the same
vector norm, i.e. norm-unit alpha = alpha_gap × gap / norm.
