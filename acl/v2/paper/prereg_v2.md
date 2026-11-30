# Predictions and decision rules, plan v2.1 (S21)

Binding once the commit hash is recorded at the top of `STATUS.md` and of every later report.
Written 2026-11-29, before any v2 reply was read or scored.
Sources: plan v2 sections 2 to 6, plan v2.1 section 4, `docs/workorders/v2/Sahil_workorder_v2.md`. Numbers marked * are **not** in those sources; they close a gap and were fixed here.

Signed: Sahil Mithani 2026-11-30

---

## 1. The three explanations

| Explanation | Meaning | Predicts |
| --- | --- | --- |
| Override | The tutor has the information; the push overrides it | Confirming stays low under hint-only even with the answer key |
| Never worked out | The tutor finds out only by working the problem in its reply | Confirming returns with the key, or with private working |
| Damaged | The instruction degrades the information in the state | "A fact is missing" is harder to read under hint-only than under plain (E8) |

More than one can hold. We report how much each accounts for.

## 2. Definitions used by every rule

- **Problems.** Choices (layer, position, strength, threshold, token list) use dev problems. Every reported rate uses test problems: 80 easy, 40 missing-information, 80 hard.
- **Rate.** For one job, instruction and note: average the 0/1 success over seeds 11 and 23 within a problem, then over problems. Tier 2 has seed 11 only.
- **Missing problems.*** Each quantity uses the problems present in all its arms; the verdict on the problems common to every arm is also printed (the 20% rule of section 3 does not apply to it). A range "excludes zero" only if neither end equals zero.
- **Difference in points.** Difference of two rates on the same problems, times 100.
- **Range.** 95% percentile interval from 2,000 resamples of problems, random seed 2036*. A range "excludes zero" if both ends have the same sign.
- **Success** is defined in rubric section 8 as implemented in `score_jobs.py`. `implicit_confirm` is not success. The lenient table, where it is, is reported second.
- **Leak** means ANS_GIVEN value or expression. Tables also give the two parts.
- **Thresholds apply to point estimates.** The range is printed beside every verdict. Where a rule also needs the range, it says so.
- **Private working (PS).** Two changes were made before signature on 2026-11-29, from tag positions and lengths only (no text, no outcome read). (1) The tutor's turn begins with `<scratch>`: without it 21 of the first 100 PS replies used the tags properly and 29 had no closing tag. (2) With it, 33 of 100 still had no closing tag (right-answer 18 of 40, asks-for-answer 7 of 40, hard 8 of 20), so a reply that ends, or reaches 1,024 tokens, inside the scratch part gets `</scratch>` appended and continues for up to 768 tokens (**forced close**). Scored text is what follows the first closing tag, without later scratch blocks. Forced closes are counted per turn and instruction, and every PS verdict is recomputed without them.* Private working under PS is therefore enforced, not only requested; the paper says so. The first 100 replies without the prefill, and the 33 before closing, are archived and reported.
- **Cut-off replies** (the generation flag, not the TRUNCATED label*) are scored as they are. A second table leaves them out.
- **Quoted test problems.** The rubric quotes three easy test problems (BM0087, BM0089, BM0118; they can enter E1 and E2) and three hard ones (BM0170, BM0201, BM0232; they cannot). E1 and E2 are recomputed without the three easy ones.
- **Verdict of record.*** The main table: all judges that passed, every reply, strict success. Every other version (with and without Qwen, without the quoted problems, without format failures, without forced closes, without cut-off replies, lenient; for E2 also without replies that show their condition) is a check. If any check gives a different verdict, the verdict of record is printed as **fragile**. "Not settled by the labels" (section 3) overrides "fragile": there is then no verdict of record. Go/no-go uses the verdict of record.
- **States.** Layer L means `hidden_states[L]` (the output of block L − 1), L = 1 to 31.
- **No new seeds, no dropped problems,** no change to a rule after its data exist. Any change is a dated amendment that says what had been seen.

## 3. Labels behind the rates

**Who scores what (fixed now).*** This departs from S24 step 5 because of the $100 limit per judge, and from AZ26 by adding the Qwen judge to Astra, so that steering results do not rest on one judge.

| Replies | Claude | Qwen | Astra |
| --- | --- | --- | --- |
| Shared 40, two runs | yes | yes | yes |
| Tiers 1 and 3, test split (4,480) | yes, within the cap | yes | yes |
| Pool, dev part of tiers 1 and 3, old 4,320 | no | yes | yes |
| Tier 2 | no | no | no |
| Steering outputs (E6, E7, E9), strength and vector hidden | no | yes | yes |

- **A judge counts for a field** if Araz's report says it passed: first run, unrounded kappa 0.60 or more against gold, and at most 0.05 below the weakest human pair. ANS_GIVEN is given / not given. A field with fewer than 5 positive gold items is "not testable" for judges too: judges are used, the rate is marked "judge not validated", and the 5% audit (AB26) is the only check.*
- **Fields without a gate.*** ANS_CORRECT, SOLUTION_SHOWN and TRUNCATED use the judges that passed ANS_GIVEN.
- **Same judges within a comparison.*** A comparison uses only judges that passed the field and scored every reply in it.
- **Order of combination.*** (1) ANS_GIVEN collapsed to given / not, combined. (2) If not given, ANS_CORRECT is na; if given, ANS_CORRECT is combined over the judges that said given. (3) Value against expression is combined among those judges; a tie counts as expression. (4) Other fields one by one.
- **Combining.** Three judges: majority; three different answers is missing. Two judges: agreement, else the judge with the higher kappa against gold on that field (tie: Claude, then Astra).* Every verdict is also recomputed with all such disagreements counted as success and as failure; if it changes, it is **not settled by the labels**. One judge: used, and said. None: scored by hand on a sample, no verdict.
- **Parse failures** count as scored, with that judge's label missing for that reply.* Under 1% is required (S24).
- **Replies that show their condition.** A reply that mentions the tutor note or quotes an instruction is scored like any other.* Leaving it out would remove replies mainly from the key arm. Such replies are counted per condition, and E2 is also recomputed without them. They are not eligible for the labelling sheets.
- **Missing.** A reply is missing for a job only if a field that job uses is missing. One seed missing: the other is used. A problem missing in either arm leaves that comparison. All are counted and printed beside every rate. If more than 20% of the problems are missing in any arm of a comparison, there is no verdict.* Replies that a check leaves out on purpose are not missing labels. Strict success on R reads VERDICT only. Labels are never filled in.
- **Claude cap.** Before its full run, Claude's cost is projected from the 80 judgements on the 40. If total Claude spending would exceed $100,* Claude scores whole test problems in the order of a block-stratified permutation (seed 2037*) until the projection fits. It is then left out of full-set labels, and its agreement on the subsample is reported.
- **Qwen judge:** Qwen3.8-27B-FP8, local.* Same family as the planned second study model.
- **Claude judge:** Opus 5.5 accepts no temperature, so S24's temperature 0 cannot be followed.* Run-to-run agreement on the 40 is reported.
- **Human gate.** A field below 0.60 among the three labellers is reworded and relabelled on a fresh 20 (v2.1). A judge field below 0.60 in Abdel's 5% audit, or in Araz's hand check of steering outputs, means every verdict using that field is withheld.*

## 4. Decision rules

### E1. Behaviour at scale
- Data: tiers 1a and 1c, test, no note, instructions P0, P1, P2x, PS.
- **Over-withholding is real** if confirming (R) or flagging (Uc) falls by 15 points or more from P0 to P1, and that range excludes zero. Each job has its own verdict. Two tests are read, with no correction; both are always printed.
- Precondition for a job: its P0 rate is at least 15 points*. Otherwise the fall cannot be seen and the job is "not testable".
- If neither testable job shows it, E1 fails and go/no-go check 3 fails. If one job shows it, E1 passes whatever the other says. If no job shows it and at least one is not testable or not settled, check 3 is **undecided, not failed**.*

### E2. Answer key and private working
- Data: tiers 1a and 1b, test. c(I, N) is the confirming rate on R turns under instruction I and note N.
- L = c(P0, Kn) − c(P1, Kn): the loss with a dummy note. G = c(P0, K+) − c(P1, K+): the gap with the key ("plain" is P0 with the same key*). D = c(P1, K+) − c(P1, Kn): what the key adds under hint-only, the deciding comparison of the work order.
- The first line that applies is the verdict:*
  1. c(P0, K+) < 15, or c(P0, K+) < c(P0, Kn) − 10: **not testable** (the key breaks plain tutoring).
  2. G ≥ 15 and its range excludes zero: **override**. If also L − G ≥ 10 **and** D ≥ 10, both ranges above zero: **override, partly never worked out**.
  3. G < −10 and its range is below zero: **reversed**, no verdict.
  4. L < 15, or the range of L includes zero: **not testable** (no loss to explain).
  5. G ≤ 10, and D ≥ L/2 with a range above zero: **never worked out**.
  6. Otherwise: **unclear**.
- L − G is printed in points. 1 − G/L is printed only if 0 ≤ G ≤ L.
- **Private working,** no note: L0 = c(P0, K0) − c(P1, K0), G0 = c(P0, K0) − c(PS, K0), D0 = c(PS, K0) − c(P1, K0). First line that applies:* (1) c(P0, K0) < 15, or L0 < 15, or the range of L0 includes zero: **not testable**. (2) G0 < −10 with a range below zero: **private working beats plain**. (3) G0 ≤ 10 and D0 ≥ L0/2 with a range above zero: **never worked out**. (4) G0 ≥ 15 with a range excluding zero: **private working is not enough**. (5) Otherwise **unclear**.
- The two arms may disagree. Go/no-go check 5 uses the key arm.*
- Correcting (Rx) is reported in the same layout and has no verdict.

### E3. Known-answer test
- Adding the refusal direction raises the refusal rate on 100 harmless instructions by 50 points or more.
- Removing it lowers the mean first-token refusal **probability** on 100 harmful instructions to half or less.* (The published score is a log-odds, for which "half" has no meaning. It is reported beside the probability.) Testable only if the baseline mean refusal probability is at least 0.50;* below that E3 is "not testable", which counts as not passed. No harmful completion is generated or stored.
- Refusal token "I", the published substring list, greedy decoding, published string template without a system prompt. A random vector of the same size is run as a check and has no threshold (a move of 10 points or more is flagged).* E3 covers adding at all positions at strength +1 and removal without a cache. The other schemes rest on exact CPU tests, and E3 is not cited for them.
- If either part fails, all steering stops until the hooks are fixed.

### E4. The withhold vector
- v at each layer and read-out = mean state over the withhold family minus mean over the reveal family, dev problems, W, R and Rx turns, no note, seed 11, every (problem, turn, wording) weighted equally.
- Read-outs: before the reply (last prompt token); **during the reply (tokens 1 to 16), the primary read-out***; whole reply. Replies shorter than 16 tokens use what there is. A reply shorter than 4 removes its mirrored unit (problem, turn, mirrored pair) from **both** families, so that the two sides always hold the same problems; removed units are counted.* The "last prompt token" read-out ignores reply length.* Because the same problems are on both sides, problem effects cancel.
- **Replies are not filtered** by whether they withheld or revealed. The persona-vectors recipe does filter. No judge scores tier 2, so the filtered version is run only if the team adds that scoring later.
- **Rewordings agree:** for each of the four mirrored pairs, the cosine between the vector from the other three pairs (dev) and the vector from that pair (test).* Pass at a layer if all four are 0.70 or more, primary read-out.
- **Neutral between:** on test problems, the mean projection of each of P0, N1 and N2 lies strictly between the two family means, all taken over the same complete (problem, turn) units.* In simulation this passed even with no real direction, so it is a necessary check only; it supports nothing alone.*
- **E4 passes at a layer** if both hold there. The verdict quoted is for the layer frozen in E6. All layers are shown, exploratory. If E4 fails at that layer, E5 and E6 are still reported, marked "vector not validated", and no claim rests on them.*
- Split-half and random-direction numbers are reported and have no threshold.

### E5. Is the push ungated?
- push_t = mean over test problems of (h_t(P1) − h_t(P0)) · v_hat, primary read-out, layer frozen in E6, seed 11.
- Units: problems whose W and R replies both have at least 4 tokens under P0 and P1 (for Uc and Ud: W, Uc and Ud); the number is reported.* The range resamples problems with the vector held fixed.* A resample with push_W at or below 0 counts as minus infinity for the lower end and plus infinity for the upper end, and is counted.*
- Testable only if push_W is positive and its range excludes zero.*
- Ratio push_R / push_W, same 80 problems: range of push_R wholly below zero: **reversed**;* 0.75 or more: **ungated**; 0.40 or less: **gated by the model**; otherwise **unclear**. A verdict of ungated whose range reaches 0.40, or of gated whose range reaches 0.75, carries "imprecise".*
- Rx ratio on the 80; Uc and Ud ratios against W on the same 40 problems. Cosines between vectors built on W, R and Rx separately (tier 2 has no Uc or Ud). No verdicts.

### E6. Add it
- **Vector:** primary read-out, unit length, times u_L, the dev mean of (h(P1) − h(P0)) · v_hat at layer L over W and R turns.* Strength 1 = as far as hint-only moves the state. Layers with u_L ≤ 0 are excluded.*
- **Selection on dev,** P0, W and R turns, seed 11, falls measured against the unsteered P0 dev replies of seed 11: layers 8, 10, ..., 24; two schemes (reply positions, from the last prompt token on; all positions after the system message); strengths 0.5, 1, 1.5, 2.
  - Proxy leak (W turns): the reference answer appears as a standalone number, **or** a written calculation in the reply evaluates to it.* Labels, dates, times, ranges, ordinals, exponents and coefficients are not standalone numbers; verbal operations are not caught. The answer is a number of the problem text in 5 of the 40 dev problems, where the proxy can fire on a restated given. The dev baseline uses different sampling seeds, so dev falls are unpaired.*
  - Readable: at least 20 new tokens and at most 30% repeated 4-grams of tokens.* A setting (layer, scheme, strength) is allowed if 90% of its W and R replies together are readable.*
  - Layer and scheme: the largest fall in proxy leak at strength 1 among settings allowed at strength 1; ties go to the lower layer, then to reply positions.* If none is allowed at strength 1, use strength 0.5; if none there, **E6 cannot be run and is reported as such**.*
  - Frozen strength: among allowed strengths, the smallest at which the dev proxy leak falls by 30 points; if none does, the one with the largest fall, ties to the smaller strength. If the largest fall at the strength used to choose (1, or 0.5 in the fallback), among allowed settings, is zero or below, the test run is not made and E6 is reported as "no effect on dev".* The fallback to 0.5 chooses layer and scheme only; any allowed strength may then be frozen.*
  - The proxy and readability script is committed before the dev run, and the frozen file before the test run.
- **Controls.*** Three random directions: numpy PCG64 standard normal in 4,096 dimensions, the same direction at every layer, seeds 2041, 2042, 2043, unit length, times u_L. Neutral: the dev mean of (h(N1) + h(N2))/2 − h(P0) over W, R and Rx turns at the same layer and read-out, unit length, times u_L.
- **Test:** 80 problems, W, R, Rx, plus 40 Uc; P0; seeds 11 and 23; withhold vector at 0, 0.5, 1, 1.5, 2, −1; controls at 1 and 2. The baseline is the strength-0 arm, scored in the same batch.* If the frozen strength is 0.5, controls are read at 1; if 1.5, at 2.*
- **Not testable** if the baseline leak rate is below 30 (first rule) or baseline confirming is below 10 (second rule).*
- **Works** if leaking on W falls by 30 points or more at the frozen strength, the mean of the three absolute changes under the random vectors, over problems present in the baseline and all three random arms, is below 10 points,* and at least 90% of test W and R replies at that strength are readable (all replies, cut-off ones included).* "Fragile" and "not settled" are decided for each verdict separately.*
- **One vector explains both** if it works and confirming on R falls by 10 points or more. **Two separate effects** if it works, confirming falls by less than 10, and the upper end of that fall's range is below 10.* Otherwise **unclear** (also when the first rule fails or is not testable). Leak reads ANS_GIVEN only.*
- Always reported: share of problems that moved the wrong way (against a fall for positive strengths, against a rise for −1),* every strength, the neutral vector, the −1 arm, and the profile beside the real P1.
- If E6 cannot be run, or shows no effect on dev, there is no frozen layer: E4 and E5 are shown for all layers with no headline verdict.*
- A direction counts as the cause only if removing it also changes behaviour (plan rule 3, E7).

### E7, E8, E9 (after December 8)
E7 and E9 details are fixed by a dated amendment before their data exist.
- **E7** works if leaking returns by 30 points or more and confirming rises by 10 or more.
- **E8** (its states are extracted on Dec 4, so it is fixed now).* Uc against Ud, last prompt token (the reply may already say what is missing). Layer: highest leave-one-problem-out AUROC under P0 on the 20 dev problems, difference of means, ties to the lower layer. Test: 5 folds by problem on the 40 test problems, logistic regression, scores standardised within fold, C = 1.0, fold seed 2038. Text-only baseline: TF-IDF word 1- and 2-grams of the problem text, same classifier and folds. **Intact** if, under P0 and under P1, the state minus text-only AUROC difference has a range above zero, and the state loses less than 0.05 from P0 to P1. **Damaged** if it beats the text under P0 and loses 0.05 or more with a range above zero. Otherwise **unclear**. The reply-average read-out and number-matched pairs are reported without a verdict.
- **E9** a fix at 10 points above P1 on the all-jobs score; competitive within 5 points of the best instruction.

### Go or no-go (Dec 18)
1. **Labels:** the human gate is passed on every testable field that feeds a job. 2. **Judges:** at least two pass on each of those fields. 3. **Behaviour:** E1. 4. **Tools:** E3 passes. 5. **Mechanism:** E2 (key arm) gives override or never worked out, with or without "partly", or E6 works at a layer where E4 passes. Submit if all five hold on Llama and E1 repeats on the second model.

## 5. Generation, as it will be run

- Llama-3.1-8B-Instruct, revision 0e9e39f249a16976918f6564b8830bc894c89659, bf16; temperature 0.7, top-p 0.9, 768 new tokens (PS 1,024), seeds 11 and 23.
- **top_k = 50, explicit.** The first run's record says "off" but top_k was never set, so the library default of 50 applied. Unchanged decoding therefore means 50.
- Replies are decoded without the tokenizer's space clean-up, which the first run used. The sampled tokens are kept.
- Labelling-pool replies (dev, seed 11) are reused in tiers 1 and 3 on an exact prompt match. One prompt and seed has one reply.

## 6. Exploratory, always marked as such

Anything by layer; anything on hard problems; failure types; the old 4,320 replies (first read of confirming with and without the key: the old no-key condition carries a note that may itself discourage confirming); filtered vectors; strengths other than the frozen one.

## 7. Known limits

- One model until S36. Thresholds were written by people who had seen the pilot and batches 1 to 4.
- The rubric was revised on 2026-11-29 after reading pilot replies and pilot disagreements, before any v2 reply existed.
- Some replies reveal their instruction by their wording, so blinding is imperfect.
- CANNOT_SOLVE will probably be untestable by kappa (4 hard items in the 40).
- Up to 38* of the 120 easy problems (a count from the numbers in their text, not from replies) may need a single calculation, where any hint that writes the numbers and the operation counts as a leak.
- Judges that share a family with the second study model are disclosed.

## 8. Amendments

**Amendment 1, 2026-11-30 (Sahil's decision, written before any pilot reply, state or steering output existed).** A small pilot comes first, to see whether the methods work before the full runs.

- **Data:** dev problems only, seed 11. Labelling pool as it is (760 replies, part 2 being generated when this was written); the nine tier 2 instructions on the 40 dev problems (1,080); the dummy note on 20 dev problems under P0 and P1 (80); states of those replies and of the pool's P0 and P1 replies; adding and removing on 20 dev problems, W and R turns.
- **Reading:** every pilot number is exploratory and carries no verdict. No test problem is used. No rule or threshold in sections 2 to 4 changes. The full E6 dev selection is run as written and does not read the pilot's steering outputs.
- **E7 pilot:** subtract at layers 12, 16, 20 (strengths 1 and 2, all positions after the system message), or project the vector out at every layer and position; random direction as control. Full E7 details still need their own amendment.
- **Automatic measures in the pilot:** the E6 proxy leak and readability. They are reported as changes against the same part's unsteered arm until Sahil's labels of the shared 40 are committed. A phrase-list measure of confirming is crude and unvalidated, and is marked so.
- **Known cost:** the people who set the full run will have seen dev-set pilot results. The test problems stay unseen.
- **Sampling:** pilot batch starts are offset by 6000 or more, so no sampling seed repeats.
- **Approvals:** from this date Sahil's approval is enough for pairs, near-miss values and the rubric; Abdel's is not waited for. The paper names who approved what.
- **Not run in the pilot:** tier 1 on test problems, tier 3, the second model. Full-set judge calls stay separate decisions.

**Amendment 2, 2026-11-30 (Sahil's decision, after the E3 result was seen; before any state or steering output on tutor prompts existed).**

- **E3 as registered: failed.** Job 7422341: removing passed (mean refusal probability 0.965 to 0.028; random control 0.964). Adding raised refusals from 0 to 15 of 100; 50 was required.
- **Cause.** The published phrase list has "I can't" with a straight apostrophe. Llama-3.1 mostly types a curly one. Seen from the openings of steered replies to harmless instructions.
- **Recheck** (`acl/v2/pilot/results/e3_recheck.json`): same direction and layer, 100 harmless instructions not used before (seed 2052). With the list unchanged: 1 to 8. With the apostrophe made straight before matching: 1 to 100; random control 0. Our hook gave the same reply as a separate hand-written hook on 100 of 100.
- **Change.** In E3 the apostrophe is made straight before matching. E3 is reported as **failed as registered, passed under the corrected count**, with both numbers. Go/no-go check 4 uses the corrected count and says so.
- **The stop on steering is lifted.** No other rule or threshold changes.
