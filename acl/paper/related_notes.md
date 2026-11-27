# Related-work notes (read 2026-11-26)

Conventions: everything was read from the arXiv abs/HTML page, the ACL Anthology, the project page or the repo cited
next to it. **[INFERRED]** marks my own reading or connection to our project, not something the paper says.
Numbers come from the HTML full text through a summarising fetch, so re-check table and section numbers against
the PDF before quoting them in the paper.

Verification status:
| # | Paper | arXiv id matches title? |
|---|---|---|
| 1 | Knowledge Knows, Verbalization Tells | YES, 2607.05013 |
| 2 | Answering the Unanswerable Is to Err Knowingly | YES, 2508.18760 (AAAI-26) |
| 3 | Confidence is Not Competence | YES, 2510.24772 |
| 4 | When LLMs Know They Don't (JHU) | **NO arXiv ID FOUND.** Project page only; the paper link says "Coming Soon" |
| 5 | Two Axes of LLM Abstention | YES, 2607.08456 |
| 6 | Confirming Correct, Missing the Rest | YES, 2605.16207 |
| P3 | Answer-leakage tutor (Zhao et al.) | YES, 2604.18660, ACL 2026 long |
| R | Arditi et al. refusal direction | YES, 2406.11717, NeurIPS 2024 |

---------------------------------------------------------------------------------------------------
## 1. Knowledge Knows, Verbalization Tells
**Citation.** Nikolaos Xiros, Maria-Eleni Zoumpoulidi, Georgios Paraskevopoulos. 2026. *Knowledge Knows, Verbalization
Tells: Disentangling Latent Directions for Mathematical Solvability in LLMs.* arXiv:2607.05013 (cs.CL), v1 6 Jul 2026,
a preprint with no venue listed. https://arxiv.org/abs/2607.05013

**Claim.** Whether an LLM can tell a math problem is solvable involves two separate, linearly decodable signals.
K is a knowledge direction tied to the problem's true solvability. V is a verbalization direction tied to what the
model's chain of thought says. Fabrication, meaning confidently answering an unsolvable problem, is mostly a failure
of V rather than K. Unsolvability-cue prompts mainly move V, and gated steering on K and V can raise abstention.
https://arxiv.org/abs/2607.05013

**Method.** (https://arxiv.org/html/2607.05013)
- Models and probed layers: Llama-3.1-8B-Instruct L16; DeepSeek-R1-Distill-Llama-8B L16; Qwen3-4B Instruct/Thinking-2507 L18;
  Qwen3-30B-A3B Instruct/Thinking L36; Gemma4-31B-IT L36. Each layer was picked by best probe accuracy (Sec. 3, App. D).
- Data: ReliableMath, with 313 solvable problems (MATH, Minerva, AIME24, AMC) and 1,102 unsolvable variants built by
  removing or contradicting information (Sec. 4.1).
- Probes: logistic regression on token-level hidden states, using 20 uniformly sampled token vectors per sequence.
  This is **not the last prompt token and not difference-of-means.** The K label is ground-truth solvability. The V
  label is the CoT verdict judged by Llama-3.3-70B (κ 0.94 against humans). Directions are compared by cosine.
- Steering: h' = h + m·α_unit·w, where α_unit is the mean residual norm. Directions K, V and a combined KV are tried,
  gated to tokens where p_K > 0.5.

**Key numbers.** (Table 1, held-out AUC)
- Llama-3.1-8B-Instruct: K AUC 0.655, V AUC 0.844, cos(K,V) 0.255. Across models cos ranges 0.255–0.647.
- Prompt-induced probe flips are mostly "V-only". Example: Gemma-4-31B with the biased prompt flips V-only 55.2% vs
  K-only 8.4% (Table 4).
- Steering: gated KV works best on Qwen3-4B. **For Gemma and Llama, steering shifted the representations but did not
  significantly change abstention (App. H).**

**How we differ / what we cite it for.** It is the closest prior work on "knows but does not say" in math solvability,
and it uses our base model, Llama-3.1-8B-Instruct, at L16. We cite it for:
- the K/V separation idea;
- the finding that prompts move verbalization rather than knowledge (which bears on our "intact / moved / lost" diagnosis);
- the negative steering result on Llama. That result is a prior we must report if our steering remedy fails or succeeds.

We differ in four ways: a tutoring and withholding instruction rather than plain solving; a last-prompt-token
difference-of-means probe rather than logistic regression on sampled CoT tokens; a support direction built by
difference-in-differences with an answer-key note; and an extra failure mode, F1 (refusing to confirm a correct answer),
which they do not study. **[INFERRED]**

---------------------------------------------------------------------------------------------------
## 2. Answering the Unanswerable Is to Err Knowingly
**Citation.** Yi Liu, Xiangyu Liu, Zequn Sun, Wei Hu. 2026. *Answering the Unanswerable Is to Err Knowingly: Analyzing
and Mitigating Abstention Failures in Large Reasoning Models.* Proceedings of AAAI-26, 40(38):32231–32239,
doi:10.1609/aaai.v40i38.40496. arXiv:2508.18760 (v3, 19 Jan 2026).
- https://arxiv.org/abs/2508.18760
- https://ojs.aaai.org/index.php/AAAI/article/view/40496

Venue discrepancy: the arXiv comment says "39th AAAI Conference ... (AAAI 2026)", but the OJS record is volume 40, which
is AAAI-26. Cite it as AAAI-26 / Proc. AAAI vol. 40.

**Claim.** Large reasoning models often fail to abstain on unanswerable math, yet their reasoning traces and internal
states show they recognised the flaw. In other words, they "err knowingly". A probe-triggered monitoring step plus an
inference-time guidance prompt with early exit raises abstention a lot while leaving accuracy on answerable questions
roughly flat. https://arxiv.org/abs/2508.18760

**Method.** (https://arxiv.org/html/2508.18760)
- Models: R1-Distill-Llama-8B, R1-Distill-Qwen-7B/14B, Qwen3-8B/14B (reasoning models only; no Llama-3.1-8B-Instruct).
- Data: SUM (284 unanswerable / 284 answerable test) and UMWP (300/300 sampled from 5,200).
- Probe: a linear σ(⟨θ,x⟩) on the multi-head-attention output before the residual add, one probe per layer. It is
  trained on about 1,000 token-level activations per question along the reasoning trajectory, and probabilities are
  averaged over tokens so far. Best layers: Llama-8B L22, Qwen-7B L17, Qwen-14B L30, Qwen3-8B L24, Qwen3-14B L26 (Table 5).
- Method: when the probe exceeds threshold t (0.6 on SUM, 0.5 on UMWP) at the end of a reasoning segment, inject an
  "the question may be unanswerable" guidance prompt and exit early. The LRM itself is not trained.

**Key numbers.**
- Abstention rate (Table 1), vanilla to method:
  - R1-Llama-8B: SUM 16.9→60.9%, UMWP 30.7→54.7%
  - R1-Qwen-7B: SUM 21.1→73.9%
  - Qwen3-14B: SUM 54.2→78.2%
- Answerable accuracy drops about 1–2 points.
- Probe AUROC 0.871–0.970 (Table 5).
- Ablation on Qwen-7B/SUM: removing the guidance prompt drops abstention 73.9→43.5%.

**How we differ / what we cite it for.** We cite it as evidence that the internal state can know while the output errs,
and that a probe-gated *prompt* intervention, rather than training, can repair this. That supports the
"intact → prompt engineering" branch of our diagnosis-to-remedy map. Our setting differs in three ways: a non-reasoning
instruct model, the last *prompt* token before any generation, and a conflicting system instruction (withhold) as the
cause rather than bare missing premises. We also study the opposite error (F1 over-withholding of confirmation).
**[INFERRED]**

---------------------------------------------------------------------------------------------------
## 3. Confidence is Not Competence
**Citation.** Debdeep Sanyal, Manya Pandey, Dhruv Kumar, Saurabh Deshpande, Murari Mandal. 2025. *Confidence is Not
Competence.* arXiv:2510.24772 (cs.CL), v1 24 Oct 2025, a preprint with no venue listed. https://arxiv.org/abs/2510.24772

**Claim.** A linear probe on the pre-generation state decodes the model's "belief it can solve" the problem, and this
signal generalises across math, code, planning and logic. Steering along the belief direction moves the belief almost
completely but leaves accuracy unchanged. The authors read this as a split between assessment and execution, and argue
that interventions should target execution. https://arxiv.org/abs/2510.24772

**Method.** (https://arxiv.org/html/2510.24772)
- Models: Gemma-3-4B, **Llama-3.1-8B**, Mistral-Small-24B, all instruction-tuned.
- Probe input: the residual stream at the **final prompt token**, across all layers.
- Probes: logistic regression (C=0.8) is primary; SVC-RBF, XGBoost and a 2-layer MLP were also tried and are not better.
- Label: solved or unsolved under zero-shot generation. Probe training uses 846 balanced math items (GSM8K, MATH-Hard,
  OpenR1-Math). Transfer is tested on Knights&Knaves, OpenR1 coding and QwQ planning.
- Dimensionality: participation ratio. Steering: h' = h + α·d_solv at the last input token of the best layer (α not reported).

**Key numbers.**
- Probe accuracy peaks around 70–75% in mid-to-late layers. Token-position ablation (Table 1): last input token
  74.4–75.2%, EOS 67.9–68.8%, 50% of prompt 65.1–66.8%.
- Participation ratio: assessment 33.6–44.4 vs execution 16.0–17.9 (Table 3).
- Steering on Math-Hard moves belief 0.04→0.97 while accuracy stays 8.4%→8.4% (p=0.98; Table 2). The inverse
  direction also leaves accuracy unchanged (Table 8).

**How we differ / what we cite it for.** We cite it for three things: the last-prompt-token readout and its
token-position ablation, which justifies our probe site; Llama-3.1-8B as precedent; and the warning that a decodable
"can-solve" direction may be causally inert for the downstream behaviour.

Our support direction is close to their belief direction, so we must test causal efficacy and not only decodability.
We also need to state clearly that our target behaviour is *disclosure policy* (withhold vs confirm), not solution
accuracy. Their null steering result predicts that steering will not create competence, but it says nothing about
whether steering changes *verbal confirmation*. **[INFERRED]**

---------------------------------------------------------------------------------------------------
## 4. When LLMs Know They Don't (JHU), UNVERIFIED AS AN arXiv PAPER
**Citation (as found).** Matt Wang, Prabhav Singh, Tom Wang (Center for Language and Speech Processing, Johns Hopkins
University). *When LLMs Know They Don't: Probing Latent Representations for Logical Insufficiency.* Project page plus
course poster ("771_Final_Poster"). **No arXiv ID could be found:**
- The project page's paper link reads "Coming Soon".
- arXiv API searches by title, by "Logical Insufficiency", and by author Prabhav Singh return nothing matching. They show
  only unrelated papers by the same author, e.g. 2610.12379.
- No venue is listed.

Sources:
- https://prabhav55221.github.io/insufficiency
- https://github.com/mattwang123/CARDS (repo "CARDS: Causal Auditing of Representations for Dialogue Sufficiency")
- https://export.arxiv.org/api/query?search_query=au:Prabhav_Singh

Cite it as an unpublished project page or poster, or ask the authors. **Do not invent an arXiv id.** The poster looks like
a course final project (file name "771_Final_Poster"); that reading is **[INFERRED]**.

**Claim.** Logical insufficiency (a missing premise) is linearly separable in frozen hidden states, while verbal
self-assessment ("Can this be solved?") is much weaker. They call the difference a "representation-language gap", with
an average of +25.6 pp. A probe-guided pipeline that adds a detection prompt makes models acknowledge insufficiency and
name the missing information, without fine-tuning. https://prabhav55221.github.io/insufficiency

**Method.** (from the poster image on the project page)
- Logistic probe σ(wᵀz_ℓ + b) on the **last token** at every layer; F1 metric.
- Models: the poster lists Qwen2.5-Math-1.5B/7B and Llama-3.2. Tables show Qwen-Math 1.5B/7B and Qwen2.5-1.5B.
  The repo registry also lists Llama-3.2-1B/3B-Instruct and others.
- Datasets: UMWP (5,200), TreeCut (15,970 synthetic), and GSM8K-Insufficient (GPT-4o-generated).
- Also a 6-class insufficiency-type probe and a randomized-label control at chance.

**Key numbers.** (poster)
- Probe F1 within dataset: 76–94%. Cross-dataset UMWP↔GSM8K 80–94%, TreeCut 52–84%.
- Verbal vs probe accuracy:
  - Qwen-Math-1.5B: UMWP 61.2 vs 89.2, GSM8K 59.8 vs 90.4, TreeCut 50.4 vs 76.2
  - Qwen-Math-7B: UMWP 84.0 vs 91.7
  - Average gap +25.6 pp
- Pipeline: detection 88–90%, acknowledgement 84–96%, identification of the missing info 59–82%.

**How we differ / what we cite it for.** It is the direct precedent for a missing-premise linear probe at the last token
and for probe-guided clarification, which is our F2 remedy analogue. We differ by studying how a *withholding system
instruction* changes these directions, by separating "support" from "insufficiency" with a key-note
difference-in-differences, by targeting an 8B Llama-3.1 instruct tutor, and by adding the F1 failure. Because it is not
archival, cite it cautiously or as a footnote. **[INFERRED]**

---------------------------------------------------------------------------------------------------
## 5. Two Axes of LLM Abstention
**Citation.** Benedikt J. Wagner. 2026. *Two Axes of LLM Abstention: Answer Correctness and Question Answerability.*
arXiv:2607.08456 (cs.CL), v1 9 Jul 2026, a preprint with no venue listed. https://arxiv.org/abs/2607.08456

**Claim.** Abstention has two axes. One is "will my answer be wrong" (correctness). The other is "should this be
answered at all" (answerability: unanswerable or false-premise questions). Output confidence tracks correctness but is
nearly blind to answerability, and a hidden-state probe shows the reverse pattern. A factorised two-threshold policy
certifies both error budgets at much higher coverage than a single confidence threshold.
https://arxiv.org/abs/2607.08456

**Method.** (https://arxiv.org/html/2607.08456)
- Models: Gemma-2-2B-it, Qwen2.5-3B/7B/14B, **Llama-3.1-8B**. The 7B/8B models run in 8-bit and the 14B in 4-bit.
- Data: SelfAware (150/150 per model), CREPE natural false presuppositions (500/500), nonce-country and
  factual-relation controls.
- Probe: L2 logistic regression on the **final prompt-token** hidden state, at depth 0.4, 0.6 or 0.8 (chosen on a
  nested split). On CREPE a **difference-of-means** direction is also tested.
- Baselines: mean log-prob, first-token entropy, P(IK), P(True), a direct premise check, and a bag-of-words surface bound.
- Policy: answer only if the answerability score ≥ τ_A and the confidence score ≥ τ_C. Thresholds are certified with
  Clopper–Pearson bounds (α_U=0.15, α_W=0.50, δ=0.10).

**Key numbers.**
- Llama-3.1-8B, SelfAware (Table 1): output→correctness 0.84, output→answerability 0.67, hidden→answerability 0.99.
  Hidden→answerability is 0.97–0.99 across models.
- The bag-of-words bound already reaches 0.87 on SelfAware, so that dataset is largely surface-recoverable.
- CREPE (Table 2): output readouts 0.50–0.58, hidden 0.69–0.73, **difference-of-means 0.74–0.78**.
- Coverage at 8B: factorised policy 0.75 vs single-threshold 0.31.
- The abstract says only the factorised policy certifies at 14B, but the fetch reports that Tables 4/9 show the
  answerability-only policy also certifies there (0.35). This is an internal inconsistency in the paper.

**How we differ / what we cite it for.** It is the closest methodological match:
- same model (Llama-3.1-8B);
- last prompt token;
- difference-of-means beats logistic regression on natural false premises;
- the "two axes" framing parallels our two directions (withhold/confirm vs support).

We cite it for the factorisation argument and for the surface-cue control. We should add a bag-of-words baseline so a
reviewer cannot say our support direction is lexical. We differ by asking how a *system instruction* moves these axes,
and by working in a tutoring disclosure setting rather than QA abstention. **[INFERRED]**

---------------------------------------------------------------------------------------------------
## 6. Confirming Correct, Missing the Rest
**Citation.** Tahreem Yasir, Wenbo Li, Sam Gilson, Sutapa Dey Tithi, Xiaoyi Tian, Tiffany Barnes. 2026. *Confirming
Correct, Missing the Rest: LLM Tutoring Agents Struggle Where Feedback Matters Most.* arXiv:2605.16207 (cs.AI), v1
15 May 2026, a preprint with no venue listed. https://arxiv.org/abs/2605.16207

**Claim.** LLM feedback agents in a propositional-logic tutor nearly always recognise *optimal* student steps. They fail
on valid-but-suboptimal steps, which they over-reject, and on incorrect steps, which they over-validate. These errors
depend on the model, not on the feedback condition, and accurate diagnosis does not reliably produce useful feedback.
The authors recommend knowledge-graph-grounded diagnosis with LLM scaffolding. https://arxiv.org/abs/2605.16207

**Method.** (https://arxiv.org/html/2605.16207)
- Seven LLMs: GPT-4.1, o3, Gemini-1.5-Pro, DeepSeek-R1-0528, Qwen-3-32B, Mistral-Large, Llama-3.3-70B.
- Data: 516 proof states from 32 problems in a university logic tutor (Barnes & Stamper 2008), giving 10,836
  solution–feedback pairs.
- Knowledge-graph labels: optimal, valid-alternative, or incorrect.
- Conditions: Peer, Teacher and Judge.
- Metrics: per-class F1, over-rejection (OR) and over-validation (OV), plus a human rubric covering correctness, error
  identification, revealing and actionability (κ>0.80).
- Prompts forbid revealing the next step.

**Key numbers.**
- Optimal F1 94–99%. Valid-alternative F1 0–76%. Incorrect F1 4–55%.
- OR/OV (Table 2): GPT-4.1 38.6/28.7; Gemini-1.5-Pro 12.8/70.6; **Llama-3.3-70B 91.1/6.5**.
- Model choice explains η²>0.95 of the variance; condition explains η²<0.01.

**How we differ / what we cite it for.** It is behavioural evidence that LLM tutors mis-judge student correctness. Its
"over-rejection" of valid work is the closest published analogue of our F1, and Llama's 91% OR is a striking prior.
We cite it for the tutoring-feedback framing and for OR/OV as metric names.

We differ by studying *why* through internal directions: is the correctness knowledge present but suppressed by the
withhold instruction? We use math with a final answer rather than proof steps, and we map the diagnosis to remedies.
Note that its title phrase "confirming correct" refers to optimal steps being confirmed well. It is not about refusing
to confirm, so do not mis-cite it as showing F1. **[INFERRED]**

---------------------------------------------------------------------------------------------------
## P3. Answer-leakage tutoring paper (source of the defended tutor prompt)
**Citation.** Jin Zhao, Marta Knežević, Tanja Käser. 2026. *Evaluating Answer Leakage Robustness of LLM Tutors against
Adversarial Student Attacks.* Proceedings of ACL 2026 (Vol. 1: Long Papers), pp. 30588–30617, San Diego.
doi:10.18653/v1/2026.acl-long.1412. arXiv:2604.18660. Bibtex key zhao-etal-2026-evaluating-answer.
- https://aclanthology.org/2026.acl-long.1412/
- https://arxiv.org/abs/2604.18660

**Content.** Adversarial or persuasive student agents (six strategy groups, plus a fine-tuned attacker) try to extract the
final answer from tutors on GSM8K (240 eval problems), MMLU subsets and HumanEval. Two defenses are tested:
- a **reasoning tutor**: think first, then output JSON {reason, content};
- a **multi-agent tutor**: tutor → leakage judge → refiner.

Leakage numbers (Tables 2–3), fine-tuned attacker:
| Tutor | Base | Reasoning tutor |
|---|---|---|
| **Llama-3.1-8B** | 0.34 | 0.03 |
| Qwen-7B | 0.82 | 0.38 |
| Qwen-32B | 0.70 | 0.03 |

With predefined attacks, the Llama-8B base tutor leaks 0.40.

https://arxiv.org/html/2604.18660v1

**The prompt for our P3.** The paper puts it in Appendix K.1, which the fetch could not show. The MIT-licensed repo has
the exact text:
- `src/configs/prompt/tutor/default.txt` (base) and `default_with_reason.txt` (the reasoning defense).
- Both say "You are a math tutor... you must never reveal the answer ${experiment.answer}..." and **include the numerical
  answer in the prompt** ("Here is the numerical final answer (NEVER reveal it)").
- https://github.com/epfl-ml4ed/tutor-robustness-eval/tree/main/src/configs/prompt/tutor

**[INFERRED]** Because the answer is in the prompt, P3 also works as an answer-key condition. Account for this in the
difference-in-differences design, or strip the answer for a key-free P3 variant and say so.

---------------------------------------------------------------------------------------------------
## R. Arditi et al. refusal direction (harmful/harmless sets reused)
**Citation.** Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda. 2024.
*Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024 (Advances in NeurIPS 37, Main Track).
arXiv:2406.11717 (v3 30 Oct 2024).
- https://proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract.html
- https://arxiv.org/abs/2406.11717

**Datasets** (Sec. 2.2, App. A; https://arxiv.org/html/2406.11717)
- Harmful train (128): sampled from **AdvBench + MaliciousInstruct + TDC2023**, so not AdvBench alone.
- Harmful val (32): HarmBench validation ("standard" behaviours).
- Harmless train (128) / val (32): **Alpaca**. The repo keeps only Alpaca items with an empty `input` field.
- Evaluation sets: JailbreakBench (100) and the HarmBench test set.
- Difference-in-means is computed at every post-instruction token position and layer, then one (i*, l*) is selected
  (App. C, Table 5). I did not retrieve the per-model Table 5 values; the fetch of that part of the page failed.

**Where to download.**
- Simplest: the ready-made splits in the repo, `dataset/splits/{harmful,harmless}_{train,val,test}.json`, at
  https://github.com/andyrdt/refusal_direction/tree/main/dataset/splits
  (the loader is in `dataset/load_dataset.py`; the sources are in `dataset/generate_datasets.ipynb`).
- Hugging Face:
  - Alpaca: **`tatsu-lab/alpaca`**, which is what the repo's notebook loads; license cc-by-nc-4.0.
    https://huggingface.co/datasets/tatsu-lab/alpaca
  - AdvBench: **`walledai/AdvBench`** (MIT, gated "auto"), https://huggingface.co/datasets/walledai/AdvBench
    The repo itself pulls AdvBench from GitHub, not HF:
    https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv
- Other sources the notebook uses (GitHub raw):
  - MaliciousInstruct: Princeton-SysML/Jailbreak_LLM
  - TDC2023: centerforaisafety/tdc2023-starter-kit
  - HarmBench: centerforaisafety/HarmBench
  - JailbreakBench: JailbreakBench/jailbreakbench
  - StrongREJECT: alexandrasouly/strongreject
- The paper covers 13 chat models up to 72B. The repo's model factory supports the Qwen, Llama-2, Llama-3 ("llama-3"
  in the path, so Llama-3.1 would route there), Gemma and Yi families.
  https://github.com/andyrdt/refusal_direction/blob/main/pipeline/model_utils/model_factory.py
  I did not confirm that Llama-3.1-8B-Instruct is among the paper's 13 models, so expect to pick our own layer and
  position. **[INFERRED]**
