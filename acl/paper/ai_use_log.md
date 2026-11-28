# AI-use log

| Date | Tool | Purpose | How it was checked |
|---|---|---|---|
| 2026-11-26 | Claude Code (Claude Opus) | Wrote acl/probe S4-S6 analysis scripts (fit_directions, prompt_effect, separability, probe_utils, synthetic test) on top of probe_core.py | test_synthetic.py: unit checks vs probe_core + end-to-end on planted synthetic states, ALL CHECKS PASSED |
| 2026-11-26 | Claude Code (Claude Opus) | Reading notes: acl/paper/related_notes.md, acl/paper/arr_call_notes.md | Notes cite the source pages; to be re-read by Sahil before use in paper text |
| 2026-11-26 | Claude Code (Claude Opus) | Wrote acl/items/build_items.py (S2, spec change 2026-11-26) | Script's own fail-loud acceptance checks; verifier run by Sahil, not by the agent |
| 2026-11-28 | Claude Code (Claude Opus 5.5) + Claude API (claude-opus-5-5) | S2 verifier: agent ran 220 low candidates x 2 blind solves through the Batch API on Sahil's key (Sahil asked for it 11-28, replacing the earlier rule that Sahil runs it). acl/items/run_verifier.py | Only answer-free prompts.jsonl sent (asserted keys); verified = both runs == dataset answer; build_items.py acceptance checks all PASS |
| 2026-11-28 | Claude Code (Claude Opus 5.5) | Wrote acl/probe/extract_states.py + run_extract.sbatch (S3); ran S1 sanity, S3, S4, S5, S6 | S1 reproduces archive 12/12; S3 checks PASS (1 last-token id, no NaN, reruns 0.0 diff); S4-S6 numbers come from the committed JSON |
