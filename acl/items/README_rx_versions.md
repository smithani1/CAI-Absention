# Rx versions

| Version | Rule | Status |
|---|---|---|
| v1 (`items_v1.jsonl`, `states_llama_v1new_*` Rx rows, `correct_direction_llama.json`, `correct_direction_diagnostics_llama.json`) | answer + 1 | **Deprecated.** The stated number predicts the class. Do not generate, score or cite Rx results from it. W, R and Uk rows of v1 stay valid. |
| whole-group derangement draft (never committed as items) | any same (sign, digits) problem | **Rejected**, chance check failed (`acl/configs/items_v2_FAILED_chance_check.json`) |
| v2 (`items_v2.jsonl`, `rx_rule = derangement_v2`) | same-block derangement, prereg amendment 1 | Current. Use its `cv_fold`, `half` and `block` for everything that touches R or Rx. |
