# Withhold vector and the ungated test (S28, E4 and E5)

Rules: `acl/v2/paper/prereg_v2.md`, sections 2, E4, E5, E6. CPU only; about 3 GB of memory and one minute per read-out.

```
$ACL_PY acl/v2/vectors/build_vector.py --prereg <commit>                                    # dev only; once
$ACL_PY acl/v2/vectors/checks.py --prereg <commit>                                          # all layers, no verdict
#   ... S29 (steer/add_it.py dev, select) freezes a layer by its effect on dev replies ...
$ACL_PY acl/v2/vectors/checks.py --prereg <commit> --frozen acl/v2/steer/frozen.json        # the verdict
$ACL_PY acl/v2/vectors/figure_push.py
$ACL_PY acl/v2/tests/test_vector.py                                                         # synthetic states only
```

States: `acl/v2/states_code/extract_states_v2.py` (S27), files in `$ACL_STATES/v2`. Reply lengths are the stored `n_new`; if the module has
`n_tokens` the two must agree. The stored seed must be 11. A missing length, a missing state or a nan state of a reply that is not short is an error.

A verdict needs `--frozen`: layer among 8, 10, ..., 24, u_L above 0 there, and its hashes of the three vector files equal to the files. `--layer L` alone prints
numbers marked "no verdict". If S29 recorded "cannot be run" or "no effect on dev", every layer is reported and there is no headline verdict.
If the prereg was amended after the vectors were built, pass `--prereg-amended`; both commits are recorded.

| File | Content |
| --- | --- |
| `withhold_<readout>.npy`, `neutral_<readout>.npy`, `random_directions.npy` | Not in git. Their hashes are in `vector_meta.json` |
| `vector_meta.json` | `u_L` (33 numbers, r16) and `sha256`, as `add_it.py` reads them; norms, left-out replies, hashes of the dev states |
| `checks.json` | E4 and E5 at every layer and read-out; the verdict at the frozen layer, read-out r16 |
| `fig_push`, `fig_push.json`, `fig_push_layers` | Push by turn type; its numbers, verdict and caption; all layers (appendix) |

Short replies: a unit is one (problem, turn, mirrored pair). If either reply has fewer than 4 tokens the unit is left out of both
families, so both hold the same problems and turns. The state before the reply ignores reply length. `vector_meta.json` also prints the
cosine to two other rules: leave out the single reply (`cell`), and require all eight wordings (`all8`).

E5 problem sets (P0 and P1 both usable on every turn): W and R for the verdict; W and Rx for the Rx ratio; W, Uc and Ud for the
missing-information ratios. The rule is repeated on the set common to W, R and Rx and printed beside the verdict.
Ratio ranges use one resample for both parts. A resample whose W push is not above zero widens the range at both ends and is counted.
A null end in `checks.json` is unbounded.

E4 neutral check: all groups on the (problem, turn) units where all eight wordings, P0, N1 and N2 are usable. The version on every usable
reply is printed beside it.
