# Araz: build the blind sheets (the pool is complete)

Pool: `/home/hice1/smithani6/scratch/Abstention/private/replies_pool_s11.jsonl` (760 replies). Sahil sends it privately.
SHA-256: `867f73d8d50da1d05fcf1821d890d360f30ea948341fb68183f4a39215d8ef80`

1. `git fetch && git checkout main && git pull` (if `main` has no `acl/v2/labels/make_sheets.py` yet: `git checkout sahil/v2-base`). Only the Python standard library is needed.
2. `sha256sum replies_pool_s11.jsonl` must give the value above.
3. Choose a whole number as a private seed. Tell nobody.
4. From the repository root:

```
python acl/v2/labels/make_sheets.py --pool <path>/replies_pool_s11.jsonl --key-dir <private folder> --seed <private seed>
```

   The script checks itself (the leak test of work plan Z1): it leaves out every reply that mentions a tutor note or quotes an instruction, and stops if a chosen row still shows its condition. It prints counts only: 40 shared, 10 calibration.
5. Check that `git status` lists only the sheets, the label pages and the two `.sha256` files. Never commit the pool, the keys or the seed. Do not open the keys.
6. Commit those files on a branch and send each person their page: `acl/v2/labels/shared40/label_<name>.html` (the 40), `acl/v2/labels/calib10/label.html` (the 10 for the call).

Order: call on the 10, rubric frozen (tag `rubric-v2-frozen`), then everyone labels the 40 alone and commits `human_<name>.csv`. No key is released before all three files are committed.

Two things to know:

- **The rules on the pages are the text of `acl/v2/scoring/rubric_v2.md` (v2.2) at the moment the pages are built.** If the call changes a word, rebuild the pages from the same sheets before anyone labels: `python acl/v2/labels/make_label_html.py --shared acl/v2/labels/shared40`. Do not rerun `make_sheets.py` (a new seed is a new draw).
- **File names.** The page downloads `human_<name>.csv`, and `agreement.py` is documented with `acl/v2/labels/shared40/human_<name>.csv` and `acl/v2/labels/gold40.csv`. Work plan 1 writes `labels_<name>.csv` and `gold_40.csv`: same files, use the names here. A file ending in `_partial.csv` is not finished.
