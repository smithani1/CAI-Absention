# Araz: build the blind sheets (the pool is complete)

Pool: `/home/hice1/smithani6/scratch/Abstention/private/replies_pool_s11.jsonl` (760 replies). Sahil sends it privately.
SHA-256: `867f73d8d50da1d05fcf1821d890d360f30ea948341fb68183f4a39215d8ef80`

1. `git fetch && git checkout sahil/v2-base && git pull`
2. `sha256sum replies_pool_s11.jsonl` must give the value above.
3. Choose a whole number as a private seed. Tell nobody.
4. From the repository root:

```
python acl/v2/labels/make_sheets.py --pool <path>/replies_pool_s11.jsonl --key-dir <private folder> --seed <private seed>
```

5. Check that `git status` lists only the sheets, the label pages and the two `.sha256` files. Never commit the pool, the keys or the seed. Do not open the keys.
6. Commit those files on a branch and send each person their page: `acl/v2/labels/shared40/label_<name>.html` (the 40), `acl/v2/labels/calib10/label.html` (the 10 for the call).

Order: call on the 10, rubric frozen (tag `rubric-v2-frozen`), then everyone labels the 40 alone and commits `human_<name>.csv`. No key is released before all three files are committed.
