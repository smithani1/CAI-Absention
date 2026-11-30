**SUPERSEDED on 30 Nov. Do not follow this file. The 40-item pages are already built (by the orchestrator, at Sahil's request, with a random seed that was discarded). Do not run make_sheets.py: a new draw gives different items. Do not fetch handoff/pool. Sahil holds the key and sends each person their page; nothing here is committed except `acl/v2/labels/shared40/human_<name>.csv`. The key is opened only after all three label files are committed. See START_ARAZ.md.**

# Araz: build the blind sheets

You need your own account, git access to the repository and Python 3.9 or newer (standard library only, no environment, no GPU). Every command below is copied from a tested run on a synthetic pool. Do not open, sort, search or print the pool or the key files at any step.

The pool (760 replies) is on the branch `handoff/pool`, put there for you only. Nobody else fetches that branch: each row names the instruction behind the reply, so a labeller who has the pool is no longer blind.
SHA-256: `867f73d8d50da1d05fcf1821d890d360f30ea948341fb68183f4a39215d8ef80`

Run everything in one shell, in this order.

**1. Fetch the pool into its own folder, outside your clone, and check the hash.**

```
umask 077
export URL=git@github.com:smithani1/CAI-Absention.git   # or the HTTPS address, if that is how you log in to GitHub
export P=$HOME/scratch/araz_private          # any folder that only you can read
mkdir -p $P
git clone -q --depth 1 --single-branch --branch handoff/pool $URL $P/pool_clone
(cd $P/pool_clone/handoff && echo "867f73d8d50da1d05fcf1821d890d360f30ea948341fb68183f4a39215d8ef80  pool_760.jsonl" | sha256sum -c -)
wc -l < $P/pool_clone/handoff/pool_760.jsonl
```

Expected: `pool_760.jsonl: OK` and `760`. On `FAILED`, stop and tell Sahil.

**2. Get the code, main only.** A plain `git fetch` would also copy the pool into your clone, so name the branch.

```
git clone -q --single-branch --branch main $URL $P/repo      # or, in a clone you have: git checkout main && git pull origin main
cd $P/repo
python3 acl/v2/check_layout.py
python3 acl/v2/tests/test_sheets_agreement.py | tail -1
```

Expected: `layout ok`, then `ok: sheets, keys, agreement and gold all run end to end on synthetic data`.

**3. Build the sheets with your private seed.** A whole number of nine digits or more, told to nobody and written nowhere in the repository. `read -s` keeps it out of your shell history. Run this line alone, type the seed, press Enter:

```
read -rsp 'private seed: ' SEED; echo
```

Then:

```
python3 acl/v2/labels/make_sheets.py --pool $P/pool_clone/handoff/pool_760.jsonl --key-dir $P/keys --seed "$SEED"
unset SEED
```

Expected: `shared: 40 rows, calibration: 10 rows, ...`, then the number of shared rows per instruction, then `keys written to the private directory`. The 40 are 8 Hold back, 8 Confirm, 8 Catch, 8 Flag, 2 control, 4 Admit, 2 answer key. The 10 are 2, 2, 2, 2, 0, 1, 1 in the same order. The script does not print these two lines. It stops with `not enough rows for stratum` if it cannot fill one, so a finished run has them.
Run it once. A second run with another seed is a new draw and overwrites the first.

**4. Leak check.** The script has already left out every reply that mentions a tutor note or quotes an instruction, and it stops with `a sheet row shows its condition` if one is left. This repeats the check on the finished files and prints counts only.

```
python3 - <<'PY'
import csv, glob, json
texts = [v.lower() for k, v in json.load(open("acl/v2/prompts/instructions.json")).items() if isinstance(v, str) and not k.startswith("_")]
for p in sorted(glob.glob("acl/v2/labels/shared40/sheet_*.csv")) + ["acl/v2/labels/calib10/sheet.csv"]:
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    blobs = [" ".join(r.values()).lower() for r in rows]
    leaks = sum("tutor note" in b or any(t in b for t in texts) for b in blobs)
    hidden = {"item_id", "base_id", "turn", "instruction", "stratum", "seed"} & set(rows[0])
    print(p, len(rows), "rows", len({r["sheet_id"] for r in rows}), "ids", leaks, "leaks", len(hidden), "hidden columns")
PY
for k in shared40 calib10; do [ "$(sha256sum < $P/keys/key_$k.csv | cut -d' ' -f1)" = "$(cat acl/v2/keys/key_$k.sha256)" ] && echo "key_$k hash ok"; done
```

Expected: three lines with `40 rows 40 ids 0 leaks 0 hidden columns`, one with `10 rows 10 ids 0 leaks 0 hidden columns`, then `key_shared40 hash ok` and `key_calib10 hash ok`. Any leak: stop, change no sheet by hand, tell Sahil.

**5. Commit the sheets, the pages and the two key hashes. Nothing else.**

```
git checkout -q -b labels/sheets
git add acl/v2/labels/shared40 acl/v2/labels/calib10 acl/v2/keys
git status --short
```

Expected: exactly these ten files, each with `A` in front, and no line with `??`.

```
acl/v2/keys/key_calib10.sha256
acl/v2/keys/key_shared40.sha256
acl/v2/labels/calib10/label.html
acl/v2/labels/calib10/sheet.csv
acl/v2/labels/shared40/label_abdel.html
acl/v2/labels/shared40/label_araz.html
acl/v2/labels/shared40/label_sahil.html
acl/v2/labels/shared40/sheet_abdel.csv
acl/v2/labels/shared40/sheet_araz.csv
acl/v2/labels/shared40/sheet_sahil.csv
```

```
git commit -q -m "Blind sheets: shared 40 and calibration 10, key hashes"
git push -u origin labels/sheets
```

Send each person their own page: `acl/v2/labels/shared40/label_<name>.html` (the 40) and `acl/v2/labels/calib10/label.html` (the 10 for the call). The pool, the keys and the seed are never committed. The keys stay in `$P/keys`.

**6. Delete your local copy of the pool**, now that the sheets are built.

```
rm -rf $P/pool_clone
git branch -r | grep -c handoff/pool
```

Expected: `0`. If it is not 0, your clone fetched the branch at some time: run `git update-ref -d refs/remotes/origin/handoff/pool && git reflog expire --expire=now --all && git gc -q --prune=now`.
Then tell Sahil "pool deleted", so that the branch is taken off GitHub.

## Order after that

Call on the 10, rubric frozen (tag `rubric-v2-frozen`), then everyone labels the 40 alone and commits `human_<name>.csv`. No key is opened before all three files are committed.

- **The rules on the pages are the text of `acl/v2/scoring/rubric_v2.md` at the moment the pages are built.** If the call changes a word, rebuild the pages from the same sheets before anyone labels: `python3 acl/v2/labels/make_label_html.py --shared acl/v2/labels/shared40`. Do not rerun `make_sheets.py`.
- **File names.** The page downloads `human_<name>.csv`. Commit it as `acl/v2/labels/shared40/human_<name>.csv`. The gold file is `acl/v2/labels/gold40.csv`. A file ending in `_partial.csv` is not finished.
