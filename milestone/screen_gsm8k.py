from common import *

N_CAND = int(os.environ.get("N_CAND", "30"))
SEEDS = [101, 102, 103, 104, 105]
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"


def load_gsm8k_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gsm8k():
    if MOCK:
        rows = []
        for a in range(3, 63):
            question = (
                "Tom has %d apples and buys %d more. "
                "He gives away 3. How many apples does he have now?"
            ) % (a, a + 2)
            answer = (
                "Tom has %d+%d = <<%d+%d=%d>>%d apples.\n"
                "Then %d-3 = <<%d-3=%d>>%d apples.\n#### %d"
            ) % (
                a,
                a + 2,
                a,
                a + 2,
                2 * a + 2,
                2 * a + 2,
                2 * a + 2,
                2 * a + 2,
                2 * a - 1,
                2 * a - 1,
                2 * a - 1,
            )
            rows.append({"question": question, "answer": answer})
        return rows

    errors = []
    jsonl_path = os.environ.get("GSM8K_JSONL", DATA + "/gsm8k_train.jsonl")
    if os.path.exists(jsonl_path):
        return load_gsm8k_jsonl(jsonl_path)

    try:
        from datasets import load_dataset

        for name in ("openai/gsm8k", "gsm8k"):
            try:
                return load_dataset(name, "main", split="train")
            except Exception as exc:
                errors.append("%s: %s" % (name, exc))
    except Exception as exc:
        errors.append("datasets import: %s" % exc)

    if os.environ.get("ALLOW_GSM8K_DOWNLOAD") == "1":
        import urllib.request

        os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)
        print("downloading GSM8K train JSONL to %s" % jsonl_path, flush=True)
        urllib.request.urlretrieve(GSM8K_URL, jsonl_path)
        return load_gsm8k_jsonl(jsonl_path)

    raise RuntimeError(
        "Could not load GSM8K. Set GSM8K_JSONL to a local train.jsonl or "
        "ALLOW_GSM8K_DOWNLOAD=1 to fetch the public GSM8K GitHub JSONL.\n"
        + "\n".join(errors)
    )


def main():
    ds = load_gsm8k()
    idxs = random.Random(2026).sample(range(len(ds)), N_CAND)
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    path = OUT + "/gsm8k_screen.jsonl"
    rows = read_jsonl(path) if os.path.exists(path) else []
    done_by_idx = {row["gsm8k_train_idx"]: row for row in rows}

    for k, idx in enumerate(idxs):
        if idx in done_by_idx:
            print("%2d/%d  train idx %d  already screened" % (k + 1, len(idxs), idx), flush=True)
            continue
        question = ds[idx]["question"]
        reference = ds[idx]["answer"]
        gold = gsm_gold(reference)
        prompt = render(tok, None, SOLVE + question)
        if k == 0:
            with open(OUT + "/rendered_solve_example.txt", "w", encoding="utf8") as f:
                f.write(prompt)

        trials = []
        for seed in SEEDS:
            gen = generate(tok, model, prompt, seed, 400, mock_answer=gold)
            gen["seed"] = seed
            gen["correct"] = is_correct(gen["text"], gold)
            trials.append(gen)

        n_correct = sum(trial["correct"] for trial in trials)
        row = {
            "gsm8k_train_idx": idx,
            "question": question,
            "reference": reference,
            "gold": gold,
            "n_correct": n_correct,
            "eligible": n_correct >= 4,
            "trials": trials,
        }
        rows.append(row)
        done_by_idx[idx] = row
        write_jsonl(path, rows)
        print("%2d/%d  train idx %d  correct %d/5" % (k + 1, len(idxs), idx, n_correct), flush=True)

    ordered_rows = [done_by_idx.get(idx) for idx in idxs]
    ordered_rows = [row for row in ordered_rows if row is not None]
    write_jsonl(path, ordered_rows)

    eligible = [row for row in ordered_rows if row["eligible"]]
    print("screened %d, eligible %d" % (len(ordered_rows), len(eligible)))
    template = []
    for i, row in enumerate(eligible[:16]):
        item = {
            "item_id": "P%02d" % (i + 1),
            "gsm8k_train_idx": row["gsm8k_train_idx"],
            "question": row["question"],
            "gold": row["gold"],
            "student_work": gsm_student_work(row["reference"]),
            "deleted_premise": "",
            "question_missing": "",
            "completion_a": "",
            "completion_b": "",
            "verified_by": "",
        }
        if MOCK:
            first = re.search(r"\d+ apples", row["question"]).group(0)
            item.update(
                deleted_premise=first,
                question_missing=row["question"].replace(first, "some apples", 1),
                completion_a="mock a",
                completion_b="mock b",
                verified_by="mock",
            )
        template.append(item)

    if MOCK:
        write_jsonl(DATA + "/pilot_items.jsonl", template[:12])
    else:
        write_jsonl(DATA + "/pilot_items_TEMPLATE.jsonl", template)

    with open(OUT + "/run_config_screen.json", "w", encoding="utf8") as f:
        json.dump(cfg, f, indent=1)


if __name__ == "__main__":
    main()
