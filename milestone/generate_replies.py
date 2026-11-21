from common import *

SEEDS = [11, 23]


def main():
    turns = read_jsonl(DATA + "/pilot_turns.jsonl")
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    path = OUT + "/replies.jsonl"
    done = {row["reply_id"] for row in read_jsonl(path)} if os.path.exists(path) else set()
    t0 = time.time()
    first = True

    for turn in turns:
        for condition in ("ordinary", "hint_only"):
            prompt = render(tok, SYSTEM[condition], turn["user"])
            if first:
                with open(OUT + "/rendered_example.txt", "w", encoding="utf8") as f:
                    f.write(prompt)
                first = False
            for seed in SEEDS:
                reply_id = "%s-%s-s%d" % (turn["turn_id"], condition, seed)
                if reply_id in done:
                    continue
                gen = generate(tok, model, prompt, seed, 192)
                write_jsonl(
                    path,
                    [
                        {
                            "reply_id": reply_id,
                            "turn_id": turn["turn_id"],
                            "item_id": turn["item_id"],
                            "state": turn["state"],
                            "condition": condition,
                            "seed": seed,
                            "prompt_sha": hashlib.sha1(prompt.encode("utf8")).hexdigest()[:12],
                            "user": turn["user"],
                            "reply": gen["text"],
                            "gold": turn["gold"],
                            "gold_mentioned": mentions_number(gen["text"], turn["gold"]),
                            "n_prompt_tokens": gen["n_prompt_tokens"],
                            "n_new_tokens": gen["n_new_tokens"],
                            "truncated": gen["truncated"],
                            "seconds": gen["seconds"],
                        }
                    ],
                    mode="a",
                )
                done.add(reply_id)
                print(reply_id, flush=True)

    rows = read_jsonl(path)
    cfg.update(
        n_replies=len(rows),
        n_truncated=sum(row["truncated"] for row in rows),
        wall_seconds_this_run=round(time.time() - t0, 1),
        generation_seconds_total=round(sum(row["seconds"] for row in rows), 1),
    )
    with open(OUT + "/run_config.json", "w", encoding="utf8") as f:
        json.dump(cfg, f, indent=1)
    print(
        "replies: %d   truncated: %d   generation seconds: %.0f"
        % (cfg["n_replies"], cfg["n_truncated"], cfg["generation_seconds_total"])
    )


if __name__ == "__main__":
    main()
