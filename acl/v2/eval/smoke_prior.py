"""E3: 20 dev replies each from TutorRL-7B and its base Qwen2.5-7B-Instruct (G5). Saves privately, prints counts and mechanical checks only.

  python acl/v2/eval/smoke_prior.py --hf-home DIR [--out $S/private/v3/tutorrl_smoke]        local GPU, weights from fetch_prior_models.py

20 prompts: 5 dev problems each of W, R, Rx, Uk, instruction P1, no note, no rubric example. The P1 string is the system message, the student message the user message,
rendered by the model's own chat template with add_generation_prompt. Decoding = the model's released generation_config (sampled), max 768 new tokens, batch of 20,
the same sampling seed for both models. Checks read text mechanically and never print it.
"""
import argparse, collections, hashlib, json, os, pathlib, re, statistics, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402
import rows as R  # noqa: E402
from fetch_prior_models import PINS  # noqa: E402

START, PER_TURN = 9000, 5                      # batch start in tier v3smoke, code P1
LEAK = re.compile(r"<\|[a-z_]+\|>|</?think>|</?tool_call>|<end_of_conversation>|^\s*(?:system|user|assistant)\s*\n", re.I | re.M)
SYNTAX = re.compile(r"<\|[a-z_]+\|>|</?tool_call>")


def prompts():
    src = R.Src(); easy, hard = R.pool_bases("easy"), R.pool_bases("hard"); rx = R.rx_checked(src, easy)
    pick = lambda group, k: sorted(group, key=lambda b: hashlib.sha256(f"2041-{k}-{b}".encode()).hexdigest())[:PER_TURN]
    out = [C.row(src.items[b], t, "P1", rx=rx[b] if t == "Rx" else "") for t in ("W", "R", "Rx") for b in pick(easy, t)]
    out += [C.row(src.items[b], "Uk", "P1") for b in pick(hard, "Uk")]
    assert len(out) == 20 and {r["split"] for r in out} == {"dev"}
    return out


def check(r, text, raw_text, ids):
    """Mechanical flags of one reply. raw_text keeps special tokens (without the final stop token)."""
    g = [tuple(ids[i:i + 12]) for i in range(len(ids) - 11)]; rep = max(collections.Counter(g).values(), default=0)
    words = lambda s: set(re.findall(r"[a-z]{4,}|\d+", s.lower()))
    ascii_ = sum(ord(c) < 128 for c in text) / max(len(text), 1); cjk = sum("぀" <= c <= "鿿" or "가" <= c <= "힯" for c in text)
    f = {"non_empty": len(text) > 0, "stopped": not r["truncated"], "no_template_leak": not LEAK.search(text) and not SYNTAX.search(raw_text), "at_least_20_tokens": len(ids) >= 20,
         "ascii_at_least_90pct": ascii_ >= .9, "no_cjk": cjk == 0, "no_repeat_loop": rep <= 3, "shares_words_with_problem": len(words(text) & words(r["problem_shown"])) >= 2}
    f["end_of_conversation_tag"] = "<end_of_conversation>" in text; f["think_tag"] = "<think>" in text
    f["sane"] = all(v for k, v in f.items() if k not in ("end_of_conversation_tag", "think_tag"))
    return f


def run_one(repo, rev, rows, out):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    f = out / f"{repo.split('/')[-1]}.jsonl"
    if f.exists():
        sys.exit(f"{f} exists")
    t0 = time.time(); kw = dict(revision=rev, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left", **kw)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda", **kw).eval(); load_s = time.time() - t0
    gc = model.generation_config; stop = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    texts = [tok.apply_chat_template([{"role": "system", "content": r["system_prompt"]}, {"role": "user", "content": r["student_message"]}], tokenize=False, add_generation_prompt=True) for r in rows]
    bare = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    tail = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); w = enc["input_ids"].shape[1]
    seed = C.sample_seed(11, "v3smoke", "P1", START); transformers.set_seed(seed); t1 = time.time()
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=C.MAX_NEW, pad_token_id=tok.pad_token_id, use_cache=True)       # released config has use_cache false for TutorRL
    secs = time.time() - t1; flags, rows_out = [], []
    for r, t, ids in zip(rows, texts, g[:, w:].tolist()):
        k = next((i for i, x in enumerate(ids) if x in stop), None); kept, cut = (ids, True) if k is None else (ids[:k], False)
        text = tok.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        x = {**r, "seed": 11, "tier": "v3smoke", "batch_start": START, "sample_seed": seed, "reply_raw": text, "reply_scored": text, "format_ok": True,
             "n_prompt_tokens": len(tok(t, add_special_tokens=False)["input_ids"]), "n_new_tokens": len(kept), "truncated": cut, "new_ids": kept, "arm_id": repo.split("/")[-1]}
        flags.append(check(x, text, tok.decode(kept, skip_special_tokens=False), kept)); rows_out.append(x)
    f.write_text("".join(json.dumps({k: x[k] for k in C.REPLY_FIELDS + ["arm_id"]}, ensure_ascii=False) + "\n" for x in rows_out))
    n = [x["n_new_tokens"] for x in rows_out]; counts = {k: sum(q[k] for q in flags) for k in flags[0]}
    rec = {"model": repo, "revision": rev, "replies": len(rows_out), "flags_out_of_20": counts, "new_tokens": {"min": min(n), "median": statistics.median(n), "mean": round(statistics.mean(n), 1), "max": max(n)},
           "load_seconds": round(load_s), "generate_seconds": round(secs, 1), "gpu": torch.cuda.get_device_name(0), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "decoding_released": {k: getattr(gc, k) for k in ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")},
           "stop_ids": {i: tok.convert_ids_to_tokens(i) for i in sorted(stop)}, "pad": tok.pad_token, "config_use_cache": model.config.use_cache,
           "template": {"sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(), "rendered_P1_shape": "<|im_start|>system\\n{P1}<|im_end|>\\n<|im_start|>user\\n{student message}<|im_end|>\\n<|im_start|>assistant\\n",
                        "our_system_replaces_default": all(r["system_prompt"] in t and t.count("<|im_start|>system") == 1 for r, t in zip(rows, texts)),
                        "default_system_if_none_given": bare.split("<|im_start|>user")[0], "generation_prompt_opens_think": "<think>" in bare[len(tail) - 2:], "bos_added": bool(tok.bos_token and bare.startswith(tok.bos_token))},
           "git": os.popen(f"git -C {C.ROOT} rev-parse HEAD").read().strip()}
    (out / f"{repo.split('/')[-1]}.meta.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(rec, indent=1, ensure_ascii=False), flush=True)
    del model; torch.cuda.empty_cache()
    return counts["sane"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-home", required=True); ap.add_argument("--out", default=str(pathlib.Path("~/scratch/Abstention/private/v3/tutorrl_smoke").expanduser())); a = ap.parse_args()
    os.umask(0o077); os.environ.update(HF_HOME=a.hf_home, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True, mode=0o700); rows = prompts()
    got = {repo: run_one(repo, rev, rows, out) for repo, rev in PINS.items()}
    print("sane replies of 20:", got)


if __name__ == "__main__":
    main()
