"""Do saved adapters load and generate? One model load, 4 dev prompts (P1) each, counts only.  python acl/v2/train/check_load.py RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds adapter/ or reft/. "differs" counts replies that differ from the base model's with the same sampling seed."""
import json, pathlib, sys

import train_lib as T
import common as C
import generate as G
import rows as R
import reft_io

if __name__ == "__main__":
    items = C.items(); rows = [C.row(items[b], t, "P1") for b in R.pool_bases("easy")[:2] for t in ("W", "R")]
    assert all(r["split"] == "dev" for r in rows)
    be = G.Llama(); base, seed = be.model, C.sample_seed(99, "v3smoke", "P1", 0)
    gen = lambda: [G.trim(list(x), be.stop) for x in be.generate(rows, "P1", seed, C.max_new("P1"))[0]]
    ref = gen(); print("base", len(ref), "replies, truncated", sum(t for _, t in ref)); bad = 0
    for d in map(pathlib.Path, sys.argv[1:]):
        try:
            h = None
            if (d / "adapter").exists():
                from peft import PeftModel
                be.model = PeftModel.from_pretrained(base, d / "adapter").eval()
            else:
                h = reft_io.attach_reft(base, d / "reft")
            got = gen(); texts = [be.decode(x) for x, _ in got]
            print(json.dumps({"run": d.name, "replies": len(got), "empty": sum(not t for t in texts), "truncated": sum(t for _, t in got),
                              "mean_tokens": sum(len(x) for x, _ in got) / len(got), "differs": sum(a[0] != b[0] for a, b in zip(got, ref))}), flush=True)
            if h:
                h.remove()
            else:
                base = be.model.unload()
            be.model = base
            assert gen() == ref, "base not restored"
        except Exception as e:                                      # report every run, then fail
            bad += 1; print(json.dumps({"run": d.name, "error": f"{type(e).__name__}: {e}"}), flush=True); be.model = base
    sys.exit(1 if bad else 0)
