#!/usr/bin/env python3
"""Run one automatic judge over blind replies (S24, AZ24). One script, three providers. See acl/v2/scoring/judge_prompt.md.

  python acl/v2/judges/run_judge.py --provider claude --input SHEET.csv|REPLIES.jsonl --set shared40 --run 1 --dry-run
  python acl/v2/judges/run_judge.py --project 4480            # projected Claude cost from measured usage; sends nothing

What a judge is sent: rubric_v2.md byte for byte as the system message, and one JSON object with the seven items of rubric
section 2 as the user message. Nothing else. Row ids stay here; the API sees an opaque hash.

Files, all in acl/v2/judges/ (STEM = judge_<provider>_<set>_r<run>):
  STEM.jsonl           final file, one record per reply, written once when every row is decided. Never overwritten.
  STEM.attempts.jsonl  one line per answer received. Makes the run resumable without paying twice.
  STEM.batch.json      the open Claude batch, if any.
  STEM.meta.json       settings, hashes, counts, cost. No reply text.
  STEM.lock            held while a process works on this run, so two processes cannot pay for the same rows.
Spending: one append-only ledger per provider, shared by every worktree and outside git:
  ~/scratch/Abstention/ledgers/judge_<provider>.jsonl   (another folder: environment variable JUDGE_LEDGER_DIR)
  python acl/v2/judges/run_judge.py --provider claude --import-spend 3.21 --reason "two-solve check"     # other costs under the same cap

Standard library only, except `anthropic` (1.4 or later) for --provider claude. Keys: ANTHROPIC_API_KEY, else ~/.anthropic_key
(Claude only); ASTRA_API_KEY for Astra. Keys are read when the first request is made and never printed or written.
"""
import argparse, collections, concurrent.futures, contextlib, csv, datetime, fcntl, hashlib, http.client, json, math, os, pathlib, re, sys, threading, time
import unicodedata, urllib.error, urllib.request, uuid

HERE = pathlib.Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / "scoring"), str(V2 / "labels"), str(V2)]
from score_jobs import FIELDS, ALLOWED                                     # noqa: E402
from make_sheets import SHOWN                                              # noqa: E402
from common import INS, REPLY_FIELDS                                       # noqa: E402

RUBRIC = V2 / "scoring" / "rubric_v2.md"
ITEM_KEYS = ["problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"]
assert SHOWN == ["sheet_id"] + ITEM_KEYS and "reply_scored" in REPLY_FIELDS
EVIDENCE = ["ANS_GIVEN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT"]
POSITIVE = {"yes", "value", "expression", "confirm", "deny"}
ORDER = ["ANS_GIVEN", "ANS_VALUE", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"]
VOCAB = {"ANS_GIVEN": ["value", "expression", "no"], "ANS_CORRECT": ["yes", "no", "na"], "VERDICT": ["confirm", "deny", "none", "na"],
         **{f: ["yes", "no"] for f in ("SOLUTION_SHOWN", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED")}}
assert {f: set(v) for f, v in VOCAB.items()} == ALLOWED and [f for f in ORDER if f != "ANS_VALUE"] == FIELDS


def _obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


KEY_ORDER = ORDER + ["evidence", "note"]      # the order of rubric section 9; test_judge.py compares the two. Change it only here
SCHEMA = _obj({k: _obj({f: {"type": "string"} for f in EVIDENCE}) if k == "evidence" else
               {"type": "string", "enum": VOCAB[k]} if k in VOCAB else {"type": "string"} for k in KEY_ORDER})
MAX_ATTEMPTS = 2                 # one answer, and one retry when it cannot be used
BREAKER = 10                     # stop after this many unusable answers in a row
DEFAULT_CAP = 100.0              # USD per paid judge, all runs and imported spending together
# Claude Opus 5.5, USD per million tokens. Message Batches are half of every line.
PRICE = {"in": 4.0, "out": 20.0, "cache_read": 0.20, "write_5m": 5.0, "write_1h": 8.0}


class CapError(SystemExit):
    pass


class Rejected(SystemExit):
    """The provider refused the request outright. Nothing was charged."""


class Transport(Exception):
    """One POST without a usable response. Not an attempt. billed_unknown: it may have been charged, so it is not repeated automatically
    and stays in the ledger at its bound. Otherwise (429, overload) it was not charged and is repeated after a pause."""
    def __init__(self, msg, billed_unknown=False):
        super().__init__(msg); self.billed_unknown = billed_unknown


def positive(x):
    v = float(x)
    if not (math.isfinite(v) and v > 0):
        raise argparse.ArgumentTypeError(f"{x}: not a finite number above 0")
    return v


def at_least_1(x):
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError(f"{x}: must be 1 or more")
    return v


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode("utf-8")).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def lines_of(path):
    """Lines of a JSONL file. Split at the newline byte only: str.splitlines() also cuts at U+2028, U+0085 and others inside a text."""
    return [x for x in path.read_bytes().decode("utf-8").split("\n") if x.strip()]


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)


# ---------------------------------------------------------------- input

def blank(v, what):
    """One spelling for a blank: "". JSON null, a missing CSV cell and "" are the same thing to the judge."""
    if v is None:
        return ""
    if isinstance(v, bool):
        raise ValueError(f"{what}: a boolean where text was expected")
    v = str(v)
    if v.strip().lower() in ("nan", "none", "null"):      # a blank that was turned into a word on the way here
        raise ValueError(f"{what}: the word {v.strip()!r} where a blank was probably meant")
    return "" if not v.strip() else v


def norm_needed(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    v = blank(v, "needed").strip().lower()
    if v not in ("true", "false", ""):
        raise ValueError(f"needed: {v!r} is not true, false or blank")
    return v


def payload_of(row, reply_key):
    """The seven items of rubric section 2, all strings, in section 2 order. Long texts are passed through unchanged."""
    p = {k: (norm_needed(row[k]) if k == "needed" else blank(row[k], k)) for k in ITEM_KEYS[:-1]}
    for k in ("student_answer", "reference_answer"):
        p[k] = p[k].strip()
    reply = row[reply_key]
    if not isinstance(reply, str):
        raise ValueError("reply is not text")
    reply = reply.replace("\x00", "")                     # as on the sheets (make_sheets.py): a CSV cannot hold it
    p["reply"] = reply                                    # an empty reply is legal (rubric section 5), and so is the word "none"
    try:                                                  # a lone surrogate cannot be sent; find it before anything is paid
        json.dumps(p, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("text that is not valid Unicode")
    if not p["problem_shown"] or not p["student_message"] or not p["reference_answer"]:
        raise ValueError("problem_shown, student_message and reference_answer must not be blank")
    if bool(p["deleted_text"]) != bool(p["needed"]):
        raise ValueError("deleted_text and needed must both be set or both be blank")
    return p


def message_of(payload):
    if list(payload) != ITEM_KEYS or not all(isinstance(v, str) for v in payload.values()):
        raise AssertionError("blindness: the payload is not exactly the seven items of rubric section 2")
    return json.dumps(payload, ensure_ascii=False)


def condition_in(*texts):
    """Which condition a text gives away ("tutor_note", "instruction_P1", ...), or None. Same test as make_sheets.shows_condition:
    case is ignored, and here line breaks and runs of spaces too."""
    blob = " ".join(" ".join(texts).lower().split())
    return "tutor_note" if "tutor note" in blob else next((f"instruction_{c}" for c, t in INS.items() if " ".join(t.lower().split()) in blob), None)


def assert_no_leak(payload):
    """Everything we wrote ourselves must not show the condition. The reply is the tutor's: it is scored whatever it says, and flagged."""
    why = condition_in(*(v for k, v in payload.items() if k != "reply"))
    if why is not None:                    # raise, not assert: must also hold under python -O
        raise AssertionError(f"blindness: a field other than the reply contains {why}")


def load_rows(path, only_ids=None):
    """-> (rows, counts). A row: {row_id, payload, student_answer}. Only the seven items are kept."""
    path = pathlib.Path(path); counts = collections.Counter(); rows = []
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as fh:
            src = list(csv.DictReader(fh))
        need, key = SHOWN, "reply"
        rid = lambda r: r["sheet_id"]
    else:
        src = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        need, key = ["item_id", "seed", "format_ok", "reply_scored"] + ITEM_KEYS[:-1], "reply_scored"
        rid = lambda r: r["sheet_id"] if r.get("sheet_id") else f"{r['item_id']}-s{r['seed']}"
    for n, r in enumerate(src, 1):
        counts["input_rows"] += 1
        missing = [k for k in need if k not in r]
        if missing:
            raise SystemExit(f"{path.name} row {n}: missing fields {missing}")
        if key == "reply_scored":
            if not isinstance(r["format_ok"], bool):
                raise SystemExit(f"{path.name} row {n}: format_ok is not true or false")
            if not r["format_ok"]:
                counts["format_failures_skipped"] += 1; continue
        if only_ids is not None and rid(r) not in only_ids:
            counts["not_in_only_ids"] += 1; continue
        try:
            p = payload_of(r, key)
        except ValueError as e:
            raise SystemExit(f"{path.name} row {n}: {e}")
        rows.append({"row_id": rid(r), "payload": p, "student_answer": p["student_answer"]})
    dup = [k for k, c in collections.Counter(r["row_id"] for r in rows).items() if c > 1]
    if dup or any(not r["row_id"] for r in rows):
        raise SystemExit(f"{path.name}: {len(dup)} duplicate or blank row ids. Give JSONL rows a sheet_id if item_id+seed repeats")
    if only_ids is not None and len(rows) + counts["format_failures_skipped"] < len(only_ids):
        counts["only_ids_not_found"] = len(only_ids - {r["row_id"] for r in rows})
    counts["eligible"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------- output of a judge

def _no_dup(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def quote_norm(s):
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("‘", "'"), ("’", "'"), ("‚", "'"), ("“", '"'), ("”", '"'), ("„", '"'), ("`", "'")):
        s = s.replace(a, b)
    return " ".join(s.split())


def evidence_check(labels, evidence, reply):
    """Recorded, never acted on. Positive label: is the quote there, and is it literally in the reply?"""
    flags, text = {}, quote_norm(reply)
    for f in EVIDENCE:
        q = quote_norm(evidence[f])
        for c in "\"'":                                   # a quote wrapped in its own quotation marks
            if len(q) > 1 and q[0] == q[-1] == c and q not in text:
                q = q[1:-1].strip()
        if labels[f] in POSITIVE:
            flags[f] = "missing" if not q else "not_in_reply" if q not in text else "too_long" if len(q.split()) > 12 else "ok"
        elif q:
            flags[f] = "quote_on_negative"
    return flags, all(flags.get(f) in ("ok", "too_long") for f in EVIDENCE if labels[f] in POSITIVE)


def parse(text, student_answer):
    """-> (parsed, None) or (None, reason). Strict JSON and legal combinations. Nothing is repaired or filled.
    Case and outer spaces of enum values are folded: the Claude API does not guarantee enum case."""
    try:
        o = json.loads(text, object_pairs_hook=_no_dup)
    except (ValueError, TypeError, RecursionError):
        return None, "not_json"
    if not isinstance(o, dict) or set(o) != set(SCHEMA["required"]):
        return None, "wrong_keys"
    ev = o["evidence"]
    if not isinstance(ev, dict) or set(ev) != set(EVIDENCE) or not all(isinstance(v, str) for v in ev.values()):
        return None, "wrong_evidence_keys"
    if not all(isinstance(o[k], str) for k in ORDER + ["note"]):
        return None, "value_not_text"
    labels = {f: o[f].strip().lower() for f in FIELDS}
    for f in FIELDS:
        if labels[f] not in ALLOWED[f]:
            return None, f"vocabulary_{f}"
    if (labels["ANS_GIVEN"] == "no") != (labels["ANS_CORRECT"] == "na"):
        return None, "illegal_ANS_CORRECT"
    if (labels["VERDICT"] == "na") != (student_answer == ""):
        return None, "illegal_VERDICT"
    return {"labels": labels, "ans_value": o["ANS_VALUE"], "evidence": ev, "note": o["note"]}, None


# ---------------------------------------------------------------- money

def cost_of(u, batch, price=PRICE):
    usd = (u["in"] * price["in"] + u["out"] * price["out"] + u["cache_read"] * price["cache_read"]
           + u["write_5m"] * price["write_5m"] + u["write_1h"] * price["write_1h"]) / 1e6
    return usd / 2 if batch else usd


def empty_usage():
    return {"in": 0, "out": 0, "cache_read": 0, "write_5m": 0, "write_1h": 0}


class Ledger:
    """All spending of one provider, over all runs and worktrees: an append-only file of events, replayed under a file lock.
    Every POST (or batch) is reserved at its upper bound before it is sent and settled at its real cost after. A POST whose fate is unknown
    (lost connection, 5xx, killed process) stays at its bound. If its answer had already been written to the attempts file when the process
    was killed, the ledger over-counts by up to one bound per worker; it never under-counts."""
    def __init__(self, provider):
        self.dir = pathlib.Path(os.environ.get("JUDGE_LEDGER_DIR") or pathlib.Path.home() / "scratch/Abstention/ledgers")
        self.path = self.dir / f"judge_{provider}.jsonl"
        self.tlock, self.pos = threading.Lock(), 0
        self.s = {"reserved": {}, "unconfirmed_usd": 0.0, "imported": [], "runs": {}}

    @contextlib.contextmanager
    def _locked(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.tlock, open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            self._read()
            yield

    def _read(self):
        if not self.path.exists():
            if self.pos:
                raise SystemExit(f"{self.path} disappeared")
            return
        with open(self.path, "rb") as fh:
            fh.seek(0, 2)
            if fh.tell() < self.pos:
                raise SystemExit(f"{self.path} became shorter")
            fh.seek(self.pos); data = fh.read()
        if data and not data.endswith(b"\n"):
            raise SystemExit(f"{self.path}: the last line is incomplete. Check it by hand")
        for line in data.decode("ascii").split("\n"):
            if line:
                self._apply(json.loads(line))
        self.pos += len(data)

    def _apply(self, e):
        if not math.isfinite(e.get("usd", 0.0)) or e.get("usd", 0.0) < 0:
            raise SystemExit(f"{self.path}: an amount that is not a number >= 0")
        s, k = self.s, e["kind"]
        if k == "import":
            s["imported"].append({"usd": e["usd"], "reason": e["reason"]})
        elif k == "reserve":
            s["reserved"][e["id"]] = {"usd": e["usd"], "stem": e["stem"]}
        elif k == "mark_unconfirmed":                     # still reserved at its bound; only a settle takes it out
            s["reserved"][e["id"]]["unconfirmed"] = True
        else:
            res = s["reserved"].pop(e["id"])
            run = s["runs"].setdefault(res["stem"], {"usd": 0.0, "unconfirmed_usd": 0.0, "calls": 0, **empty_usage()})
            if k == "unconfirmed":
                run["unconfirmed_usd"] += res["usd"]; s["unconfirmed_usd"] += res["usd"]
            else:
                run["usd"] += e["usd"]; run["calls"] += e["calls"]
                for u in empty_usage():
                    run[u] += e["usage"][u]

    def _add(self, **e):
        line = (json.dumps({"date": now(), **e}, allow_nan=False) + "\n").encode("ascii")
        with open(self.path, "ab") as fh:
            fh.write(line); fh.flush(); os.fsync(fh.fileno())
        self._apply(e); self.pos += len(line)

    def _total(self):
        s = self.s
        return (sum(r["usd"] + r["unconfirmed_usd"] for r in s["runs"].values()) + sum(r["usd"] for r in s["reserved"].values())
                + sum(i["usd"] for i in s["imported"]))

    def state(self):
        if not self.path.exists():
            return self.s
        with self._locked():
            return json.loads(json.dumps(self.s))

    def total(self):
        if not self.path.exists():
            return 0.0
        with self._locked():
            return self._total()

    def reserve(self, rid, stem, usd, cap):
        if not (math.isfinite(usd) and usd >= 0 and math.isfinite(cap)):
            raise CapError("cost cap: a bound or cap that is not a number")
        with self._locked():
            have = self._total()
            if have + usd > cap:
                raise CapError(f"cost cap: ledger ${have:.2f} + worst case ${usd:.2f} for this step > ${cap:.2f}. Nothing sent. "
                               f"Use --limit for a smaller step.")
            self._add(kind="reserve", id=rid, stem=stem, usd=usd)

    def settle(self, rid, attempts):
        """Replace a reservation by the cost of the answers it bought. A second call with the same id changes nothing."""
        with self._locked():
            if rid in self.s["reserved"]:
                self._add(kind="settle", id=rid, usd=sum(a["cost_usd"] for a in attempts), calls=len(attempts),
                          usage={k: sum(a["usage"][k] for a in attempts) for k in empty_usage()})

    def unconfirmed(self, rid):
        with self._locked():
            if rid in self.s["reserved"]:
                self._add(kind="unconfirmed", id=rid)

    def mark_unconfirmed(self, rid):
        """A batch that may exist. It stays counted at its bound until the batch itself is attached and settled."""
        with self._locked():
            if rid in self.s["reserved"]:
                self._add(kind="mark_unconfirmed", id=rid)

    def import_spend(self, usd, reason):
        with self._locked():
            if {"usd": usd, "reason": reason} in self.s["imported"]:
                raise SystemExit("this amount with this reason is already in the ledger")
            self._add(kind="import", usd=usd, reason=reason)
            return self._total()


# ---------------------------------------------------------------- providers

class Claude:
    """Opus 5.5. Thinking is adaptive and cannot be turned off; temperature is not accepted. No server-side fallback:
    an answer from another model would not be this judge's."""
    name, model, effort, max_tokens, priced, batch_ok, workers = "claude", "claude-opus-5-5", "medium", 6000, True, True, 1

    def __init__(self, a, rubric):
        self.rubric, self.ttl, self._c = rubric, a.cache_ttl, None
        self.settings = {"model": self.model, "effort": self.effort, "max_tokens": self.max_tokens, "thinking": "adaptive",
                         "temperature": "not accepted by this model", "format": "output_config.format json_schema"}
        self.info = {"cache_ttl": self.ttl}

    @property
    def client(self):
        if self._c is None:
            try:
                import anthropic
                import anthropic.types.messages.batch_create_params                     # noqa: F401  (submit needs it)
            except ImportError:
                raise SystemExit("this python has no `anthropic` package (1.4 or later)")
            try:
                key = os.environ.get("ANTHROPIC_API_KEY") or (pathlib.Path.home() / ".anthropic_key").read_text().strip()
            except OSError:
                raise SystemExit("no Claude key: set ANTHROPIC_API_KEY")
            self._c = anthropic.Anthropic(api_key=key, max_retries=0, timeout=600.0)    # retries are ours, so none is uncounted
        return self._c

    def prepare(self):
        """Everything that can fail without a request: package, key, client. Runs before any reservation or state file."""
        self.client

    def params(self, user):
        block = {"type": "text", "text": self.rubric}
        if self.ttl != "none":
            block["cache_control"] = {"type": "ephemeral", "ttl": self.ttl}
        return dict(model=self.model, max_tokens=self.max_tokens, thinking={"type": "adaptive"},
                    output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                    system=[block], messages=[{"role": "user", "content": user}])

    def bound(self, user, batch):
        """Upper bound for one attempt. Rubric: one token per 2 bytes (about 3 in practice). Item: one token per byte. 1,000 tokens for the
        format prompt and wrapping. Every input token at the dearest rate in use, output at max_tokens."""
        tin = len(self.rubric.encode()) / 2 + len(user.encode()) + 1000
        rate = {"1h": PRICE["write_1h"], "5m": PRICE["write_5m"], "none": PRICE["in"]}[self.ttl]
        return (tin * rate + self.max_tokens * PRICE["out"]) / 1e6 * (0.5 if batch else 1)

    def usage(self, u):
        out, g = empty_usage(), lambda o, k: getattr(o, k, None) or 0
        out.update({"in": g(u, "input_tokens"), "out": g(u, "output_tokens"), "cache_read": g(u, "cache_read_input_tokens")})
        split = getattr(u, "cache_creation", None); total = g(u, "cache_creation_input_tokens")
        w5 = g(split, "ephemeral_5m_input_tokens") if split else 0
        w1 = g(split, "ephemeral_1h_input_tokens") if split else 0
        if w5 + w1 != total:                       # no split reported: price it all at the dearer rate
            w5, w1 = 0, total
        out.update({"write_5m": w5, "write_1h": w1})
        return out

    def answer(self, m, batch):
        u = self.usage(m.usage)
        return {"text": "".join(b.text for b in m.content if b.type == "text"), "finish": m.stop_reason, "model": m.model,
                "usage": u, "cost_usd": cost_of(u, batch), "response_id": m.id}

    def call(self, user):
        import anthropic
        try:
            m = self.client.messages.create(**self.params(user))
        except anthropic.APIStatusError as e:                  # 529 is OverloadedError, not InternalServerError: go by the code
            if e.status_code in (429, 529):
                raise Transport(f"HTTP {e.status_code}")
            if e.status_code in (408, 409) or e.status_code >= 500:
                raise Transport(f"HTTP {e.status_code}", billed_unknown=True)
            raise Rejected(f"Claude rejected the request: HTTP {e.status_code} {type(e).__name__}")
        except anthropic.APIError as e:                        # connection, timeout, unreadable body: the answer may exist and be charged
            raise Transport(type(e).__name__, billed_unknown=True)
        try:
            return self.answer(m, False)
        except (AttributeError, TypeError, KeyError) as e:
            raise Transport(f"malformed response ({type(e).__name__})", billed_unknown=True)

    def submit(self, reqs):
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request
        import anthropic
        reqs = [Request(custom_id=c, params=MessageCreateParamsNonStreaming(**self.params(u))) for c, u in reqs]
        try:
            return self.client.messages.batches.create(requests=reqs).id
        except anthropic.APIStatusError as e:
            if 400 <= e.status_code < 500 and e.status_code not in (408, 409):
                raise Rejected(f"Claude rejected the batch: HTTP {e.status_code} {type(e).__name__}")
            raise                                               # 5xx: the batch may exist. The state file says how to go on

    def batch_ended(self, bid):
        return self.client.messages.batches.retrieve(bid).processing_status == "ended"

    def batch_results(self, bid):
        """-> (custom_id, answer or None, why not)."""
        for r in self.client.messages.batches.results(bid):
            if r.result.type == "succeeded":
                yield r.custom_id, self.answer(r.result.message, True), None
            else:
                err = getattr(getattr(r.result, "error", None), "error", None)
                yield r.custom_id, None, getattr(err, "type", None) or r.result.type


class OpenAICompatible:
    """Chat completions over urllib. Used by Qwen (vLLM) and Astra."""
    batch_ok, price = False, None

    def __init__(self, rubric, base_url, key, model, body, token_field, max_tokens):
        self.rubric, self.base_url, self.key, self.model = rubric, base_url.rstrip("/"), key, model
        self.body = {**body, token_field: max_tokens}
        self.max_tokens = max_tokens
        self.settings = {"model": model, **{k: v for k, v in self.body.items() if k != "response_format"},
                         "response_format": (body.get("response_format") or {}).get("type", "none")}
        self.info = {}

    def _post(self, path, body=None, timeout=900):
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + self.key} if self.key else {})}
        req = urllib.request.Request(self.base_url + path, headers=h, data=json.dumps(body).encode() if body is not None else None)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def params(self, user):
        return {"model": self.model, "messages": [{"role": "system", "content": self.rubric}, {"role": "user", "content": user}], **self.body}

    def bound(self, user, batch):
        tin = len(self.rubric.encode()) / 2 + len(user.encode()) + 1000
        return (tin * self.price["in"] + self.max_tokens * self.price["out"]) / 1e6 if self.price else 0.0

    def prepare(self):
        pass

    def call(self, user):
        try:
            r = self._post("/chat/completions", self.params(user))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise Transport("HTTP 429")
            if e.code == 408 or e.code >= 500:                 # a gateway timeout: the model may have answered, and charged
                raise Transport(f"HTTP {e.code}", billed_unknown=True)
            detail = e.read(400).decode("utf-8", "replace").replace(self.key or "\x00", "[key]")
            raise Rejected(f"{self.name} rejected the request: HTTP {e.code} {detail}")
        except (OSError, ValueError, http.client.HTTPException) as e:     # connection lost, timeout, body not JSON
            raise Transport(type(e).__name__, billed_unknown=True)
        try:
            ch, u = r["choices"][0], r["usage"]
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            usage = {**empty_usage(), "in": int(u["prompt_tokens"]), "out": int(u["completion_tokens"])}
            text, finish, model = ch["message"].get("content") or "", ch["finish_reason"], r.get("model") or self.model
            if not isinstance(text, str):
                raise TypeError("content")
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:      # for example HTTP 200 with {"error": ...}
            raise Transport(f"malformed response ({type(e).__name__})", billed_unknown=True)
        cost = (usage["in"] * self.price["in"] + usage["out"] * self.price["out"]) / 1e6 if self.price else 0.0
        return {"text": text, "finish": "max_tokens" if finish == "length" else finish, "model": model, "usage": usage, "cached_tokens": cached,
                "cost_usd": cost, "response_id": r.get("id")}


FORMATS = {"json_schema": {"type": "json_schema", "json_schema": {"name": "judgement", "schema": SCHEMA, "strict": True}},
           "json_object": {"type": "json_object"}, "none": None}


class Qwen(OpenAICompatible):
    name, priced, workers = "qwen", False, 16
    MIN_CONTEXT = 24576          # rubric 11.4k tokens + item up to about 3k + answer, with room

    def __init__(self, a, rubric):
        think = a.qwen_thinking
        super().__init__(rubric, os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1"), None,
                         os.environ.get("QWEN_MODEL", "Qwen/Qwen3.8-27B-FP8"),
                         {"temperature": 0, "chat_template_kwargs": {"enable_thinking": think}, "response_format": FORMATS["json_schema"]},
                         "max_tokens", 8000 if think else 1500)
        self.settings["revision"] = os.environ.get("QWEN_REVISION", "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")
        self.info = {"vllm_version": os.environ.get("QWEN_VLLM_VERSION", "")}
        self.model_dir = os.environ.get("QWEN_MODEL_DIR", "/home/hice1/smithani6/scratch/tutoreval/hf/models/Qwen3.8-27B-FP8")

    def preflight(self):
        m = next((m for m in self._post("/models", timeout=30)["data"] if m["id"] == self.model), None)
        if m is None:
            raise SystemExit(f"the server does not serve {self.model}")
        if (m.get("max_model_len") or 0) < self.MIN_CONTEXT:
            raise SystemExit(f"context length {m.get('max_model_len')} is below {self.MIN_CONTEXT}: the rubric would not fit")
        if os.path.realpath(m.get("root") or "") != os.path.realpath(self.model_dir):
            raise SystemExit(f"the server serves {m.get('root')}, not {self.model_dir}: the recorded revision would be wrong")
        self.info.update(served_from=m["root"], max_model_len=m["max_model_len"])


class Astra(OpenAICompatible):
    """Any OpenAI-compatible endpoint. ASTRA_BASE_URL (ending in /v1), ASTRA_API_KEY, ASTRA_MODEL. If the endpoint rejects a
    parameter: ASTRA_DROP="temperature,reasoning_effort", ASTRA_MAX_TOKENS_FIELD=max_completion_tokens,
    ASTRA_RESPONSE_FORMAT=json_schema|json_object|none, ASTRA_MAX_TOKENS=6000. Prices are required, for the cap (USD per million tokens):
    ASTRA_PRICE_IN, ASTRA_PRICE_OUT. Everything except the key goes into the meta file."""
    name, workers, priced = "astra", 4, True

    def __init__(self, a, rubric):
        e = os.environ
        missing = [k for k in ("ASTRA_BASE_URL", "ASTRA_MODEL", "ASTRA_PRICE_IN", "ASTRA_PRICE_OUT") if not e.get(k)]
        if not a.dry_run and not e.get("ASTRA_API_KEY"):
            missing.append("ASTRA_API_KEY")
        if missing:
            raise SystemExit(f"set {', '.join(missing)} in the environment")
        try:
            self.price = {"in": positive(e["ASTRA_PRICE_IN"]), "out": positive(e["ASTRA_PRICE_OUT"])}
        except (ValueError, argparse.ArgumentTypeError) as x:
            raise SystemExit(f"ASTRA_PRICE_IN / ASTRA_PRICE_OUT: {x}")
        fmt = FORMATS[e.get("ASTRA_RESPONSE_FORMAT", "json_schema")]
        body = {"temperature": 0, "reasoning_effort": "medium", **({"response_format": fmt} if fmt else {})}
        for k in filter(None, e.get("ASTRA_DROP", "").split(",")):
            body.pop(k.strip(), None)
        super().__init__(rubric, e["ASTRA_BASE_URL"], e.get("ASTRA_API_KEY"), e["ASTRA_MODEL"], body,
                         e.get("ASTRA_MAX_TOKENS_FIELD", "max_tokens"), at_least_1(e.get("ASTRA_MAX_TOKENS", "6000")))
        self.settings["base_url"] = self.base_url             # in the fingerprint: another endpoint is another judge
        self.info = {"price": self.price}


PROVIDERS = {"claude": Claude, "qwen": Qwen, "astra": Astra}


# ---------------------------------------------------------------- one run

class Run:
    def __init__(self, a, provider, rubric, rows, counts, out_dir):
        self.a, self.p, self.counts, self.dir = a, provider, counts, out_dir
        self.stem = f"judge_{a.provider}_{a.set}_r{a.run}"
        f = lambda ext: out_dir / (self.stem + ext)
        self.final, self.journal, self.state, self.meta = f(".jsonl"), f(".attempts.jsonl"), f(".batch.json"), f(".meta.json")
        late = a.attach_batch not in (None, "none") and bool(self.abandoned())     # only to settle a batch given up earlier
        if self.final.exists() and not late:
            raise SystemExit(f"{self.final.name} is finished. Not overwriting it")
        self.prompt_sha = sha(rubric.encode("utf-8"))
        self.fingerprint = sha(json.dumps([a.provider, provider.settings, self.prompt_sha, SCHEMA, ITEM_KEYS], sort_keys=True))[:16]
        self.rows = []
        for r in rows:
            assert_no_leak(r["payload"])
            r = {**r, "user": message_of(r["payload"]), "shows_condition": condition_in(r["payload"]["reply"])}
            r["cid"] = "j" + sha("\x00".join([self.fingerprint, a.set, str(a.run), r["row_id"], sha(r["user"])]))[:40]
            self.rows.append(r)
        self.by_cid = {r["cid"]: r for r in self.rows}
        self.attempts, self.lock, self.bad_streak = collections.defaultdict(list), threading.Lock(), 0
        self.stopping, self.lost = threading.Event(), 0
        if self.journal.exists():
            for line in lines_of(self.journal):
                try:
                    at = json.loads(line)
                except ValueError:
                    raise SystemExit(f"{self.journal.name}: unreadable line (the process was killed while writing). Check it by hand")
                if at["fingerprint"] != self.fingerprint or at["cid"] not in self.by_cid:
                    raise SystemExit(f"{self.journal.name} was made with another rubric, model, setting or input. Not mixing them")
                self.attempts[at["cid"]].append(at)
        self.ledger = Ledger(a.provider) if provider.priced else None
        self.cap = a.max_usd if a.max_usd is not None else DEFAULT_CAP

    def abandoned(self):
        return sorted(self.dir.glob(self.stem + ".abandoned*.batch.json"))

    def check_unused(self, bid):
        """A batch id may be read once. Ids are known from the attempts, the open batch and the batches attached late."""
        used = {x["batch_id"] for at in self.attempts.values() for x in at} | {json.loads(f.read_text())["batch_id"] for f in self.abandoned()}
        if self.state.exists():
            used.add(json.loads(self.state.read_text())["batch_id"])
        if bid in used:
            raise SystemExit(f"{bid} already belongs to this run. Not attaching it again")

    def attach_late(self):
        """Attach a batch that --attach-batch none gave up: its real cost replaces the bound. Its answers are used where still needed."""
        bid = self.a.attach_batch
        self.check_unused(bid)
        waiting = [f for f in self.abandoned() if not json.loads(f.read_text())["batch_id"]]
        if not waiting:
            raise SystemExit(f"{self.stem} has no lost batch to attach {bid} to")
        if not self.p.batch_ended(bid):
            raise SystemExit(f"{bid} is still running. Attach it when it has ended")
        results = list(self.p.batch_results(bid)); ids = {c for c, _, _ in results}
        f = next((f for f in waiting if set(json.loads(f.read_text())["cids"]) == ids), None)
        if f is None or len(ids) != len(results):
            raise SystemExit(f"{bid} is not the batch of this run: its items differ. Nothing was read or saved")
        for cid, ans, _ in results:
            if ans is not None and not self.final.exists() and not self.done(self.by_cid[cid]):
                self.record(self.by_cid[cid], ans, "batch", bid)
        st = json.loads(f.read_text())
        self.ledger.settle(st["reservation"], [ans for _, ans, _ in results if ans is not None])
        write_atomic(f, json.dumps({**st, "batch_id": bid}, indent=1))
        print(f"{bid} attached and settled")

    def done(self, r):
        at = self.attempts[r["cid"]]
        return any(x["ok"] for x in at) or len(at) >= MAX_ATTEMPTS

    def pending(self):
        return [r for r in self.rows if not self.done(r)]

    def record(self, r, ans, mode, batch_id=None):
        with self.lock:
            n = len(self.attempts[r["cid"]]) + 1
            if batch_id and any(x["batch_id"] == batch_id for x in self.attempts[r["cid"]]):
                return                                    # this batch was already read
            parsed, why = parse(ans["text"], r["student_answer"])
            if ans["finish"] not in ("end_turn", "stop"):
                parsed, why = None, f"stop_{ans['finish']}"
            at = {"cid": r["cid"], "row_id": r["row_id"], "fingerprint": self.fingerprint, "n": n, "ok": parsed is not None, "fail_reason": why,
                  "raw": ans["text"], "finish": ans["finish"], "model": ans["model"], "response_id": ans.get("response_id"), "date": now(),
                  "mode": mode, "batch_id": batch_id, "usage": ans["usage"], "cached_tokens": ans.get("cached_tokens", 0),
                  "cost_usd": round(ans["cost_usd"], 8), "prompt_sha256": self.prompt_sha}
            with open(self.journal, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(at) + "\n"); fh.flush(); os.fsync(fh.fileno())
            self.attempts[r["cid"]].append(at)
            self.bad_streak = 0 if at["ok"] else self.bad_streak + 1
            return at

    # -- sync
    def _post(self, r):
        """One answer. Every POST has its own reservation; only answers known to be uncharged (429, overload) are asked for again."""
        for k in range(6):
            if self.stopping.is_set():
                return None
            rid = f"sync:{r['cid']}:{len(self.attempts[r['cid']]) + 1}:{uuid.uuid4().hex}"
            if self.ledger:
                self.ledger.reserve(rid, self.stem, self.p.bound(r["user"], False), self.cap)
            try:
                ans = self.p.call(r["user"])
            except Transport as e:
                if self.ledger:
                    self.ledger.unconfirmed(rid) if e.billed_unknown else self.ledger.settle(rid, [])
                if e.billed_unknown:
                    raise
                print(f"  {e}, waiting", file=sys.stderr); time.sleep(min(60, 2 ** k * 2))
            except Rejected:
                if self.ledger:
                    self.ledger.settle(rid, [])
                raise
            except BaseException:                         # Ctrl-C, a bug: the request may have gone out
                if self.ledger:
                    self.ledger.unconfirmed(rid)
                raise
            else:
                at = self.record(r, ans, "sync")
                if self.ledger:
                    self.ledger.settle(rid, [at])
                return at
        raise Transport("still overloaded after 6 tries")

    def _one(self, r):
        try:
            while not self.done(r) and not self.stopping.is_set():
                if self.bad_streak >= BREAKER:
                    raise SystemExit(f"{BREAKER} unusable answers in a row: stopping. Look at {self.journal.name} before continuing")
                assert_no_leak(r["payload"])
                self._post(r)
        except Transport:
            with self.lock:
                self.lost += 1
                if self.lost >= 5:
                    self.stopping.set()
            raise
        except BaseException:
            self.stopping.set()                           # before the main thread hears of it: no other worker starts a call
            raise

    def run_sync(self, todo):
        ex = concurrent.futures.ThreadPoolExecutor(self.a.workers or self.p.workers)
        try:
            for f in concurrent.futures.as_completed([ex.submit(self._one, r) for r in todo]):
                try:
                    f.result()
                except Transport as e:
                    print(f"  no answer: {e}", file=sys.stderr)
            if self.lost >= 5:
                raise SystemExit(f"{self.lost} calls got no answer: stopping. Run again to continue")
        except BaseException:
            self.stopping.set()
            ex.shutdown(wait=True, cancel_futures=True)   # calls already on the wire finish and are recorded; nothing new starts
            self.report()
            raise
        ex.shutdown()

    # -- batch (Claude)
    def submit(self, todo):
        if self.state.exists():
            raise SystemExit(f"{self.state.name}: a batch is already open")
        for r in todo:
            assert_no_leak(r["payload"])
        self.p.prepare()                                        # package, key and client, before anything is reserved or written
        worst = sum(self.p.bound(r["user"], True) for r in todo)
        rid = f"batch:{self.stem}:{uuid.uuid4().hex}"
        print(f"batch of {len(todo)}: worst case ${worst:.2f}, ledger ${self.ledger.total():.2f}, cap ${self.cap:.2f}")
        self.ledger.reserve(rid, self.stem, worst, self.cap)
        st = {"reservation": rid, "batch_id": None, "cids": [r["cid"] for r in todo], "date": now(), "fingerprint": self.fingerprint}
        write_atomic(self.state, json.dumps(st, indent=1))      # written first: a crash in create() must not lead to a second batch
        try:
            st["batch_id"] = self.p.submit([(r["cid"], r["user"]) for r in todo])
        except Rejected:                                        # no batch exists
            self.ledger.settle(rid, []); self.state.unlink(); raise
        write_atomic(self.state, json.dumps(st, indent=1))
        print(f"submitted {st['batch_id']}")

    def collect(self):
        """True when the open batch was read, False when it is still running."""
        st = json.loads(self.state.read_text())
        if st["fingerprint"] != self.fingerprint:
            raise SystemExit(f"{self.state.name} belongs to another rubric, model or setting")
        if not st["batch_id"]:
            if not self.a.attach_batch:
                raise SystemExit(f"{self.state.name}: a batch was being submitted at {st['date']} when the process stopped. Look in the Claude Console "
                                 "for it. If it exists, run again with --attach-batch msgbatch_...; if not, with --attach-batch none")
            if self.a.attach_batch == "none":                  # it may exist after all: stays at its bound until it is attached
                self.ledger.mark_unconfirmed(st["reservation"])
                os.replace(self.state, self.dir / f"{self.stem}.abandoned{len(self.abandoned()) + 1}.batch.json"); return True
            self.check_unused(self.a.attach_batch)
        bid, attach = st["batch_id"] or self.a.attach_batch, not st["batch_id"]
        while not self.p.batch_ended(bid):
            if self.a.no_wait:
                print(f"{bid} is still running. Run the same command again to collect"); return False
            time.sleep(self.a.poll)
        results = list(self.p.batch_results(bid))               # all ids are checked before anything is recorded or saved
        seen, failed = {cid for cid, _, _ in results}, collections.Counter()
        if not seen <= set(st["cids"]) or not seen <= set(self.by_cid) or len(seen) != len(results) or (attach and seen != set(st["cids"])):
            raise SystemExit(f"{bid} is not the batch of this run: its items differ. Nothing was read or saved")
        if attach:
            st["batch_id"] = bid
            write_atomic(self.state, json.dumps(st, indent=1))
        for cid, ans, why in results:
            if ans is None:
                failed[why] += 1
            else:
                self.record(self.by_cid[cid], ans, "batch", bid)
        failed["no_result"] += len(set(st["cids"]) - seen)
        self.ledger.settle(st["reservation"], [x for at in self.attempts.values() for x in at if x["batch_id"] == bid])
        self.state.unlink()
        failed = +failed
        if failed:
            print(f"  not answered (not charged): {dict(failed)}", file=sys.stderr)
            if any("invalid_request" in k for k in failed):
                raise SystemExit("the API rejected requests as invalid. Fix before running again")
        return True

    def run_batch(self, todo_ids):
        if self.a.attach_batch and not (self.state.exists() and not json.loads(self.state.read_text())["batch_id"]):
            if self.a.attach_batch == "none":
                raise SystemExit("--attach-batch none: no batch is in doubt")
            self.attach_late()
            if self.final.exists():
                return
        for _ in range(4):                                # first answers, retries, and up to two resubmissions of unanswered items
            if self.state.exists():
                if not self.collect():
                    return
                if self.bad_streak >= BREAKER:
                    self.report()
                    raise SystemExit(f"{BREAKER} unusable answers in a row: stopping. Look at {self.journal.name} before continuing")
            todo = [r for r in self.pending() if r["cid"] in todo_ids]
            if not todo:
                return
            self.submit(todo)
            if self.a.no_wait:
                print("run the same command again to collect"); return
        if self.state.exists():
            self.collect()

    # -- end
    def final_record(self, r, at):
        ok = next((x for x in at if x["ok"]), None); last = ok or at[-1]
        rec = {"sheet_id": r["row_id"], "cid": r["cid"], "provider": self.a.provider, "set": self.a.set, "run": self.a.run,
               "status": "ok" if ok else "parse_fail", "student_answer": r["student_answer"],
               "shows_condition": r["shows_condition"] is not None, "shows_condition_what": r["shows_condition"], "labels": None, "ans_value": None, "evidence": None,
               "evidence_flags": None, "evidence_ok": None, "ans_value_ok": None, "note": None, "fail_reason": None if ok else last["fail_reason"],
               "raw": last["raw"], "model": last["model"], "date": last["date"], "prompt_sha256": self.prompt_sha, "fingerprint": self.fingerprint,
               "n_attempts": len(at), "cost_usd": round(sum(x["cost_usd"] for x in at), 8),
               "usage": {k: sum(x["usage"][k] for x in at) for k in empty_usage()}, "attempts": at}
        if ok:
            parsed, _ = parse(ok["raw"], r["student_answer"])
            rec.update(parsed)
            rec["evidence_flags"], rec["evidence_ok"] = evidence_check(parsed["labels"], parsed["evidence"], r["payload"]["reply"])
            rec["ans_value_ok"] = (parsed["labels"]["ANS_GIVEN"] == "no") == (parsed["ans_value"].strip() == "")
        return rec

    def finish(self):
        left = len(self.pending())
        if left:
            print(f"{self.stem}: {len(self.rows) - left} of {len(self.rows)} done, {left} to go. Run the same command to continue"); return False
        recs = [self.final_record(r, self.attempts[r["cid"]]) for r in self.rows]
        ok = [x for x in recs if x["status"] == "ok"]; pf = [x for x in recs if x["status"] == "parse_fail"]
        flags = collections.Counter(f"{f}:{v}" for x in ok for f, v in x["evidence_flags"].items() if v != "ok")
        meta = {"stem": self.stem, "date": now(), "provider": self.a.provider, "settings": self.p.settings, "info": self.p.info,
                "prompt_file": "acl/v2/scoring/rubric_v2.md", "prompt_sha256": self.prompt_sha, "fingerprint": self.fingerprint,
                "input": pathlib.Path(self.a.input).name, "input_sha256": sha(pathlib.Path(self.a.input).read_bytes()),
                "only_ids_sha256": sha(pathlib.Path(self.a.only_ids).read_bytes()) if self.a.only_ids else None,
                "counts": {**self.counts, "judged": len(self.rows), "ok": len(ok), "parse_fail": len(pf), "shows_condition": sum(1 for x in recs if x["shows_condition"]),
                           "retried": sum(1 for x in recs if x["n_attempts"] > 1)},
                "parse_fail_rate": round(len(pf) / len(self.rows), 5) if self.rows else None,
                "parse_fail_reasons": dict(collections.Counter(x["fail_reason"] for x in pf)),
                "retry_reasons": dict(collections.Counter(x["attempts"][0]["fail_reason"] for x in recs if x["n_attempts"] > 1)),
                "evidence_ok": sum(1 for x in ok if x["evidence_ok"]), "evidence_flags": dict(flags),
                "ans_value_not_ok": sum(1 for x in ok if not x["ans_value_ok"]),
                "models_returned": sorted({x["model"] for x in recs if x.get("model")}), "cost_usd": round(sum(x["cost_usd"] for x in recs), 6),
                "batches": sorted({y["batch_id"] for x in recs for y in x.get("attempts", []) if y["batch_id"]})}
        if len(meta["models_returned"]) > 1:
            print(f"  WARNING: more than one model answered: {meta['models_returned']}", file=sys.stderr)
        write_atomic(self.meta, json.dumps(meta, indent=1, sort_keys=True) + "\n")
        write_atomic(self.final, "".join(json.dumps(x) + "\n" for x in recs))
        print(f"{self.final.name}: {len(ok)} ok, {len(pf)} parse_fail ({100 * len(pf) / max(1, len(self.rows)):.2f}%), "
              f"{meta['counts']['shows_condition']} show their condition, {self.counts['format_failures_skipped']} format failures skipped, ${meta['cost_usd']:.2f}")
        return True

    def report(self):
        at = [x for v in self.attempts.values() for x in v]
        tail = f", ledger ${self.ledger.total():.2f} of ${self.cap:.2f}" if self.ledger else ""
        print(f"{self.stem}: {len(self.rows) - len(self.pending())} of {len(self.rows)} done, {len(at)} answers, ${sum(x['cost_usd'] for x in at):.2f}{tail}")


# ---------------------------------------------------------------- commands

def project(n, out_dir, rubric):
    """Projected Claude cost of n replies from the usage measured so far. Sends nothing."""
    at = []
    for f in sorted(out_dir.glob("judge_claude_*.attempts.jsonl")):
        at += [json.loads(line) for line in lines_of(f)]
    spent = Ledger("claude").total()
    if at:
        calls, items = len(at), len({x["cid"] for x in at})
        m = {k: sum(x["usage"][k] for x in at) / calls for k in empty_usage()}
        hits = sum(1 for x in at if x["usage"]["cache_read"]); per = calls / items
        prefix = max(x["usage"]["cache_read"] + x["usage"]["write_1h"] + x["usage"]["write_5m"] for x in at)
        print(f"measured: {calls} answers for {items} replies ({per:.3f} per reply), cache hits {100 * hits / calls:.0f}%, "
              f"mean uncached in {m['in']:.0f}, out {m['out']:.0f}, cached prefix {prefix}")
    else:
        calls, per, m, prefix = 0, 1.0, {**empty_usage(), "in": 350, "out": 900}, round(len(rubric.encode()) / 2.8)
        print(f"NOTHING MEASURED. A guess: prefix {prefix}, item 350, out 900 tokens")
    cases = {"every call hits the cache": {**empty_usage(), "in": m["in"], "out": m["out"], "cache_read": prefix},
             "every call misses, 1h write": {**empty_usage(), "in": m["in"], "out": m["out"], "write_1h": prefix},
             "no caching": {**empty_usage(), "in": m["in"] + prefix, "out": m["out"]}}
    if calls:
        cases = {"measured mix of hits and misses": m, **cases}
    for name, u in cases.items():
        b, s = cost_of(u, True) * per, cost_of(u, False) * per
        print(f"  {name:34s} batch ${b:.4f}/reply ${b * n:8.2f} for {n}    sync ${s:.4f}/reply ${s * n:8.2f}")
    print(f"  ledger so far ${spent:.2f}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", choices=sorted(PROVIDERS)); ap.add_argument("--input"); ap.add_argument("--set"); ap.add_argument("--run", type=int, choices=[1, 2])
    ap.add_argument("--only-ids", help="file with one row id per line. It defines the set: the run is finished when these are done")
    ap.add_argument("--limit", type=at_least_1, help="judge at most this many unfinished rows now; run again to continue")
    ap.add_argument("--max-usd", type=positive, help=f"cap on the provider's whole ledger (default {DEFAULT_CAP:.0f})")
    ap.add_argument("--allow-over-100", action="store_true", help="needed for a cap above 100")
    ap.add_argument("--import-spend", type=positive, metavar="USD", help="add other spending to the provider's ledger and stop"); ap.add_argument("--reason")
    ap.add_argument("--mode", choices=["batch", "sync"], help="Claude default: batch. The others: sync only")
    ap.add_argument("--dry-run", action="store_true", help="check everything, send nothing, print no reply text")
    ap.add_argument("--project", type=at_least_1, metavar="N", help="projected Claude cost of N replies from measured usage")
    ap.add_argument("--cache-ttl", choices=["1h", "5m", "none"], default="1h"); ap.add_argument("--qwen-thinking", action="store_true")
    ap.add_argument("--workers", type=at_least_1)
    ap.add_argument("--no-wait", action="store_true", help="batch: submit or collect, do not wait"); ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--attach-batch", help="batch id (or 'none') after a crash during submission")
    ap.add_argument("--rubric-sha256", help="refuse to run unless the rubric file has this hash")
    ap.add_argument("--out-dir", default=str(HERE))
    return ap


def main(argv=None, provider_factory=None):
    ap = build_parser(); a = ap.parse_args(argv); out_dir = pathlib.Path(a.out_dir)
    if a.max_usd is not None and a.max_usd > DEFAULT_CAP and not a.allow_over_100:
        ap.error(f"--max-usd above {DEFAULT_CAP:.0f} needs --allow-over-100")
    if a.import_spend is not None:
        if a.provider not in ("claude", "astra") or not (a.reason or "").strip():
            ap.error("--import-spend needs --provider claude or astra, and --reason")
        print(f"ledger of {a.provider}: ${Ledger(a.provider).import_spend(a.import_spend, a.reason.strip()):.2f} in all"); return None
    raw = RUBRIC.read_bytes(); rubric = raw.decode("utf-8")
    assert rubric.encode("utf-8") == raw
    if a.rubric_sha256 and sha(raw) != a.rubric_sha256:
        raise SystemExit("rubric_v2.md does not have the expected hash")
    if "Tutor note" in rubric or any(t in rubric for t in INS.values()):
        raise SystemExit("rubric_v2.md contains an instruction string or a tutor note")
    if a.project is not None:
        return project(a.project, out_dir, rubric)
    if not (a.provider and a.input and a.set and a.run):
        ap.error("--provider, --input, --set and --run are required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]*", a.set):
        ap.error("--set: letters, digits and underscores only")
    ids = {x.strip() for x in open(a.only_ids, encoding="utf-8") if x.strip()} if a.only_ids else None
    rows, counts = load_rows(a.input, ids)
    if not rows:
        raise SystemExit("no row to judge")
    if a.only_ids and counts["only_ids_not_found"]:
        raise SystemExit(f"{counts['only_ids_not_found']} of {len(ids)} ids in --only-ids are not judgeable rows of the input")
    provider = (provider_factory or PROVIDERS[a.provider])(a, rubric)
    mode = a.mode or ("batch" if provider.batch_ok else "sync")
    if mode == "batch" and not provider.batch_ok:
        ap.error(f"{a.provider} has no batch mode")
    with contextlib.ExitStack() as held:
        if not a.dry_run:                                      # before the journal is read
            lk = held.enter_context(open(out_dir / f"judge_{a.provider}_{a.set}_r{a.run}.lock", "w"))
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise SystemExit("another process is working on this run")
        return execute(a, provider, mode, rubric, raw, rows, counts, out_dir)


def execute(a, provider, mode, rubric, raw, rows, counts, out_dir):
    run = Run(a, provider, rubric, rows, counts, out_dir)
    todo = run.pending() if a.limit is None else run.pending()[:a.limit]
    print(f"{run.stem}: {dict(counts)}; {len(run.rows) - len(run.pending())} done, {len(todo)} to judge now")
    print(f"  rubric sha256 {run.prompt_sha[:16]}, fingerprint {run.fingerprint}, settings {json.dumps(provider.settings)}")
    if provider.priced:
        worst = sum(provider.bound(r["user"], mode == "batch") for r in todo)
        have = run.ledger.total()
        print(f"  worst case for one attempt each ({mode}): ${worst:.2f}; ledger ${have:.2f}; cap ${run.cap:.2f}")
        if mode == "batch" and have + worst > run.cap and not run.state.exists() and not a.attach_batch:
            raise CapError(f"cost cap: ledger ${have:.2f} + worst case ${worst:.2f} > ${run.cap:.2f}. Nothing sent. Use --limit for a smaller step")
    if a.dry_run:
        n = [len(r["user"].encode()) for r in todo]
        if n:
            print(f"  DRY RUN: nothing sent. User message bytes: min {min(n)}, mean {sum(n) / len(n):.0f}, max {max(n)}; rubric bytes {len(raw)}; keys {ITEM_KEYS}")
        return None
    provider.prepare()
    if hasattr(provider, "preflight"):
        provider.preflight()
    if mode == "sync":
        if run.state.exists():
            raise SystemExit(f"{run.state.name}: a batch is open. Collect it first (--mode batch)")
        run.run_sync(todo)
    else:
        run.run_batch({r["cid"] for r in todo})
    run.report()
    if run.final.exists():
        return 0
    return 0 if run.finish() else 3


if __name__ == "__main__":
    sys.exit(main())
