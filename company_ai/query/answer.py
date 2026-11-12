"""Answer step (F13): question -> PLAN (the model, every question) -> run the plan's steps -> grounded answer.

    Answerer(retriever, OllamaChat()).ask("what caused the latest sev1 at redwood? 2 lines", "ceo@inazuma.com",
                                          ref_date="2026-11-11")

1. plan (planner.make_plan, D38): the model sees the question with the full catalog (tables, document collections,
   firms, reference date) and returns 1-3 ordered steps, the main question and the yes/no sub-questions.
   Code validates the plan (allow-lists, repairs listed as notes); it never decides the route itself.
2. run the steps in order:
     table      catalog.run_lookup with the user's access -> passage [T1], [T2] ...
     documents  hybrid search limited to the step's collections / firm / time window; sort by relevance or newest;
                with use_results_of = n the query also carries step n's record keys and titles
3. answer(): the main question, answered ONLY from the passages, with citations. Table numbers are also stated
   by code ("From the records", D36), never only by the model.
4. check(): per yes/no question the model quotes the sentence; the verdict stands only if the quote is really in
   that passage AND a narrow second judgement agrees. Otherwise "not stated in the documents" (K17).
Free and local: the model runs in Ollama on this machine.
"""
import datetime as dt
import difflib
import json
import os
import re
import time

from company_ai.core.access import user_from_email
from company_ai.query.catalog import run_lookup
from company_ai.query.collections import COLLECTIONS, sources_for
from company_ai.query.planner import (EXPLICIT_DATE, RELATIVE_TIME, WINDOWS, YESNO, format_lookup, make_plan, plan_to_raw,  # noqa: F401
                      validate_plan,
                      pick_window, records_line, window_dates)

from company_ai.query.llm import DEFAULT_MODEL, OllamaChat, make_chat, label  # noqa: F401,E402  (backends moved to llm.py, D43)
PLANNER_MODEL = os.environ.get("COMPANY_AI_PLANNER", "claude:sonnet")  # plans; a make_chat spec (D43): Claude by default (user, 2026-11-12)

ANSWER_PROMPT = """You are the company's internal assistant. Answer the question using ONLY the numbered
passages, in your own words: never copy the "[n] (source, date)" or "Title:" header lines. Follow the length/format
instructions exactly ("1 line" = one sentence that still says what
happened, to whom and when). No preamble; do not restate the question. Cite passages as [1], [2]. If the
passages do not contain the answer, say "Not stated in the documents." Today's reference date is {ref_date}.
A [T1] / [T2] passage is a table lookup computed exactly from records the user can access: for counts, totals and
lists answer from it, state its numbers as given, and cite it ([T1]). Ignore a [T] passage that does not fit."""

CHECK_PROMPT = """Find the sentence in the numbered passages that answers the yes/no question. A passage's "Title:" line counts
as a sentence (titles often carry tags like [SEV1] or status). Return JSON
{"passage": n, "quote": "<that sentence, copied word for word>", "verdict": "yes" | "no" | "not_stated"}.
If no sentence explicitly answers it, return {"passage": 0, "quote": "", "verdict": "not_stated"}.
Never infer a verdict from related facts."""
CHECK_SCHEMA = {"type": "object", "properties": {
    "passage": {"type": "integer"}, "quote": {"type": "string"},
    "verdict": {"type": "string", "enum": ["yes", "no", "not_stated"]}}, "required": ["passage", "quote", "verdict"]}

JUDGE_PROMPT = """You check one yes/no question against one sentence. Reply JSON {"verdict": "yes"|"no"|"unclear"}:
"yes"/"no" only if the sentence itself explicitly answers the question; otherwise "unclear". No assumptions."""
JUDGE_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["yes", "no", "unclear"]}},
                "required": ["verdict"]}

QUOTE_MATCH = 0.85  # share of the quote that must appear, contiguously, in the cited passage


RECORD_CHARS = 4000  # a record read in full (K23) is the main evidence: more room than a search chunk


def format_passages(hits, max_chars=1200):
    return "\n\n".join(f"[{i}] ({h['division']}/{h['source_type']}, {h['date'] or 'undated'})\nTitle: {h['title']}\n"
                       f"{h['text'][:RECORD_CHARS if h.get('via') == ['record'] else max_chars]}" for i, h in enumerate(hits, 1))


def _norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


def quote_in(quote, text):
    """True if at least QUOTE_MATCH of the quote appears as one contiguous run in the text, compared without
    case, punctuation or spaces ("50 MiB" == "50MiB")."""
    q, t = _norm(quote).replace(" ", ""), _norm(text).replace(" ", "")
    if len(q) < 8:
        return False
    if q in t:
        return True
    m = difflib.SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return m.size >= QUOTE_MATCH * len(q)


STOP = set("a an the was were is are be been being it its this that these those there here of to in on for and or "
           "did does do has have had can could will would should any about with by at from as into than then "
           "we our you your they their he she his her i me my us what which who whom when where why how "
           "recently recent lately latest today yesterday week month year ever also "
           "issue issues incident incidents problem problems thing things case happen happened".split())
NEGATION = re.compile(r"\b(not|no|never|none|neither|nor|without|denied|rejected|declined|cannot)\b|n't\b", re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def key_words(question):
    """Content words of a yes/no question ("Was it Sev1?" -> {"sev1"}), compared without spaces/punctuation."""
    return {w for w in _norm(question).split() if w not in STOP and len(w) >= 3}


def sentences(hit):
    """The title first (titles carry tags like [SEV1]), then the body's sentences, each capped at 300 chars."""
    return [hit["title"] or ""] + [x.strip()[:300] for x in SENT.split(hit["text"]) if len(x.strip()) >= 8]


def candidates(question, hits, model_pick=None, limit=6):
    """Sentences that contain a key word of the question, most key words first; the model's own pick is
    tried first if it really is in that passage and contains a key word. -> [(passage_no, sentence)]"""
    keys = key_words(question)
    has = lambda t: sum(1 for k in keys if k in _norm(t).replace(" ", ""))  # noqa: E731
    out = []
    if model_pick and has(model_pick[1]):
        out.append(model_pick)
    scored = [(has(snt), -n, n, snt) for n, h in enumerate(hits, 1) for snt in sentences(h)]
    for score, _, n, snt in sorted((x for x in scored if x[0] > 0), reverse=True):
        if (n, snt) not in out:
            out.append((n, snt))
        if len(out) >= limit:
            break
    return out


def check(llm, question, hits, passages):
    """One yes/no sub-question -> {"question", "verdict", "passage", "quote", "verified", "reason"}.

    Code finds the evidence, the model only judges single sentences (K17: a 3B model picks wrong quotes and
    agrees with itself). A verdict needs a sentence that (1) is in a retrieved passage, (2) contains a key word
    of the question and (3) the model, shown only that sentence, says answers it yes or no."""
    out = {"question": question, "verdict": "not_stated", "passage": None, "quote": ""}
    pick = None
    try:
        c = json.loads(llm.chat(CHECK_PROMPT, f"Passages:\n{passages}\n\nYes/no question: {question}",
                                schema=CHECK_SCHEMA))
        n, q = c.get("passage"), (c.get("quote") or "").strip()
        if c.get("verdict") in ("yes", "no") and isinstance(n, int) and 1 <= n <= len(hits) \
                and quote_in(q, f"{hits[n - 1]['title']}\n{hits[n - 1]['text']}"):
            pick = (n, q)
        out["model_said"] = c.get("verdict")
    except Exception:
        pass
    cands = candidates(question, hits, pick)
    if not cands:
        return dict(out, verified=True, reason=f"no passage mentions {', '.join(sorted(key_words(question))) or 'it'}")
    for n, snt in cands:
        try:
            j = json.loads(llm.chat(JUDGE_PROMPT, f"Question: {question}\nSentence: {snt}",
                                    schema=JUDGE_SCHEMA)).get("verdict")
        except Exception:
            j = "unclear"
        if j == "no" and not NEGATION.search(snt):
            j = "unclear"  # the small model says "no" when a sentence merely doesn't say "yes"
        if j in ("yes", "no"):
            return dict(out, verdict=j, passage=n, quote=snt, verified=True,
                        reason="sentence found in the passage, contains the key words, and states it")
    return dict(out, verified=True, reason=f"{len(cands)} sentence(s) mention it, none states the answer")


CARRY_DOCS = 3  # records of an earlier table step read in full by a later documents step


def record_fields(row, label):
    """K26: a record's table fields, written by code at the top of its passage. Many facts (severity, priority,
    state) live only in the tool's fields, not in the ticket text; without this line a yes/no check ("was it
    sev1?") finds no sentence to quote and says "not stated" although the table row says sev1."""
    if not row:
        return ""
    parts = []
    for k, v in row.items():
        if k in ("doc_id", "title") or v in (None, "", "[]"):
            continue
        if isinstance(v, str) and v.startswith("["):
            try:
                v = ", ".join(str(x) for x in json.loads(v))
            except ValueError:
                pass
        parts.append(f"{k.replace('_', ' ')}: {v}")
    return f"Record fields (table {label}): " + "; ".join(parts) + "\n" if parts else ""
RESULT_FIELDS = ("key", "title", "company", "name", "customer_id", "product_id")  # what a later step searches for


def _carry(rows, n=3):
    """Words from an earlier table step's rows for a later documents step: keys, titles, names."""
    out = []
    for r in rows[:n]:
        out += [str(r[f]) for f in RESULT_FIELDS if r.get(f) not in (None, "")]
    return " ".join(dict.fromkeys(out))


class Answerer:
    def __init__(self, retriever, llm, planner=None):
        """llm writes answers and checks; planner (default: llm) makes the plan."""
        self.rt, self.llm, self.planner = retriever, llm, planner or llm

    def plan(self, question, ref_date=None):
        """Only the plan (the playground shows it for review before anything runs)."""
        return make_plan(self.planner, self.rt.store, question, ref_date or dt.date.today().isoformat())

    def ask(self, question, user_email, k=8, ref_date=None, timings=None, plan=None):
        """plan: a plan the user reviewed or edited (from .plan()); code checks it again, then runs it."""
        timings = {} if timings is None else timings
        ref_date = ref_date or dt.date.today().isoformat()
        store = self.rt.store
        t0 = time.perf_counter()
        if plan is not None:
            checked = validate_plan(plan_to_raw(plan), store, question)
            if checked["by"] != "fallback":
                checked["by"] = plan.get("by", "llm")
            plan = checked
        else:
            plan = make_plan(self.planner, store, question, ref_date)
        timings["plan_ms"] = (time.perf_counter() - t0) * 1000
        lookups, hits, seen, ran = [], [], set(), []
        for i, st in enumerate(plan["steps"], 1):
            t = time.perf_counter()
            if st["action"] == "table":
                res = run_lookup(store, user_from_email(store, user_email), st["spec"])
                res["label"] = f"T{len([x for x in ran if x['action'] == 'table']) + 1}"
                res["step"] = i
                lookups.append(res)
                timings["lookup_ms"] = timings.get("lookup_ms", 0) + (time.perf_counter() - t) * 1000
                ran.append({"action": "table", "label": res["label"], "rows": len(res.get("rows") or []),
                            "error": res.get("error"), "ms": round(res.get("ms", 0), 1)})
            else:
                query, records = st["query"], []
                if st["use_results_of"]:
                    prev = next(x for x in lookups if x["step"] == st["use_results_of"])
                    rows = prev.get("rows") or []
                    query = (query + " " + _carry(rows)).strip() or question
                    # K23: read the found records' own documents first; many are not in the (subset) search index
                    records = self.rt.read_docs([r.get("doc_id") for r in rows[:CARRY_DOCS]], user_email)
                    by_id = {r.get("doc_id"): r for r in rows}
                    records = [dict(h, text=record_fields(by_id.get(h["doc_id"]), prev["label"]) + h["text"])
                               for h in records]
                window = window_dates(st["time_window"], ref_date)
                cols = st["collections"] or (list(COLLECTIONS) if st["division"] != "any" else [])
                sources = sources_for(cols, st["division"]) or None
                tt = {}
                got = self.rt.search(query, user_email, k=k * 3 if st["sort"] == "newest" else k, timings=tt,
                                     window=window, sources=sources)
                if st["sort"] == "newest":
                    got = sorted(got, key=lambda h: h["date"] or "", reverse=True)[:k]
                for key, v in tt.items():
                    timings[key] = timings.get(key, 0) + v
                got = records + [h for h in got if h["doc_id"] not in {r["doc_id"] for r in records}]
                new = [h for h in got if h["chunk_id"] not in seen]
                seen.update(h["chunk_id"] for h in new)
                for h in new:
                    h["step"] = i
                hits += new
                ran.append({"action": "documents", "query": query, "window": window, "hits": len(new), "records": len(records),
                            "ms": round((time.perf_counter() - t) * 1000, 1)})
        hits = _interleave(hits, k)
        plan["ran"] = ran
        t1 = time.perf_counter()
        # an empty LIST is not passed on (a wrong filter would read as "there are none"); a count of 0 has a row
        usable = [x for x in lookups if x.get("rows") and not x.get("error")]
        table_passages = [format_lookup(x, label=x["label"]) for x in usable]
        answer, checks = "", []
        if not hits and not table_passages:
            answer = "Nothing you can read matches this question."
        else:
            passages = "\n\n".join(table_passages + ([format_passages(hits)] if hits else []))
            if plan["main_question"]:
                answer = self.llm.chat(ANSWER_PROMPT.format(ref_date=ref_date),
                                       f"Passages:\n{passages}\n\nQuestion: {plan['main_question']}").strip()
            timings["answer_ms"] = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter()
            checks = [check(self.llm, y, hits, format_passages(hits)) for y in plan["yes_no"]] if hits else []
            timings["checks_ms"] = (time.perf_counter() - t2) * 1000
        timings.setdefault("answer_ms", (time.perf_counter() - t1) * 1000)
        records = [r for r in (records_line(x) for x in usable) if r]
        if records and answer.strip().rstrip(".").lower() == "not stated in the documents":
            answer = ""  # the records line answers it; the model only looked at documents (D36)
        return {"plan": plan, "answer": answer, "checks": checks, "hits": hits, "ref_date": ref_date,
                "lookups": lookups, "records": records}


def _interleave(hits, k):
    """Several documents steps: take their hits round-robin (each step's own order kept), at most k."""
    by_step = {}
    for h in hits:
        by_step.setdefault(h["step"], []).append(h)
    out = []
    while len(out) < k and any(by_step.values()):
        for s in sorted(by_step):
            if by_step[s] and len(out) < k:
                out.append(by_step[s].pop(0))
    return out
