"""Answer eval (E-series): runs golden questions through the full answer path (plan -> search -> answer, as in the
playground) and has a judge model score each answer two ways:

  faithfulness  the answer is split into factual claims; each is checked against the passages the answer model was
                given. Score = supported claims / all claims. A claim not in the passages is an invention, even
                if it happens to be true.
  correctness   the answer compared with the golden answer: correct | partial | wrong | abstained
                ("Not stated in the documents" or nothing said).

    python -I scripts/eval/eval_answers.py data [--limit 50] [--judge claude:sonnet] [--out ...]

--limit N takes a fixed sample spread over the question types (same N -> same questions every run), so runs
before and after a change are comparable. No --limit = all 570 scorable questions (hours). Runs as the Group CEO
so access rules don't mask answers. Checkpoints to <out>.part and resumes from it.

The two judgements are separate calls: the faithfulness judge never sees the golden answer, so it cannot mark a
claim "supported" because it is true rather than because the passages say it.
"""
import argparse
import datetime as dt
import faulthandler
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.getcwd())
import pandas as pd  # noqa: E402

from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402
from company_ai.query.answer import PLANNER_MODEL, Answerer, format_passages  # noqa: E402
from company_ai.query.llm import OllamaChat, label, make_chat  # noqa: E402
from company_ai.query.planner import format_lookup  # noqa: E402
from company_ai.retrieval.rerank import DEFAULT_DEPTH, make_reranker  # noqa: E402
from company_ai.retrieval.retrieve import Retriever  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

USER = "ceo@inazuma.com"
SEED = 7

FAITH_PROMPT = """You check whether an answer is supported by the passages it was written from.
Split the answer into its factual claims (each a short statement of one fact: a number, name, date, cause, status,
step...). Skip wording that states no fact ("Here is a summary", citation marks like [1]). For each claim decide:
  "supported"    the passages state it (paraphrase is fine; arithmetic over stated numbers is fine)
  "unsupported"  the passages do not state it, or state something different
Judge only against the passages, never against your own knowledge. Reply JSON:
{"claims": [{"claim": "...", "verdict": "supported"|"unsupported", "passage": "<passage label like 1 or T1, or empty>"}]}
An answer that only says the information is not stated has no claims: {"claims": []}."""
FAITH_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {"claim": {"type": "string"},
                                     "verdict": {"type": "string", "enum": ["supported", "unsupported"]},
                                     "passage": {"type": "string"}},
    "required": ["claim", "verdict", "passage"]}}}, "required": ["claims"]}

CORRECT_PROMPT = """You grade an answer against the reference answer to the same question. Reply JSON
{"grade": "correct"|"partial"|"wrong"|"abstained", "reason": "<one short sentence>"}:
  correct    states the reference's key facts and nothing that contradicts it (extra detail is fine)
  partial    some key facts right, others missing; nothing contradicting
  wrong      a key fact contradicts the reference, or it answers something else
  abstained  says the information is not available / not stated, or gives no answer"""
CORRECT_SCHEMA = {"type": "object", "properties": {
    "grade": {"type": "string", "enum": ["correct", "partial", "wrong", "abstained"]}, "reason": {"type": "string"}},
    "required": ["grade", "reason"]}


def sample(q, n):
    """n questions spread over question types in proportion (at least one per type), fixed by SEED."""
    if n is None or n >= len(q):
        return q
    share = q.question_type.value_counts(normalize=True)
    take = {t: max(1, round(s * n)) for t, s in share.items()}
    while sum(take.values()) > n:  # rounding up on small types can overshoot
        take[max(take, key=take.get)] -= 1
    parts = [g.sample(min(take[t], len(g)), random_state=SEED) for t, g in q.groupby("question_type")]
    return pd.concat(parts).sort_index()


def full_answer(res):
    """What the user reads: code-written records lines (D36), the model's answer, verified yes/no verdicts."""
    lines = list(res.get("records") or [])
    if res.get("answer"):
        lines.append(res["answer"])
    for c in res.get("checks") or []:
        if c.get("verdict") in ("yes", "no"):
            lines.append(f"{c['question']} {c['verdict'].capitalize()}.")
    return "\n".join(lines).strip()


def passages_of(res):
    """The passages the answer model saw, rebuilt exactly as Answerer.ask built them."""
    usable = [x for x in res.get("lookups") or [] if x.get("rows") and not x.get("error")]
    hits = res.get("hits") or []
    return "\n\n".join([format_lookup(x, label=x["label"]) for x in usable] + ([format_passages(hits)] if hits else []))


def judge_json(judge, system, user, schema, tries=2):
    for i in range(tries):
        try:
            return json.loads(judge.chat(system, user, schema=schema))
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"judge failed: {err}")


def score_one(answerer, judge, r, k, ref_date):
    t = time.perf_counter()
    res = answerer.ask(r.question, USER, k=k, ref_date=ref_date)
    ms = (time.perf_counter() - t) * 1000
    answer, passages = full_answer(res), passages_of(res)
    retrieved = {h["doc_id"] for h in res.get("hits") or []}
    row = {"ms": ms, "answer": answer, "doc_found": bool(retrieved & set(r.expected_doc_ids)),
           "plan_steps": len(res["plan"]["steps"])}
    if not answer or not passages:
        claims = []
    else:
        claims = judge_json(judge, FAITH_PROMPT, f"Passages:\n{passages}\n\nAnswer:\n{answer}", FAITH_SCHEMA)["claims"]
    sup = sum(c["verdict"] == "supported" for c in claims)
    row.update(n_claims=len(claims), n_supported=sup, faithfulness=sup / len(claims) if claims else None,
               unsupported=json.dumps([c["claim"] for c in claims if c["verdict"] != "supported"]))
    g = judge_json(judge, CORRECT_PROMPT, f"Question: {r.question}\n\nReference answer: {r.gold_answer}\n\n"
                                          f"Answer to grade:\n{answer or '(no answer)'}", CORRECT_SCHEMA)
    row.update(grade=g["grade"], grade_reason=g["reason"])
    return row


def summary(df):
    claims = df.n_claims.sum()
    out = {"n": len(df),
           "faithfulness": round(df.n_supported.sum() / claims, 3) if claims else None,  # over all claims
           "fully_faithful": round((df.faithfulness == 1).sum() / df.faithfulness.notna().sum(), 3)
           if df.faithfulness.notna().any() else None,  # answers with no unsupported claim
           "doc_found": round(df.doc_found.mean(), 3), "p50_s": round(df.ms.median() / 1000, 1)}
    for g in ("correct", "partial", "wrong", "abstained"):
        out[g] = round((df.grade == g).mean(), 3)
    return {key: (float(v) if v is not None and key != "n" else v) for key, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--limit", type=int, default=None, help="sample size spread over question types (default all)")
    ap.add_argument("--judge", default="claude:sonnet", help="make_chat spec of the judge model")
    ap.add_argument("--model", default=None, help="Ollama answer model (default llama3.2:3b or $COMPANY_AI_LLM)")
    ap.add_argument("--planner-model", default=None, help=f"planner spec (default {PLANNER_MODEL})")
    ap.add_argument("--reranker", default="off")
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--ref-date", default=dt.date.today().isoformat())
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    faulthandler.register(signal.SIGUSR1)  # `kill -USR1 <pid>` prints where a stuck run is

    q = pd.read_parquet(f"{a.data}/unified/questions.parquet")
    q = sample(q[q.expected_doc_ids.map(len) > 0].reset_index(drop=True), a.limit)

    store = DocStore(f"{a.data}/company.db")
    emb = OllamaEmbedder()
    rt = Retriever(store, VectorIndex(f"{a.data}/index", emb.name, emb.dims, CHUNKER_VERSION), emb,
                   reranker=make_reranker(a.reranker), rerank_depth=a.depth)
    answerer = Answerer(rt, OllamaChat(model=a.model) if a.model else OllamaChat(),
                        planner=make_chat(a.planner_model or PLANNER_MODEL))
    judge = make_chat(a.judge)
    tag = f"{label(answerer.llm).replace(':', '-')}_rr-{a.reranker.split('/')[-1]}_n{len(q)}"
    out = a.out or f"{a.data}/eval/answers_{tag}.parquet"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"

    rows = json.load(open(part)) if os.path.exists(part) else []
    seen = {r["qid"] for r in rows}
    print(f"answers by {label(answerer.llm)}, plans by {label(answerer.planner)}, judged by {label(judge)}: "
          f"{len(seen)} done, {len(q) - len(seen)} to go", flush=True)
    t0 = time.time()
    for _, r in q.iterrows():
        if r.question_id in seen:
            continue
        try:
            row = score_one(answerer, judge, r, a.k, a.ref_date)
        except Exception as e:  # noqa: BLE001  one failing question must not stop the run
            print(f"  {r.question_id}: failed ({str(e)[:200]})", flush=True)
            continue
        rows.append(dict(qid=r.question_id, qtype=r.question_type, question=r.question, gold=r.gold_answer, **row))
        json.dump(rows, open(part + ".tmp", "w"))
        os.replace(part + ".tmp", part)
        print(f"  {len(rows)}/{len(q)}  {(time.time() - t0) / 60:.1f} min  {r.question_id}: {row['grade']}, "
              f"{row['n_supported']}/{row['n_claims']} claims supported", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    if len(df) == len(q) and os.path.exists(part):
        os.remove(part)
    print("overall", summary(df))
    for t, g in df.groupby("qtype"):
        print(f"  {t:26s}", summary(g))
    print("saved", out)


if __name__ == "__main__":
    main()
