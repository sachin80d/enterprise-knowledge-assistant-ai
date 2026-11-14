"""E33 paraphrased retrieval set: each golden question rewritten the way an employee would ask it, in their own words.

Why: the golden questions were written from the documents and reuse their wording, which favours keyword search
(E18/E21). Real users paraphrase, so retrieval is gated on this set too (D49).

The rewriter sees ONLY the question (never the document or the gold answer), so it cannot copy document wording.
Expected documents stay those of the original question (same question_id). Written once with the development
planner backend (Claude Code on the developer's subscription, D43) and saved; the eval then reads the file.

    python -I scripts/eval/make_paraphrases.py data [--model claude:sonnet] [--limit 15] [--batch 15]

Output: tests/retrieval_paraphrased.json  [{question_id, question_type, original, question}]  (resumes: existing ids skipped)
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
import pandas as pd  # noqa: E402

from company_ai.query.llm import make_chat  # noqa: E402

OUT = "tests/retrieval_paraphrased.json"
SYSTEM = """You rewrite search questions the way a busy employee would actually type them into their company's \
internal assistant.

For each question:
- Say it in your own words. Do not reuse any distinctive multi-word phrase from the original (feature names written \
out as descriptions, ticket or document titles, unusual wording). Use everyday or more general wording, synonyms, or \
describe the thing by what it does.
- Keep exact identifiers a person would really have and type: ticket or record IDs, people's names, customer or \
company names, product names, dates.
- Keep the same information need and every condition needed to find the right item (time, team, customer, place). \
Do not add facts, guesses or details that are not in the original. Do not answer it.
- Sound natural: it may be shorter or less formal than the original, but it must still be a complete question.

Return every question id you were given, each with its rewrite."""
SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["question_id", "question"],
    "properties": {"question_id": {"type": "string"}, "question": {"type": "string"}}}}}}
WORD = re.compile(r"[a-z0-9]+")


def overlap(a, b):
    """Share of the original's 3-word phrases that survive in the rewrite (0 = fully reworded)."""
    def grams(s):
        w = WORD.findall(s.lower())
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    ga = grams(a)
    return len(ga & grams(b)) / len(ga) if ga else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--model", default="claude:sonnet")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None, help="only this many new questions (smoke test)")
    a = ap.parse_args()
    q = pd.read_parquet(f"{a.data}/unified/questions.parquet")
    q = q[q.expected_doc_ids.map(len) > 0]
    done = json.load(open(OUT)) if os.path.exists(OUT) else []
    have = {d["question_id"] for d in done}
    todo = [r for _, r in q.iterrows() if r.question_id not in have][:a.limit]
    chat = make_chat(a.model)
    print(f"{len(have)} done, {len(todo)} to write with {a.model}", flush=True)
    for i in range(0, len(todo), a.batch):
        part = todo[i:i + a.batch]
        user = "\n".join(json.dumps({"question_id": r.question_id, "question": r.question}) for r in part)
        got = {x["question_id"]: x["question"].strip() for x in json.loads(chat.chat(SYSTEM, user, SCHEMA))["items"]}
        for r in part:
            if got.get(r.question_id):
                done.append({"question_id": r.question_id, "question_type": r.question_type, "original": r.question,
                             "question": got[r.question_id]})
        tmp = OUT + ".tmp"
        json.dump(done, open(tmp, "w"), indent=1, ensure_ascii=False)
        os.replace(tmp, OUT)
        missing = [r.question_id for r in part if not got.get(r.question_id)]
        print(f"  {len(done)}/{len(q)}" + (f"  missing {missing} (re-run to retry)" if missing else ""), flush=True)
    ov = [overlap(d["original"], d["question"]) for d in done]
    print(f"done: {len(done)} questions; 3-word phrase overlap with the original: mean {sum(ov) / max(len(ov), 1):.2f}")


if __name__ == "__main__":
    main()
