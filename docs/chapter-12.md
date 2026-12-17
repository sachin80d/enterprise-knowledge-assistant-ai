---
title: "12. Answer generation"
nav_order: 13
---

# Chapter 12. Answer generation

The answer is written by a small local model (`llama3.2:3b`, 2.0 GB, on the GPU) from the numbered passages and table rows only, with a citation for every claim. Because a 3B model guesses and drops parts of questions, the guarantees sit in code, not in the prompt: numbers from tables are stated by code, and yes/no verdicts stand only if a quoted sentence is really in the cited passage.

![The model writes the words; code owns the numbers, verdicts and dates](assets/fig-13.svg)

The answer model sees only what was found and must cite it; wherever a 3B model is known to guess, code makes the decision instead.

## 12.1 The prompt

```python
ANSWER_PROMPT = """You are the company's internal assistant. Answer the question using ONLY the numbered
passages, in your own words: never copy the "[n] (source, date)" or "Title:" header lines. Follow the length/format
instructions exactly ("1 line" = one sentence that still says what happened, to whom and when). No preamble;
do not restate the question. Cite passages as [1], [2]. If the passages do not contain the answer, say
"Not stated in the documents." Today's reference date is {ref_date}."""
```

Passages are numbered, each with its source and date, and cut to at most 1,200 characters. Table rows are passed as `[T1]`, `[T2]`, so a citation can point at a record as well as a document. Every passage carries its `source_ref`, so a citation chip opens the original record (R8).

## 12.2 What a 3B model gets wrong

Observed in testing: it claimed "Sev1: Yes" with no passage stating a severity, although told never to guess; its "quotes" were paraphrases; it tagged an explicit-date question as "recent" and filtered the right document out; it dropped the yes/no half of a two-part question. Prompting harder did not fix these reliably. The fix was to take each decision away from the model wherever code can make it.

## 12.3 Guarantees in code

- **Numbers come from code.** For a table step, code writes the "From the records" line (count, sum, or the first N rows) above the model's answer; the model's "Not stated in the documents" is dropped when the records answer the question.
- **Yes/no verdicts need evidence.** The planner splits off yes/no sub-questions ("was it sev1?"); the main answer never sees them. For each, code finds candidate sentences (title and body sentences that contain a key word of the question; `sev-1` equals `sev1`), the model judges one sentence at a time, and the verdict stands only if its quote is found in the cited passage (at least 85% of the quote, contiguously, ignoring case, spaces and punctuation) and a narrow second judgement agrees. A "no" also needs a negation word in the sentence. Otherwise the answer is "Not stated in the documents."
- **Dates come from code.** Relative time words map to fixed windows computed from the reference date; an explicit date in the question overrides them.

## 12.4 Cost and quality

- **Latency.** The answer call takes about 1.5 s on a cool GPU and up to 5 s when throttled; it competes with embedding for the same GPU.
- **Faithfulness is enforced, fluency is not.** Answers are terse and occasionally clumsy; that is the price of a 3B model and is cheap to improve with a larger answer model once hardware allows.
- **Measured on a sample.** A judge model splits each answer into claims and checks each against the passages the answer model saw. On a 50-question sample, 84% of claims were supported and two answers in three had no unsupported claim (Chapter 14.3, E35). The full 570-question set has not been run yet.
