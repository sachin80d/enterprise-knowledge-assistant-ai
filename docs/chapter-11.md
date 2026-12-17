---
title: "11. Query planning"
nav_order: 12
---

# Chapter 11. Query planning

Every question is planned before anything is fetched: a model turns it into steps (table lookups over structured data, and document searches), and code checks every table, column, value and operator against allow-lists before any step runs. The model never writes SQL. With Claude Sonnet as the planner, 35 of 40 held-out questions got the right plan in both of two runs; the best local model managed 2–3 of 6 on a smaller set.

![The model only proposes; code validates, compiles and states the numbers](assets/fig-12.svg)

The model's output is treated as untrusted input: it is checked and repaired before the user sees it, and the SQL, the access filter and any counts are produced by code.

## 11.1 Why a planner at all

The first version treated the whole question as search text, and three failures followed. Instruction words were searched too ("give me a one-line summary" pulled documents *about* summaries). Questions about counts and records ("how many sev1 tickets are open at Redwood?") were answered from whichever passages came back, when the answer sits in a table. And questions needing two hops ("what caused the latest sev0, and who worked on it?") could not chain: first find the latest sev0 in the tickets table, then read its postmortem. A plan separates what to look up from what to search, and lets one step feed the next.

## 11.2 The plan

A plan is a short list of steps of two kinds:

- **Table step:** a lookup spec over one of five tables (`t_tickets`, `t_deals`, `t_sales`, `t_clients`, `t_people`): filters, aggregate (`list`, `count`, `sum`, `avg`, `min`, `max`), group, sort and limit.
- **Documents step:** a search query, the collections to search (tickets, incidents, chat, email, and so on), an optional firm and time window, and optionally `use_results_of`: an earlier table step whose records it should read.

The question "what caused the latest sev0 and who worked on it?" plans as: step 1, tickets where severity = sev0, newest first, limit 1; step 2, search tickets, incidents and chat for its cause and the people involved, using step 1's record.

## 11.3 Two calls, constrained output

Planning is two model calls. The **route call** sees a catalogue of tables, columns and collections (about 13,000 characters) and decides the steps. The **filter call**, per table step, sees only that table with its stored values and the translation rules ("P0" means priority urgent, "critical" means severity sev1, "this year" is a date range). The filter call's JSON schema is built from live values, so each category column may only take a value that exists in the data: the model cannot invent `Sev-1` when the stored value is `sev1`.

## 11.4 Validation and repair

The model's plan is untrusted input. `validate_plan` checks it against allow-lists, repairs predictable slips, and records every change as a note shown to the user:

```python
MAX_ROWS = 50        # rows for lists
MAX_GROUPS = 300     # groups for per-X counts
OPS = {"=": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">=", "contains": "LIKE", "in": "IN"}
AGGS = ("list", "count", "sum", "avg", "min", "max")

def validate_plan(out, store, question):
    notes, steps = [], []
    for i, st in enumerate(raw[:MAX_STEPS], 1):
        if st.get("action") == "table":
            if st.get("table") not in TABLES:
                notes.append(f"step {i}: unknown table {st.get('table')!r}, step dropped")
                continue
            spec, fixes = clean_spec(..., store, question)   # unknown columns dropped, bare year -> range, ...
            spec["limit"] = max(1, min(asked, 50))
            ...
        elif st.get("action") == "documents":
            cols = [c for c in st.get("collections") or [] if c in COLLECTIONS]
            div = st.get("division") if st.get("division") in DIVISIONS else "any"
            ...
            if ref:   # a later step needs the RECORD; max/min returns only a number
                if sp.get("aggregate") in ("max", "min") and sp.get("metric") and not sp.get("group_by"):
                    sp.update(aggregate="list", order="desc" if agg == "max" else "asc", limit=1)
```

Repairs include: unknown columns dropped; alternatives turned into `IN`; a bare year or month turned into a date range; placeholder values dropped; an unknown category value turned into a text search; a max or min that a later step reads turned into "the record with the highest value", so the documents step has a record to read. A plan that fails validation entirely falls back to a plain document search, so a question is never left unanswered.

## 11.5 The table step: SQL by code, access by code

`build_sql` compiles the validated spec into parameterised SQL. Values never enter the SQL string, and the user's access filter is always appended for tables backed by documents:

```python
def build_sql(spec, user):
    table = spec.get("table")
    if table not in TABLES:
        raise LookupError_(f"unknown table {table!r}")
    where, params, groups = [], [], {}
    for f in spec.get("filters") or []:
        cond = _condition(table, f)               # column and operator checked against the allow-lists
        ...
    if table not in DIRECTORY:
        acl, acl_params = sql_filter(user)       # the same rule as search (Chapter 5)
        join = " JOIN documents d ON d.doc_id = t.doc_id"
        where.append(acl)
        params += acl_params
    limit = max(1, min(int(spec.get("limit") or 20), MAX_ROWS))
```

Table results are stated by code, not by the model: a "From the records" line ("Number of tickets where division is redwood, severity is sev1, still open: 3,846") appears above the model's answer, with the rows below it.

## 11.6 Plan review

In the playground the question first returns the plan in plain words ("List tickets where severity is sev1, newest first, up to 1"), how the user's conditions were mapped, and the code's notes. Nothing is fetched until the user runs it; an edited plan goes through the same validation. This makes the planner's interpretation visible, which is the cheapest way to build trust in it.

## 11.7 Choosing the planner model

The planner prompt was frozen once an external model produced correct plans from it: further prompt tuning for individual questions would not generalise across the innumerable questions users ask. Models were then judged against the same prompt.

| Planner | Score | Time per plan on this machine |
| --- | --- | --- |
| llama3.2:3b (local) | 2 of 5 phrasings | 5–14 s; timed out at 300 s when throttled |
| qwen3:4b (local) | 0 of 5 | 18–47 s |
| qwen2.5:7b (local, two-call, constrained values) | 2–3 of 6, with plans flipping between runs | 37–134 s, GPU throttled |
| Claude Sonnet (remote) | 6 of 6; 35 of 40 held-out in both of two runs | median 8 s |

The 7B model translates vocabulary well but picks count instead of list, invents conditions, and is not numerically stable when split across CPU and GPU, so the same question can flip between right and wrong. Hence the planner is a setting behind one chat interface: Claude Sonnet by default, `qwen2.5:7b` for a deployment where nothing may leave the node.

**Trade-off.** The frontier planner sends the question text (never document text) off the node and costs money per question. That breaks the letter of R3 and R4 for planning only; a stricter client would take the local planner and its lower plan accuracy, or a larger local GPU.
