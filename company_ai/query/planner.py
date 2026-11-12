"""Query planner (N39, D38): the model sees EVERY question first and returns a plan; code only validates and runs it.

    plan = make_plan(llm, store, question, ref_date)
    -> {"goal": ..., "steps": [step, ...], "main_question": ..., "yes_no": [...], "notes": [...], "by": "llm" | "fallback"}

The model gets the full context: what each firm is, every table with its columns and live values (catalog.py),
every document collection with counts and date spans (collections.py), the reference date, and planning rules
with worked examples. It returns 1-3 ordered steps:
  table      a lookup spec over one t_* table (never SQL; catalog.run_lookup builds parameterized SQL + access)
  documents  a hybrid search: query, collections, firm, time window, sort; may use an earlier table step's rows
Code then validates each step against the allow-lists (unknown names dropped, structural slips repaired, every
repair listed in "notes" and shown to the user). Only if the model fails or returns no usable step does code
fall back to one plain document search of the whole question (by = "fallback").
"""
import datetime as dt
import json
import re

from company_ai.query.catalog import AGGS, DATE_COLUMNS, DEFAULT_SORT, OPS, TABLES, TEXT_COLUMN, catalog_text, values
from company_ai.query.collections import COLLECTIONS, DIVISIONS, collections_text

WINDOWS = {  # keyword -> days back from the reference date, inclusive of the reference day
    "today": 1, "yesterday": 2, "this_week": 7, "last_week": 14, "recent": 30, "this_month": 30,
    "last_month": 60, "this_quarter": 90, "last_quarter": 180, "this_year": 365, "last_year": 730,
}
MAX_STEPS = 3

PLAN_PROMPT = """You are the PLANNER of a company assistant. You do not answer the question. You decide which data
to fetch, from where, and in which order; code runs your plan and another step writes the answer from the results.

The group has three firms (division names in brackets):
- Redwood Inference [redwood]: AI inference platform company (engineering, sales pipeline, customers).
- Apex Athletics [apex]: sports-tech company (engineering, incidents, vendors, customers).
- Inazuma.co [inazuma]: Indian online retailer (store sales, products, reviews, B2B clients, HR, IT helpdesk).
Today's reference date is {ref_date}. Each firm's data covers different years (see the document spans below).

FIRST, TRANSLATE THE USER'S WORDS. The three firms, their departments and their tools (Jira, Linear, HubSpot,
the IT helpdesk ...) each name the same things differently, and users use their own words again. The tables
below store one normalized value per category and show, after each value, the spellings it was "stored from"
in each firm's tool. Read the catalog with this in mind. A category filter must use a listed value, so map:
- synonyms and informal phrases ("critical", "very bad outage", "top priority", "very high priority", "stuck",
  "finished", "lost deal") to the value whose meaning and "stored from" spellings match;
- abbreviations and tool jargon (P0/P1, Sev-1/S1, SRE, IT, HR, QA, AE, CSM, ARR, PoC, opp, WIP);
- spelling and format variants (sev 1, SEV-1, Sev1; In Review; closed-lost) to the listed spelling;
- a department, team or role in one firm's own naming: pick that firm's listed name ("SRE team at redwood" ->
  department "Infrastructure & SRE"; "IT at inazuma" -> "Information Technology"); with no firm named, use
  "in" with each firm's matching name, or "contains" on the shared word;
- record nouns to tables: ticket / issue / bug / incident record / work item / task / request -> t_tickets;
  deal / opportunity / prospect / account / pipeline -> t_deals; purchase / order / sale -> t_sales;
  B2B client / customer account at Inazuma -> t_clients; employee / staff / colleague / headcount -> t_people;
- tool names to the system column or document collection (Jira, Linear, helpdesk; Slack, Gmail, Confluence ...).
If two listed values both fit (e.g. "very high priority" = urgent and high), use "in" with both. If several
listed values are spellings of the same thing, use "in" with all of them. If no value fits, filter the
table's text column (title / name / company) with "contains" instead of inventing a value.

TABLES (exact records: use for counts, totals, averages, lists of records, the latest/newest/oldest records,
status/priority/severity/stage/owner/assignee filters, and the people directory):
{catalog}

DOCUMENT COLLECTIONS (text: use for what happened, why, how, explanations, what someone said or wrote, policies):
{collections}

HOW TO PLAN
1. First decide WHERE the answer lives. Records and numbers -> a table step. Content and explanations -> a documents
   step. Both (e.g. "the latest sev1 incident and what caused it") -> table step first, then a documents step with
   use_results_of = 1 so it searches for those exact records.
2. Use 1 step when one source answers it, 2 when the question chains (find records, then read about them),
   at most 3. Never add steps "just in case".
3. Table steps: "how many" -> count; "which/list/show/give me" -> list; "per X / by X / each X / different X /
   kinds of X" -> group_by X with count; "total/average/highest" -> sum/avg/max on a numeric metric.
   Use only columns of the chosen table. Names and free text: op "contains". Several alternatives for one
   column: op "in" with comma-separated values.
   "open/unresolved/active/not done" -> is_open = 1 (only if the user says so). A year or month -> two filters, >= and <.
4. "recent / latest / newest / last N" with no stated period: table -> aggregate list, order "desc", small limit (1-10);
   documents -> sort "newest", time_window "none". Use time_window only for a stated period (yesterday, last week,
   this month, last quarter ...).
5. Filter on a firm only when the question names it (division column or documents division); "we", "our",
   "the company" mean all firms -> division "any" and no division filter.
6. Documents steps: query = the words that describe WHAT to find (topics, systems, names, ids), without format words
   ("2 lines", "summary"), filler and time words. Pick the 1-3 collections most likely to hold it ([] = all).
7. A ticket key (like ENG-123, INT-45) -> table step on t_tickets with key = it; add a documents step with the key
   in the query if the user asks what it says, why, or its history.
8. main_question: what the answer must say, with the user's format instructions. yes_no: each separate yes/no
   sub-question, short; [] if none.
9. Fill every field. For a table step set the documents fields to their defaults (query "", collections [],
   division "any", time_window "none", sort "relevance", use_results_of 0); for a documents step set table fields
   to defaults (table "t_tickets", filters [], group_by null, aggregate "list", metric null, order "desc", limit 10).

EXAMPLES (field defaults omitted here for brevity; you must still output every field)
Q: "how many stuck tickets do we have?"
{{"goal": "count tickets that are stuck, in all firms", "steps": [{{"action": "table", "why": "a count of ticket records; 'stuck'
  is not a stored value, it means the states blocked and waiting; 'we' names no firm, so no division filter",
  "table": "t_tickets", "filters": [{{"column": "state", "op": "in", "value": "blocked,waiting"}}], "aggregate": "count"}}],
 "main_question": "How many tickets are stuck (blocked or waiting)?", "yes_no": []}}
Q: "what was the most recent sev0 at redwood and how was it resolved? 3 bullets"
{{"goal": "find Redwood's newest sev0 ticket, then read how it was resolved", "steps": [
  {{"action": "table", "why": "the newest sev0 record", "table": "t_tickets", "filters": [{{"column": "division", "op": "=",
   "value": "redwood"}}, {{"column": "severity", "op": "=", "value": "sev0"}}], "aggregate": "list", "order": "desc", "limit": 1}},
  {{"action": "documents", "why": "the ticket text and incident threads say how it was resolved", "query": "resolution fix root cause",
   "collections": ["tickets", "incidents", "chat"], "division": "redwood", "sort": "relevance", "use_results_of": 1}}],
 "main_question": "What was the most recent sev0 and how was it resolved? Answer in 3 bullets.", "yes_no": []}}
Q: "summarize our travel expense policy"
{{"goal": "summarize the travel expense policy", "steps": [{{"action": "documents", "why": "policies are documents",
  "query": "travel expense reimbursement policy", "collections": ["docs"], "division": "any", "sort": "relevance"}}],
 "main_question": "Summarize the travel expense policy.", "yes_no": []}}
Q: "any customer escalations last week? was a refund offered?"
{{"goal": "find customer escalations in the last week and whether a refund was offered", "steps": [{{"action": "documents",
  "why": "escalations are described in emails, chat and incident records", "query": "customer escalation",
  "collections": ["incidents", "email", "chat"], "division": "any", "time_window": "last_week", "sort": "relevance"}}],
 "main_question": "Which customer escalations happened last week?", "yes_no": ["Was a refund offered?"]}}
Q: "who runs the platform team at redwood and what are they working on?"
{{"goal": "find the platform team's people and manager, then their current work", "steps": [
  {{"action": "table", "why": "the directory has titles and managers; redwood lists no 'platform' department (platform
   people sit in Engineering with 'Platform' in the title), so filter the title text", "table": "t_people", "filters": [
   {{"column": "division", "op": "=", "value": "redwood"}}, {{"column": "title", "op": "contains", "value": "Platform"}}],
   "aggregate": "list", "limit": 10}},
  {{"action": "documents", "why": "current work shows in tickets and chat", "query": "platform team roadmap work in progress",
   "collections": ["tickets", "chat", "docs"], "division": "redwood", "sort": "newest", "use_results_of": 1}}],
 "main_question": "Who runs the platform team and what are they working on?", "yes_no": []}}
Q: "list the deals we lost in Europe in 2025"
{{"goal": "list closed-lost deals in the EU region with activity in 2025", "steps": [{{"action": "table", "why": "deal
  records; 'lost' = stage closed-lost, 'Europe' = region eu, a year = two date filters", "table": "t_deals", "filters": [
  {{"column": "stage", "op": "=", "value": "closed-lost"}}, {{"column": "region", "op": "=", "value": "eu"}},
  {{"column": "last_activity_at", "op": ">=", "value": "2025-01-01"}}, {{"column": "last_activity_at", "op": "<",
  "value": "2026-01-01"}}], "aggregate": "list", "order": "desc", "limit": 20}}],
 "main_question": "Which deals did we lose in Europe in 2025?", "yes_no": []}}
Q: "deal count by stage"
{{"goal": "count deals per stage", "steps": [{{"action": "table", "why": "deal records grouped by stage", "table": "t_deals",
  "filters": [], "group_by": "stage", "aggregate": "count", "limit": 50}}], "main_question": "How many deals are in each stage?", "yes_no": []}}"""

OR_GROUP = {"type": "integer", "minimum": 0, "maximum": 3}  # K25: same number = alternatives (OR); 0/absent = AND
_FILTER = {"type": "object", "properties": {"column": {"type": "string"}, "op": {"type": "string", "enum": list(OPS)},
                                             "value": {"type": "string"}, "or_group": OR_GROUP},
           "required": ["column", "op", "value"]}
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["table", "documents"]},
        "why": {"type": "string"},
        "table": {"type": "string", "enum": list(TABLES)},
        "filters": {"type": "array", "items": _FILTER},
        "group_by": {"type": ["string", "null"]},
        "aggregate": {"type": "string", "enum": list(AGGS)},
        "metric": {"type": ["string", "null"]},
        "order": {"type": "string", "enum": ["desc", "asc"]},
        "limit": {"type": "integer"},
        "query": {"type": "string"},
        "collections": {"type": "array", "items": {"type": "string", "enum": list(COLLECTIONS)}},
        "division": {"type": "string", "enum": ["any"] + list(DIVISIONS)},
        "time_window": {"type": "string", "enum": ["none"] + list(WINDOWS)},
        "sort": {"type": "string", "enum": ["relevance", "newest"]},
        "use_results_of": {"type": "integer"},
    },
    "required": ["action", "why", "table", "filters", "group_by", "aggregate", "metric", "order", "limit", "query",
                 "collections", "division", "time_window", "sort", "use_results_of"],
}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"goal": {"type": "string"}, "steps": {"type": "array", "items": STEP_SCHEMA},
                   "main_question": {"type": "string"}, "yes_no": {"type": "array", "items": {"type": "string"}}},
    "required": ["goal", "steps", "main_question", "yes_no"],
}


# ---- Two-call planning (D39): the same planning split so a small model reads one short prompt per decision ----
# Call 1 (ROUTE) sees the firms, every table's columns WITHOUT value lists, the document collections and the
# planning rules; it decides the steps and writes each table step's conditions in the user's own words.
# Call 2 (FILTERS), once per table step, sees only that table with its live values ("stored from" spellings) and
# the translation rules; it turns the conditions into filters. Code validates the result exactly as before.

TRANSLATE = """TRANSLATE THE USER'S WORDS. The three firms, their departments and their tools (Jira, Linear, HubSpot, the IT
helpdesk ...) each name the same things differently, and users use their own words again. The table below stores
one normalized value per category and shows, after each value, the spellings it was "stored from" in each firm's
tool. A category filter must use a listed value (the normalized one), so map:
- synonyms and informal phrases ("critical", "very bad outage", "top priority", "very high priority", "stuck",
  "finished", "lost deal") to the value whose meaning and "stored from" spellings match;
- abbreviations and tool jargon (P0/P1, Sev-1/S1, SRE, IT, HR, QA, AE, CSM, ARR, PoC, opp, WIP);
- spelling and format variants (sev 1, SEV-1, Sev1; In Review; closed-lost) to the listed spelling;
- a department, team or role in one firm's own naming: pick that firm's listed name ("SRE team at redwood" ->
  department "Infrastructure & SRE"; "IT at inazuma" -> "Information Technology"); with no firm named, use
  "in" with each firm's matching name, or "contains" on the shared word;
- tool names to the system column (Jira, Linear, helpdesk).
If two listed values both fit (e.g. "very high priority" = urgent and high), use "in" with both. If several
listed values are spellings of the same thing, use "in" with all of them. If no listed value fits, use "contains"
on a free-text column (title, labels, name, company ...) instead of inventing a value."""

ROUTE_PROMPT = """You are the PLANNER of a company assistant. You do not answer the question. You decide which data
to fetch, from where, and in which order; code runs your plan and another step writes the answer from the results.
For each table step you write the user's conditions in words; a second step turns them into exact filters.

The group has three firms (division names in brackets):
- Redwood Inference [redwood]: AI inference platform company (engineering, sales pipeline, customers).
- Apex Athletics [apex]: sports-tech company (engineering, incidents, vendors, customers).
- Inazuma.co [inazuma]: Indian online retailer (store sales, products, reviews, B2B clients, HR, IT helpdesk).
Today's reference date is {ref_date}. Each firm's data covers different years (see the document spans below).

TABLES (exact records: use for counts, totals, averages, lists of records, the latest/newest/oldest records,
status/priority/severity/stage/owner/assignee filters, and the people directory). Record nouns: ticket / issue /
bug / incident record / work item / task / request -> t_tickets; deal / opportunity / prospect / account /
pipeline -> t_deals; purchase / order / sale -> t_sales; B2B client at Inazuma -> t_clients; employee / staff /
colleague / headcount -> t_people.
{tables}

DOCUMENT COLLECTIONS (text: use for what happened, why, how, explanations, what someone said or wrote, policies):
{collections}

HOW TO PLAN
1. First decide WHERE the answer lives. Records and numbers -> a table step. Content and explanations -> a documents
   step. Both (e.g. "the latest sev1 incident and what caused it") -> table step first, then a documents step with
   use_results_of = 1 so it reads those exact records.
2. Use 1 step when one source answers it, 2 when the question chains (find records, then read about them),
   at most 3. Never add steps "just in case".
3. Table steps, the aggregate: "how many" -> count; "which / list / show / give me / find" and a bare noun phrase
   ("P1 tickets", "open deals") -> list; "per X / by X / each X / different X / kinds of X" -> group_by X with count;
   "total / average / highest / lowest" -> sum / avg / max / min with a numeric metric column. Never group unless
   the user says per / by / each / kinds.
4. Table steps, the conditions: copy EVERY condition the user puts on the records, in the user's own words, one per
   item: the firm, kind of record, priority / severity / status / stage words, people, places, dates and periods
   ("this year", "in 2025"), "open". Do not translate them and do not add any. [] if none.
5. "recent / latest / newest / last N" with no stated period: table -> list, order "desc", small limit (1-10);
   documents -> sort "newest", time_window "none". Use time_window only for a stated period (yesterday, last week,
   this month, last quarter ...).
6. A firm is a condition only when the question names it; "we", "our", "the company" mean all firms.
7. Documents steps: query = the words that describe WHAT to find (topics, systems, names, ids), without format words
   ("2 lines", "summary"), filler and time words. Pick the 1-3 collections most likely to hold it ([] = all);
   division = the named firm or "any".
8. A ticket key (like ENG-123, INT-45) -> table step on t_tickets with the condition "key ENG-123"; add a documents
   step with use_results_of if the user asks what it says, why, or its history.
9. main_question: what the answer must say, with the user's format instructions. yes_no: each separate yes/no
   sub-question, short; [] if none.
10. Fill every field. For a table step set the documents fields to their defaults (query "", collections [],
   division "any", time_window "none", sort "relevance", use_results_of 0); for a documents step set the table fields
   to defaults (table "t_tickets", conditions [], group_by null, aggregate "list", metric null, order "desc", limit 10).

EXAMPLES (field defaults omitted here for brevity; you must still output every field)
Q: "how many stuck tickets do we have?"
{{"goal": "count stuck tickets in all firms", "steps": [{{"action": "table", "why": "a count of ticket records",
  "table": "t_tickets", "conditions": ["stuck"], "aggregate": "count"}}],
 "main_question": "How many tickets are stuck?", "yes_no": []}}
Q: "what was the most recent sev0 at redwood and how was it resolved? 3 bullets"
{{"goal": "find Redwood's newest sev0 ticket, then read how it was resolved", "steps": [
  {{"action": "table", "why": "the newest sev0 record", "table": "t_tickets", "conditions": ["at redwood", "sev0"],
   "aggregate": "list", "order": "desc", "limit": 1}},
  {{"action": "documents", "why": "the ticket text and incident threads say how it was resolved", "query": "resolution fix root cause",
   "collections": ["tickets", "incidents", "chat"], "division": "redwood", "sort": "relevance", "use_results_of": 1}}],
 "main_question": "What was the most recent sev0 and how was it resolved? Answer in 3 bullets.", "yes_no": []}}
Q: "summarize our travel expense policy"
{{"goal": "summarize the travel expense policy", "steps": [{{"action": "documents", "why": "policies are documents",
  "query": "travel expense reimbursement policy", "collections": ["docs"], "division": "any", "sort": "relevance"}}],
 "main_question": "Summarize the travel expense policy.", "yes_no": []}}
Q: "any customer escalations last week? was a refund offered?"
{{"goal": "find customer escalations in the last week and whether a refund was offered", "steps": [{{"action": "documents",
  "why": "escalations are described in emails, chat and incident records", "query": "customer escalation",
  "collections": ["incidents", "email", "chat"], "division": "any", "time_window": "last_week", "sort": "relevance"}}],
 "main_question": "Which customer escalations happened last week?", "yes_no": ["Was a refund offered?"]}}
Q: "who runs the platform team at redwood and what are they working on?"
{{"goal": "find the platform team's people and manager, then their current work", "steps": [
  {{"action": "table", "why": "the directory has titles and managers", "table": "t_people",
   "conditions": ["at redwood", "platform team"], "aggregate": "list", "limit": 10}},
  {{"action": "documents", "why": "current work shows in tickets and chat", "query": "platform team roadmap work in progress",
   "collections": ["tickets", "chat", "docs"], "division": "redwood", "sort": "newest", "use_results_of": 1}}],
 "main_question": "Who runs the platform team and what are they working on?", "yes_no": []}}
Q: "list the deals we lost in Europe in 2025"
{{"goal": "list deals lost in Europe in 2025", "steps": [{{"action": "table", "why": "deal records", "table": "t_deals",
  "conditions": ["lost", "in Europe", "in 2025"], "aggregate": "list", "order": "desc", "limit": 20}}],
 "main_question": "Which deals did we lose in Europe in 2025?", "yes_no": []}}
Q: "deal count by stage"
{{"goal": "count deals per stage", "steps": [{{"action": "table", "why": "deal records grouped by stage", "table": "t_deals",
  "conditions": [], "group_by": "stage", "aggregate": "count", "limit": 50}}], "main_question": "How many deals are in each stage?", "yes_no": []}}"""

FILTER_PROMPT = """You write the FILTERS for one lookup in table {table}. A planner already chose the table and what to
compute; you only turn the user's conditions into filters on this table's columns.
Today's reference date is {ref_date}.

{translate}

{catalog}

RULES
1. One or more filters per condition, using only the columns above. Cover every condition in the list, and check the
   question for a condition the list missed (a firm, a date or period, "open"). Add nothing the user did not say.
2. Category columns (those with Values): the value must be a listed value. Several fitting values -> op "in" with
   comma-separated values.
3. Names and free text: op "contains".
4. A year, month or period -> two filters on {date_col}: ">=" its first day and "<" the first day after it
   (this year = {year}-01-01 .. {next_year}-01-01; last year = {last_year}-01-01 .. {year}-01-01).
5. A firm -> division. "open / unresolved / active / not done" -> is_open = 1 where the table has it.
6. The "why" says in a few words how each condition was mapped.
7. Filters are ANDed. When one condition can be recorded in different columns (systems differ in which column carries
   it), write a filter for each column and give them the same "or_group" number (1, 2, 3): filters in one group are
   alternatives (OR). Leave or_group out otherwise.

EXAMPLES (other tables' columns appear here only as illustrations)
conditions ["stuck"] on t_tickets ->
{{"why": "stuck = states blocked and waiting", "filters": [{{"column": "state", "op": "in", "value": "blocked,waiting"}}]}}
conditions ["at redwood", "SRE team"] on t_people ->
{{"why": "redwood's SRE department is named Infrastructure & SRE", "filters": [{{"column": "division", "op": "=",
  "value": "redwood"}}, {{"column": "department", "op": "=", "value": "Infrastructure & SRE"}}]}}
conditions ["at redwood", "platform team"] on t_people ->
{{"why": "redwood lists no platform department; platform people have Platform in the title", "filters": [{{"column":
  "division", "op": "=", "value": "redwood"}}, {{"column": "title", "op": "contains", "value": "Platform"}}]}}
conditions ["engineers"] on t_people ->
{{"why": "engineers sit in the Engineering department or carry Engineer in the title", "filters": [{{"column":
  "department", "op": "=", "value": "Engineering", "or_group": 1}}, {{"column": "title", "op": "contains", "value":
  "Engineer", "or_group": 1}}]}}
conditions ["lost", "in Europe", "in 2025"] on t_deals ->
{{"why": "lost = stage closed-lost, Europe = region eu, 2025 = two dates", "filters": [{{"column": "stage", "op": "=",
  "value": "closed-lost"}}, {{"column": "region", "op": "=", "value": "eu"}}, {{"column": "last_activity_at", "op": ">=",
  "value": "2025-01-01"}}, {{"column": "last_activity_at", "op": "<", "value": "2026-01-01"}}]}}"""

ROUTE_STEP_SCHEMA = {
    "type": "object",
    "properties": dict({k: v for k, v in STEP_SCHEMA["properties"].items() if k != "filters"},
                       conditions={"type": "array", "items": {"type": "string"}}),
    "required": [("conditions" if k == "filters" else k) for k in STEP_SCHEMA["required"]],
}
ROUTE_SCHEMA = dict(PLAN_SCHEMA, properties=dict(PLAN_SCHEMA["properties"], steps={"type": "array", "items": ROUTE_STEP_SCHEMA}))
FILTER_SCHEMA = {"type": "object", "properties": {"why": {"type": "string"}, "filters": {"type": "array", "items": _FILTER}},
                 "required": ["why", "filters"]}


MAX_FILTERS = 6
_schema_cache = {}


def filter_schema(store, table):
    """D41: the filter call's JSON schema for ONE table, built from its live values. Ollama constrains decoding to
    it, so a category filter can only carry stored values ("in" = a comma list of them); other columns take free
    text. The prompt text is unchanged (D40); this only removes the possibility of invented values."""
    key = (id(store), table)
    if key in _schema_cache:
        return _schema_cache[key]
    cols, cats = TABLES[table][1], TABLES[table][2]
    items = []
    for c in cats:
        vals = sorted({str(v) for v in values(store, table, c, n=200) if str(v).strip()})
        if not vals:
            continue
        alt = "|".join(re.escape(v) for v in vals)
        items.append({"type": "object", "properties": {
            "column": {"const": c}, "op": {"enum": ["=", "!=", "in"]},
            "value": {"type": "string", "pattern": f"^({alt})(,({alt})){{0,5}}$"}, "or_group": OR_GROUP},
            "required": ["column", "op", "value"]})
    free = [c for c in cols if c not in cats]
    items.append({"type": "object", "properties": {
        "column": {"enum": free}, "op": {"enum": list(OPS)}, "value": {"type": "string", "maxLength": 120},
        "or_group": OR_GROUP}, "required": ["column", "op", "value"]})
    _schema_cache[key] = {"type": "object", "properties": {
        "why": {"type": "string", "maxLength": 400},
        "filters": {"type": "array", "maxItems": MAX_FILTERS, "items": {"anyOf": items}}}, "required": ["why", "filters"]}
    return _schema_cache[key]


def route_prompt(store, ref_date):
    return ROUTE_PROMPT.format(ref_date=ref_date, tables=catalog_text(store, with_values=False),
                               collections=collections_text(store))


def filter_prompt(store, table, ref_date):
    year = int(ref_date[:4])
    date_col = DEFAULT_SORT.get(table) if DEFAULT_SORT.get(table) in DATE_COLUMNS else "the table's date column"
    return FILTER_PROMPT.format(table=table, ref_date=ref_date, translate=TRANSLATE, date_col=date_col, year=year,
                                next_year=year + 1, last_year=year - 1, catalog=catalog_text(store, tables={table}))


def filter_message(question, step):
    return (f"Question: {question}\nTable step: {step.get('aggregate')} on {step.get('table')}"
            f"{', per ' + step['group_by'] if step.get('group_by') else ''} ({step.get('why', '')})\n"
            f"Conditions: {json.dumps(step.get('conditions') or [], ensure_ascii=False)}")


_catalog_cache = {}


def catalog_for(store):
    key = id(store)
    if key not in _catalog_cache:
        _catalog_cache[key] = catalog_text(store)
    return _catalog_cache[key]


def plan_prompt(store, ref_date):
    return PLAN_PROMPT.format(ref_date=ref_date, catalog=catalog_for(store), collections=collections_text(store))


def window_dates(keyword, ref_date):
    """'recent' + '2026-11-10' -> ('2026-10-12', '2026-11-11'): [from, to_exclusive)."""
    if keyword not in WINDOWS:
        return None
    ref = dt.date.fromisoformat(ref_date)
    return ((ref - dt.timedelta(days=WINDOWS[keyword] - 1)).isoformat(), (ref + dt.timedelta(days=1)).isoformat())


EXPLICIT_DATE = re.compile(r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b",
                           re.I)
RELATIVE_TIME = re.compile(r"\b(recent|recently|lately|latest|today|yesterday|this|last|past)\b", re.I)
YESNO = re.compile(r"^\s*(was|were|is|are|did|does|do|has|have|had|can|could|will|would|should|any)\b", re.I)


def pick_window(model_window, question):
    """The model's window only counts if the question uses relative time words and names no explicit date
    (small models tag "the Feb 12, 2026 incident" as recent, which filters the right doc out)."""
    if model_window not in WINDOWS or EXPLICIT_DATE.search(question) or not RELATIVE_TIME.search(question):
        return "none"
    return model_window


YEAR_OR_MONTH = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-01)?(?:-01)?$")


def _date_range(value):
    """'2021' / '2021-01-01' (as a year) / '2021-03' -> (from, to_exclusive); None if not a bare year/month."""
    m = YEAR_OR_MONTH.match(value.strip())
    if not m:
        return None
    y, mo = int(m.group(1)), m.group(2)
    if mo and not value.strip().endswith("-01-01"):
        mo = int(mo)
        return f"{y:04d}-{mo:02d}-01", (f"{y + 1:04d}-01-01" if mo == 12 else f"{y:04d}-{mo + 1:02d}-01")
    return f"{y:04d}-01-01", f"{y + 1:04d}-01-01"


PLACEHOLDER = re.compile(r"^<.*>$|^(yyyy|mm|dd)([-/](yyyy|mm|dd))*$|^(name|value|x|null|none|n/a)$", re.I)


def _group_of(f):
    try:
        return max(0, min(3, int(f.get("or_group") or 0)))
    except (TypeError, ValueError):
        return 0


def clean_spec(spec, store=None, question=""):
    """Repair a small model's predictable slips instead of failing the lookup. Returns (spec, notes).
    - unknown columns / ops dropped
    - several '=' filters on one column -> one 'in' (the model ANDs alternatives)
    - '=' on a date column with a bare year or month -> a date range (unless that exact date is in the question)
    - a filter on the group_by column is dropped ("per department" must not pick one department)
    - a category value that does not exist -> searched in the table's text column instead
    - sum/avg/min/max without a metric -> count"""
    table = spec.get("table")
    cols = TABLES.get(table, (None, {}, []))[1]
    cats = set(TABLES.get(table, (None, {}, []))[2])
    notes, filters, eq, listed, grouped = [], [], {}, set(), {}
    for f in spec.get("filters") or []:
        c, op, v = f.get("column"), f.get("op"), str(f.get("value") or "").strip()
        if c not in cols or op not in OPS or not v or PLACEHOLDER.match(v):
            notes.append(f"dropped filter {c} {op} {v!r}")
            continue
        g = _group_of(f)
        if g:
            grouped.setdefault(g, []).append({"column": c, "op": op, "value": v})
            continue
        if op == "=" and c in DATE_COLUMNS and _date_range(v) and v not in question:
            lo, hi = _date_range(v)
            filters += [{"column": c, "op": ">=", "value": lo}, {"column": c, "op": "<", "value": hi}]
            notes.append(f"{c} = {v} -> {lo} .. {hi}")
            continue
        if op == "=":
            eq.setdefault(c, []).append(v)
            continue
        if op == "in":  # checked like '=' values: an unknown value in a list silently matches nothing
            eq.setdefault(c, []).extend(x.strip() for x in v.split(",") if x.strip())
            listed.add(c)
            continue
        filters.append({"column": c, "op": op, "value": v})
    group = spec.get("group_by") if spec.get("group_by") in cols else None
    for c, vs in eq.items():
        vs = list(dict.fromkeys(vs))
        if c == group:
            notes.append(f"dropped {c} = {vs} (grouping by {c})")
            continue
        if store is not None and c in cats:
            known = {str(x).lower() for x in values(store, table, c, n=200)}
            bad = [v for v in vs if v.lower() not in known]
            vs = [v for v in vs if v.lower() in known]
            if bad and c in listed and (vs or len(bad) > 1):
                # alternatives: keep the known ones; several unknown ones cannot become ANDed text filters
                notes.append(f"{c} in: {', '.join(repr(v) for v in bad)} not known value(s), dropped")
                bad = []
            for v in bad:
                text_col = TEXT_COLUMN.get(table)
                if text_col:
                    filters.append({"column": text_col, "op": "contains", "value": v})
                    notes.append(f"{c} = {v!r} is not a known value -> {text_col} contains")
            if not vs:
                continue
        filters.append({"column": c, "op": "=", "value": vs[0]} if len(vs) == 1 else
                       {"column": c, "op": "in", "value": ",".join(vs)})
        if len(vs) > 1 and c not in listed:
            notes.append(f"{c} = {' AND '.join(vs)} -> {c} in ({', '.join(vs)})")
    for g, fs in sorted(grouped.items()):
        kept = []
        for f in fs:
            if store is not None and f["column"] in cats and f["op"] in ("=", "in"):
                known = {str(x).lower() for x in values(store, table, f["column"], n=200)}
                vs = [x.strip() for x in f["value"].split(",") if x.strip()]
                ok = [x for x in vs if x.lower() in known]
                if len(ok) < len(vs):
                    notes.append(f"or_group {g}: {f['column']} {', '.join(repr(x) for x in vs if x not in ok)} not known value(s), dropped")
                if not ok:
                    continue
                f = dict(f, op="=" if len(ok) == 1 else "in", value=",".join(ok))
            kept.append(f)
        if len(kept) == 1:
            filters.append(kept[0])  # one alternative left: a plain filter
        else:
            filters += [dict(f, or_group=g) for f in kept]
    spec = dict(spec, filters=filters, group_by=group)
    if spec.get("metric") and spec["metric"] not in cols:
        notes.append(f"dropped metric {spec['metric']}")
        spec["metric"] = None
    if spec.get("aggregate") in ("sum", "avg", "min", "max") and not spec.get("metric"):
        notes.append(f"aggregate {spec['aggregate']} without a metric -> count")
        spec["aggregate"] = "count"
    return spec, notes


TABLE_STEP_KEYS = ("table", "filters", "group_by", "aggregate", "metric", "order", "limit")


def fallback_plan(question, why):
    return {"goal": question, "steps": [{"action": "documents", "why": why, "query": question, "collections": [],
            "division": "any", "time_window": "none", "sort": "relevance", "use_results_of": 0}],
            "main_question": question, "yes_no": [], "notes": [why], "by": "fallback"}


def validate_plan(out, store, question):
    """Check the model's plan against the allow-lists; repair structural slips; list every change in notes."""
    notes, steps = [], []
    raw = [x for x in (out.get("steps") or []) if isinstance(x, dict)]
    if len(raw) > MAX_STEPS:
        notes.append(f"kept the first {MAX_STEPS} of {len(raw)} steps")
    for i, st in enumerate(raw[:MAX_STEPS], 1):
        if st.get("action") == "table":
            if st.get("table") not in TABLES:
                notes.append(f"step {i}: unknown table {st.get('table')!r}, step dropped")
                continue
            spec, fixes = clean_spec({k: st.get(k) for k in TABLE_STEP_KEYS}, store, question)
            asked = int(spec.get("limit") or 20)
            spec["limit"] = max(1, min(asked, 50))
            if spec["limit"] != asked:
                notes.append(f"step {i}: limit {asked} -> {spec['limit']} (rows shown per list are capped at 1..50)")
            spec["order"] = spec.get("order") if spec.get("order") in ("asc", "desc") else "desc"
            notes += [f"step {i}: {f}" for f in fixes]
            steps.append({"action": "table", "why": str(st.get("why") or ""), "spec": spec,
                          "conditions": [str(c) for c in st.get("conditions") or []],
                          "filters_why": str(st.get("filters_why") or "")})
        elif st.get("action") == "documents":
            cols = [c for c in st.get("collections") or [] if c in COLLECTIONS]
            div = st.get("division") if st.get("division") in DIVISIONS else "any"
            win = pick_window(st.get("time_window"), question)
            if st.get("time_window") not in (None, "none", win):
                notes.append(f"step {i}: time window {st.get('time_window')} dropped (no relative time words in the "
                             f"question, or it names a date)")
            ref = int(st.get("use_results_of") or 0)
            if ref and not (1 <= ref <= len(steps) and steps[ref - 1]["action"] == "table"):
                notes.append(f"step {i}: use_results_of {ref} is not an earlier table step, ignored")
                ref = 0
            if ref:  # E32: a later step needs the RECORD; max/min returns only a number, so fetch the top row instead
                sp = steps[ref - 1]["spec"]
                if sp.get("aggregate") in ("max", "min") and sp.get("metric") and not sp.get("group_by"):
                    agg = sp["aggregate"]
                    sp.update(aggregate="list", order="desc" if agg == "max" else "asc", limit=1)
                    notes.append(f"step {ref}: {agg} of {sp['metric']} -> the record with the "
                                 f"{'highest' if agg == 'max' else 'lowest'} {sp['metric']} (step {i} reads it)")
            query = str(st.get("query") or "").strip()
            if not query and not ref:
                query = question
                notes.append(f"step {i}: empty query -> the whole question")
            steps.append({"action": "documents", "why": str(st.get("why") or ""), "query": query, "collections": cols,
                          "division": div, "time_window": win, "sort": st.get("sort") if st.get("sort") == "newest" else "relevance",
                          "use_results_of": ref})
        else:
            notes.append(f"step {i}: unknown action {st.get('action')!r}, dropped")
    if not steps:
        plan = fallback_plan(question, "the model's plan had no usable step: searched the documents for the whole question")
        plan["notes"] = notes + plan["notes"]
        return plan
    raw_yes_no = [y.strip() for y in out.get("yes_no") or [] if isinstance(y, str) and y.strip()]
    yes_no = [y for y in raw_yes_no if YESNO.match(y)]  # "who approves ...?" is not yes/no
    if len(yes_no) < len(raw_yes_no):
        notes.append(f"not yes/no, answered in the main answer: {[y for y in raw_yes_no if y not in yes_no]}")
    main = str(out.get("main_question") or "").strip()
    if not main and (len(yes_no) < len(raw_yes_no) or not yes_no):
        main = question
    return {"goal": str(out.get("goal") or "").strip(), "steps": steps, "main_question": main, "yes_no": yes_no,
            "notes": notes, "by": "llm"}


def plan_to_raw(plan):
    """A validated (possibly user-edited) plan back to the model's output form, so validate_plan checks it again."""
    steps = []
    for st in plan.get("steps") or []:
        if st.get("action") == "table":
            sp = st.get("spec") or {}
            steps.append(dict({k: sp.get(k) for k in TABLE_STEP_KEYS}, action="table", why=st.get("why", ""),
                              conditions=st.get("conditions") or [], filters_why=st.get("filters_why", "")))
        else:
            steps.append({k: st.get(k) for k in ("action", "why", "query", "collections", "division", "time_window",
                                                 "sort", "use_results_of")})
    return {"goal": plan.get("goal", ""), "steps": steps, "main_question": plan.get("main_question", ""),
            "yes_no": plan.get("yes_no") or []}


def make_plan_one_call(llm, store, question, ref_date):
    """D38: one call with the whole catalog (kept for comparison with the two-call planner)."""
    try:
        out = json.loads(llm.chat(plan_prompt(store, ref_date), question, schema=PLAN_SCHEMA))
    except Exception as e:  # model down / bad JSON
        return fallback_plan(question, f"planner unavailable ({type(e).__name__}): searched the documents for the whole question")
    return validate_plan(out, store, question)


def make_plan(llm, store, question, ref_date, trace=None):
    """D39: the model plans every question in two calls (route, then filters per table step). Code validates;
    falls back only on failure. trace: optional list, receives each call's prompt, message and reply."""
    def call(system, user, schema, stage):
        reply = llm.chat(system, user, schema=schema)
        if trace is not None:
            trace.append({"stage": stage, "system": system, "user": user, "reply": reply})
        return json.loads(reply)
    try:
        out = call(route_prompt(store, ref_date), question, ROUTE_SCHEMA, "route")
        for i, st in enumerate(out.get("steps") or [], 1):
            if st.get("action") == "table" and st.get("table") in TABLES:
                f = call(filter_prompt(store, st["table"], ref_date), filter_message(question, st),
                         filter_schema(store, st["table"]), f"filters step {i}")
                st["filters"], st["filters_why"] = f.get("filters") or [], f.get("why") or ""
    except Exception as e:  # model down / bad JSON
        return fallback_plan(question, f"planner unavailable ({type(e).__name__}): searched the documents for the whole question")
    return validate_plan(out, store, question)


ID_PATTERNS = [
    re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d{2,9}\b"),            # ticket keys: ENG-21022, ORG-100, INC-20260312-02
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),                  # emails
    re.compile(r"\bemp_\d{3,5}\b"),                              # Inazuma employee ids
    re.compile(r"\bB0[0-9A-Z]{8}\b"),                            # product ids
    re.compile(r"\b(?:hub|gthread|ff)[-_][\w-]{4,}\b"),          # HubSpot / gmail thread / fireflies ids
    re.compile(r"\"([^\"]{3,80})\"|'([^']{3,80})'"),            # quoted exact phrases
]


def identifiers(question):
    """Exact tokens in the question that must match literally (ids, keys, emails, quoted phrases)."""
    found = []
    for rx in ID_PATTERNS:
        for m in rx.finditer(question):
            tok = next((g for g in m.groups() if g), None) if m.groups() else m.group()
            if tok and tok not in found:
                found.append(tok)
    return found


TABLE_LABEL = {"t_tickets": "tickets", "t_deals": "sales deals", "t_sales": "retail sales", "t_clients": "B2B clients",
               "t_people": "employees"}


def describe(spec):
    """Plain-words description of a lookup, e.g. 'number of tickets where division is redwood, severity is sev1'."""
    what = TABLE_LABEL.get(spec["table"], spec["table"])
    agg, metric = spec.get("aggregate"), spec.get("metric")
    head = {"count": f"number of {what}", "list": what, "sum": f"total {metric} of {what}",
            "avg": f"average {metric} of {what}", "min": f"lowest {metric} of {what}",
            "max": f"highest {metric} of {what}"}.get(agg, what)
    words = {"=": "is", "!=": "is not", "contains": "contains", "in": "is one of", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
    def one(f):
        return ("still open" if (f["column"], f["value"]) == ("is_open", "1") else
                f"{f['column']} {words.get(f['op'], f['op'])} {f['value']}")
    conds, groups = [], {}
    for f in spec.get("filters") or []:
        if _group_of(f):
            groups.setdefault(_group_of(f), []).append(one(f))
        else:
            conds.append(one(f))
    conds += ["(" + " or ".join(g) + ")" for _, g in sorted(groups.items())]
    out = head + (" where " + ", ".join(conds) if conds else "")
    if spec.get("group_by"):
        out += f", per {spec['group_by'].replace(':', ' ')}"
    elif agg == "list" and spec["table"] in DEFAULT_SORT:
        key = metric or DEFAULT_SORT[spec["table"]]
        newest = key in DATE_COLUMNS
        if not newest and not metric:
            out += f", sorted by {key}"
        else:
            first = ("newest" if newest else "highest") if spec.get("order", "desc") == "desc" else ("oldest" if newest else "lowest")
            out += f", sorted by {key}, {first} first"
    return out


def records_line(result):
    """Code-written statement of a table result (shown above the model's answer, like verified yes/no checks).
    Scalar results become one sentence; grouped/list results point at the table. None if nothing to state."""
    rows, spec = result.get("rows"), result.get("spec")
    if not rows or not spec:
        return None
    if spec.get("aggregate") != "list" and not spec.get("group_by") and len(rows) == 1:
        v = rows[0].get("value")
        if v is None:
            return None
        v = f"{v:,.0f}" if isinstance(v, (int, float)) and float(v).is_integer() else (f"{v:,.2f}" if isinstance(v, float) else v)
        return f"{describe(spec)[0].upper()}{describe(spec)[1:]}: {v}"
    total = result.get("total") or len(rows)
    n = (f"{total:,} rows, showing the first {len(rows)}" if total > len(rows) else
         f"{len(rows)} row{'s' if len(rows) != 1 else ''}")
    return f"{describe(spec)[0].upper()}{describe(spec)[1:]}: {n} (table {result.get('label', 'T')})"


def format_lookup(result, max_rows=30, label="T"):
    """Table result as a passage the answer model can cite as [T1], [T2] ..."""
    spec, rows = result["spec"], result["rows"]
    if spec.get("aggregate") != "list" and not spec.get("group_by") and len(rows) == 1:
        body = f"Result: {rows[0].get('value')}"
    else:
        lines = ["; ".join(f"{k}: {v}" for k, v in r.items() if k != "doc_id" and v not in (None, ""))
                 for r in rows[:max_rows]] or ["(no rows)"]
        body = "\n".join(lines) + (f"\n(+{len(rows) - max_rows} more rows)" if len(rows) > max_rows else "")
    total = result.get("total") or len(rows)
    size = (f"{total:,} rows in all; the first {len(rows)} are shown" if total > len(rows) else
            f"{len(rows)} row{'s' if len(rows) != 1 else ''}")
    return f"[{label}] Table lookup: {describe(spec)} ({size})\n{body}"
