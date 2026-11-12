"""Structured tables, catalog lookups and planner repairs (no Ollama). Run: .venv/bin/python -m pytest -q"""
import json
import sqlite3
import types

import pytest

from company_ai.core.access import User
from company_ai.query.catalog import LookupError_, build_sql, run_lookup
from company_ai.query.collections import COLLECTIONS, sources_for
from company_ai.query.planner import _date_range, clean_spec, identifiers, records_line, validate_plan
from company_ai.retrieval.retrieve import lance_sources, sql_sources
from company_ai.storage.tables import (_first_sentence, build_tables, fields, impact_of, inazuma_title, money, prio_of,
                               sev_of, state_of)

CEO = User("ceo@inazuma.com", "group", "", "emp_0000")
APEX = User("alex@apexathletics.com", "apex", "Engineering", "apex:Alex")
RW_ENG = User("eng@redwoodinference.com", "redwood", "Engineering", "rw_9")
RW_SALES = User("sales@redwoodinference.com", "redwood", "Sales", "rw_8")


def test_record_parsing_and_normalization():
    f = fields("id: 7\npriority: low\nIssue: Hi IT Team, I'm Ann Lee from Sales.\nVPN is down.\nemp_id: emp_0071")
    assert f["id"] == "7" and f["Issue"].endswith("VPN is down.") and f["emp_id"] == "emp_0071"
    assert money("₹1,099") == 1099 and money("$1,097,117") == 1097117 and money("64%") == 64 and money("") is None
    assert [sev_of(x) for x in ("Sev1", "SEV-1", "sev-2", "S2", "Critical", "weird")] == \
        ["sev1", "sev1", "sev2", "sev2", "sev1", None]
    assert [state_of(x) for x in ("In Progress", "Plned", "To Do", "Waiting on Customer", "Resolved", None)] == \
        ["in_progress", "not_started", "not_started", "waiting", "done", None]
    assert [prio_of(x) for x in ("P0", "P1", "high", "Urgent", "P3", "?")] == ["urgent", "high", "high", "urgent", "low", None]
    assert impact_of("internal teams only — delayed escalations") == "none" and impact_of("High") == "high"
    assert inazuma_title("Director of Engineering with 12+ years of experience") == "Director of Engineering"
    assert _first_sentence("Hello IT Team, I'm Ann Lee from Sales. I'm experiencing VPN issues today. Thanks!") == \
        "I'm experiencing VPN issues today."


def _store():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE documents (doc_id TEXT PRIMARY KEY, division TEXT, source_type TEXT, visibility TEXT,
            departments TEXT DEFAULT '[]', participants TEXT DEFAULT '[]', deleted INTEGER DEFAULT 0, metadata TEXT);
        CREATE TABLE document_body (doc_id TEXT PRIMARY KEY, text TEXT);
        CREATE TABLE employees (emp_id TEXT, name TEXT, email TEXT, division TEXT, department TEXT, title TEXT,
            level TEXT, reports_to TEXT, is_active INTEGER, source TEXT);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);""")
    lin = {"key": "ENG-1", "title": "Fix tables", "status": "In Progress", "priority": "P1", "assignee": "Liam Chen",
           "created_at": "2026-02-01", "labels": ["ui"]}
    jira = {"key": "INT-2", "summary": "Boot delay", "status": "Resolved", "priority": "P0", "severity": "SEV-1",
            "created_at": "2026-03-01"}
    deal = {"company_name": "Abbeygate", "stage": "procurement", "owner": "Jordan Myers",
            "estimated_arr_range": "150000-300000"}
    db.executemany("INSERT INTO documents VALUES (?,?,?,?,?,?,0,?)", [
        ("rw1", "redwood", "linear", "division", "[]", "[]", json.dumps(lin)),
        ("rw2", "redwood", "jira", "division", "[]", "[]", json.dumps(jira)),
        ("rw3", "redwood", "hubspot", "department", '["Sales"]', "[]", json.dumps(deal)),
        ("in1", "inazuma", "it_ticket", "division", "[]", "[]", None),
        ("in2", "inazuma", "sale", "division", "[]", "[]", None)])
    db.executemany("INSERT INTO document_body VALUES (?,?)", [
        ("in1", "id: 9\npriority: high\nraised_by_emp_id: emp_2\nassigned_date: 2019-05-01\nemp_id: emp_1\n"
                "Issue: Hi, I'm Bo Wu from HR. My email is locked.\nResolution: Unlocked."),
        ("in2", "product_id: B07JW9H4J1\ndiscounted_price: ₹399\nactual_price: ₹1,099\ndiscount_percentage: 64%\n"
                "customer_id: hungc\nDate_of_Purchase: 2021-02-06\nsales_record_id: 0")])
    db.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("emp_1", "Nisha Sinha", "nisha@inazuma.com", "inazuma", "Information Technology", None, "IT10", "emp_0000", 1, "x"),
        ("emp_2", "Bo Wu", "bo@inazuma.com", "inazuma", "HR", None, "HR9", "emp_1", 1, "x"),
        ("emp_0000", "Group CEO", "ceo@inazuma.com", "group", "", "Group CEO", None, None, 1, "x")])
    return types.SimpleNamespace(db=db)


def test_build_tables_from_documents(tmp_path):
    st = _store()
    counts = build_tables(st, raw_dir=str(tmp_path))  # no raw files: tables still build from documents
    assert counts == {"t_tickets": 3, "t_deals": 1, "t_sales": 1, "t_clients": 0, "t_people": 3}
    t = {r[0]: r[1:] for r in st.db.execute("SELECT key, state, is_open, priority, severity, assignee, reporter FROM t_tickets")}
    assert t["ENG-1"] == ("in_progress", 1, "high", None, "Liam Chen", None)
    assert t["INT-2"] == ("done", 0, "urgent", "sev1", None, None)
    assert t["9"] == ("done", 0, "high", None, "Nisha Sinha", "Bo Wu")  # emp ids resolved to names
    assert st.db.execute("SELECT arr_min, arr_max FROM t_deals").fetchone() == (150000, 300000)
    assert st.db.execute("SELECT price, list_price, discount_pct, date FROM t_sales").fetchone() == (399, 1099, 64, "2021-02-06")
    assert st.db.execute("SELECT manager FROM t_people WHERE emp_id='emp_2'").fetchone() == ("Nisha Sinha",)
    assert build_tables(st, raw_dir=str(tmp_path)) == counts  # rebuild is idempotent


def test_lookup_guards_and_access(tmp_path):
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    with pytest.raises(LookupError_):
        build_sql({"table": "documents", "filters": [], "aggregate": "count"}, CEO)
    with pytest.raises(LookupError_):
        build_sql({"table": "t_tickets", "filters": [{"column": "x; DROP TABLE t", "op": "=", "value": "1"}],
                   "aggregate": "count"}, CEO)
    with pytest.raises(LookupError_):
        build_sql({"table": "t_tickets", "filters": [], "aggregate": "sum", "metric": "salary"}, CEO)
    sql, params, _ = build_sql({"table": "t_tickets", "filters": [{"column": "title", "op": "contains", "value": "50%_"}],
                                "aggregate": "count"}, APEX)
    assert "JOIN documents d" in sql and "%50\\%\\_%" in params  # LIKE wildcards escaped; ACL joined
    count = lambda u, spec: run_lookup(st, u, spec)["rows"][0]["value"]
    allt = {"table": "t_tickets", "filters": [], "aggregate": "count"}
    assert count(CEO, allt) == 3 and count(APEX, allt) == 0 and count(RW_ENG, allt) == 2
    deals = {"table": "t_deals", "filters": [], "aggregate": "count"}
    assert count(RW_SALES, deals) == 1 and count(RW_ENG, deals) == 0  # department-visible deal
    people = {"table": "t_people", "filters": [], "aggregate": "count"}
    assert count(APEX, people) == 3  # the directory is group-readable
    by_year = run_lookup(st, CEO, {"table": "t_tickets", "filters": [], "group_by": "created_at:year", "aggregate": "count"})
    assert {r["created_at_year"]: r["value"] for r in by_year["rows"]} == {"2026": 2, "2019": 1}


def test_planner_repairs():
    spec, notes = clean_spec({"table": "t_people", "aggregate": "list", "filters": [
        {"column": "division", "op": "=", "value": "redwood"}, {"column": "division", "op": "=", "value": "apex"},
        {"column": "name", "op": "=", "value": "<name>"}, {"column": "salary", "op": ">", "value": "1"}]})
    assert spec["filters"] == [{"column": "division", "op": "in", "value": "redwood,apex"}]
    assert _date_range("2021") == ("2021-01-01", "2022-01-01") and _date_range("2026-12") == ("2026-12-01", "2027-01-01")
    spec, _ = clean_spec({"table": "t_sales", "aggregate": "count", "filters": [{"column": "date", "op": "=", "value": "2021-03-05"}]},
                         question="sales on 2021-03-05")
    assert spec["filters"] == [{"column": "date", "op": "=", "value": "2021-03-05"}]  # an exact date stays exact
    assert identifiers('status of ENG-21022 and "cost pulse" for bo@x.com') == ["ENG-21022", "bo@x.com", "cost pulse"]
    assert records_line({"spec": {"table": "t_tickets", "aggregate": "count", "group_by": None, "filters": [
        {"column": "division", "op": "=", "value": "redwood"}, {"column": "is_open", "op": "=", "value": "1"}]},
        "rows": [{"value": 3846}]}) == "Number of tickets where division is redwood, still open: 3,846"
    assert records_line({"spec": {"table": "t_sales", "aggregate": "list", "filters": []}, "rows": []}) is None


DOC_DEFAULTS = {"query": "", "collections": [], "division": "any", "time_window": "none", "sort": "relevance", "use_results_of": 0}
TABLE_DEFAULTS = {"table": "t_tickets", "filters": [], "group_by": None, "aggregate": "list", "metric": None, "order": "desc", "limit": 10}


def test_plan_validation():
    q = "what caused the latest sev1 incident at redwood? was a customer affected?"
    out = {"goal": "g", "main_question": "What caused it?", "yes_no": ["Was a customer affected?", "who fixed it?"], "steps": [
        dict(DOC_DEFAULTS, action="table", why="newest sev1", table="t_tickets", aggregate="list", order="desc", limit=1,
             group_by=None, metric=None, filters=[{"column": "severity", "op": "=", "value": "sev1"},
                                                  {"column": "bogus", "op": "=", "value": "x"}]),
        dict(TABLE_DEFAULTS, action="documents", why="its story", query="root cause", collections=["incidents", "nope"],
             division="redwood", time_window="recent", sort="newest", use_results_of=1),
        dict(TABLE_DEFAULTS, action="documents", why="bad ref", query="", use_results_of=5, **{k: v for k, v in DOC_DEFAULTS.items()
                                                                                             if k not in ("query", "use_results_of")}),
        dict(TABLE_DEFAULTS, action="documents", why="4th", **{k: v for k, v in DOC_DEFAULTS.items()})]}
    p = validate_plan(out, None, q)
    assert p["by"] == "llm" and len(p["steps"]) == 3 and "kept the first 3 of 4 steps" in p["notes"]
    t, d, d2 = p["steps"]
    assert t["spec"]["filters"] == [{"column": "severity", "op": "=", "value": "sev1"}] and t["spec"]["limit"] == 1
    assert d["collections"] == ["incidents"] and d["use_results_of"] == 1 and d["sort"] == "newest"
    assert d["time_window"] == "recent"  # "latest" is a relative time word
    assert d2["use_results_of"] == 0 and d2["query"] == q  # bad reference ignored; empty query -> question
    assert p["yes_no"] == ["Was a customer affected?"]  # "who fixed it?" is not yes/no
    # nothing usable -> one plain document search of the whole question, and the reason is recorded
    p = validate_plan({"steps": [dict(DOC_DEFAULTS, action="table", why="", **{k: v for k, v in TABLE_DEFAULTS.items() if k != "table"},
                                      table="t_secret")]}, None, "hello?")
    assert p["by"] == "fallback" and p["steps"][0]["query"] == "hello?" and any("t_secret" in n for n in p["notes"])
    # a stated date in the question beats a model's relative window
    p = validate_plan({"steps": [dict(TABLE_DEFAULTS, action="documents", why="", **dict(DOC_DEFAULTS, query="outage",
                                                                                         time_window="recent"))]},
                      None, "what happened in the Feb 12, 2026 outage?")
    assert p["steps"][0]["time_window"] == "none" and any("time window" in n for n in p["notes"])


def test_collections_and_source_filters():
    seen = set()
    for _, (_, members) in COLLECTIONS.items():
        for div, types in members.items():
            for t in types:
                assert (div, t) not in seen
                seen.add((div, t))
    src = sources_for(["incidents", "tickets"], "apex")
    assert ("apex", "incident_opened") in src and ("apex", "jira") in src and all(d == "apex" for d, _ in src)
    assert ("redwood", "jira") in sources_for(["tickets"], "any")
    assert lance_sources(None) is None and sql_sources(None) == ("", [])
    lf = lance_sources([("apex", "jira"), ("apex", "pr"), ("redwood", "slack")])
    assert lf == "(division = 'apex' AND source_type IN ('jira', 'pr')) OR (division = 'redwood' AND source_type IN ('slack'))"
    sql, params = sql_sources([("apex", "jira"), ("redwood", "slack")])
    assert sql.count("?") == len(params) == 4


def test_in_values_limits_and_totals(tmp_path):
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    spec, notes = clean_spec({"table": "t_tickets", "aggregate": "list", "filters": [
        {"column": "priority", "op": "in", "value": "urgent,P0,critical"}]}, st, "q")
    assert spec["filters"] == [{"column": "priority", "op": "=", "value": "urgent"}] and "not known" in notes[0]
    spec, notes = clean_spec({"table": "t_tickets", "aggregate": "list", "filters": [
        {"column": "severity", "op": "in", "value": "S1,critical"}]}, st, "q")
    assert spec["filters"] == [] and "dropped" in notes[0]  # several unknown alternatives are not ANDed text filters
    spec, notes = clean_spec({"table": "t_tickets", "aggregate": "list", "filters": [
        {"column": "priority", "op": "in", "value": "urgent,high"}]}, st, "q")
    assert spec["filters"] == [{"column": "priority", "op": "in", "value": "urgent,high"}] and notes == []
    plan = validate_plan({"goal": "g", "main_question": "m", "yes_no": [], "steps": [
        dict(DOC_DEFAULTS, action="table", why="w", table="t_tickets", filters=[], group_by=None, aggregate="list",
             metric=None, order="desc", limit=100)]}, st, "q")
    assert plan["steps"][0]["spec"]["limit"] == 50 and any("limit 100 -> 50" in n for n in plan["notes"])
    res = run_lookup(st, CEO, {"table": "t_tickets", "filters": [], "aggregate": "list", "limit": 1})
    assert res["capped"] and res["total"] == 3 and "3 rows, showing the first 1" in records_line(dict(res, label="T1"))
    lab = run_lookup(st, CEO, {"table": "t_tickets", "filters": [{"column": "labels", "op": "contains", "value": "ui"}],
                              "aggregate": "count"})
    assert lab["rows"][0]["value"] == 1  # labels are a filterable column


def test_filter_schema_allows_only_stored_values(tmp_path):
    import re as _re
    from company_ai.query.planner import filter_schema
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    items = filter_schema(st, "t_tickets")["properties"]["filters"]["items"]["anyOf"]
    pri = next(i for i in items if i["properties"]["column"].get("const") == "priority")["properties"]["value"]["pattern"]
    assert _re.fullmatch(pri, "urgent") and _re.fullmatch(pri, "urgent,high")
    assert not _re.fullmatch(pri, "P0") and not _re.fullmatch(pri, "it_request | Request | Bug")
    free = items[-1]["properties"]["column"]["enum"]
    assert "title" in free and "labels" in free and "priority" not in free


def test_reviewed_plan_round_trip(tmp_path):
    from company_ai.query.planner import plan_to_raw
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    raw = {"goal": "g", "main_question": "m", "yes_no": [], "steps": [
        dict(DOC_DEFAULTS, action="table", why="w", table="t_tickets", group_by=None, aggregate="list", metric=None,
             order="desc", limit=5, filters=[{"column": "priority", "op": "in", "value": "urgent,high"}]),
        dict(TABLE_DEFAULTS, action="documents", why="d", query="cause", collections=["tickets"], division="redwood",
             time_window="none", sort="relevance", use_results_of=1)]}
    once = validate_plan(raw, st, "q")
    twice = validate_plan(plan_to_raw(once), st, "q")
    assert twice["steps"] == once["steps"] and twice["notes"] == []
    edited = plan_to_raw(once); edited["steps"][0]["filters"].append({"column": "priority", "op": "=", "value": "P0"})
    again = validate_plan(edited, st, "q")  # a user's edit is checked like the model's output
    assert any("not a known value" in n or "not known" in n for n in again["notes"])


def test_make_chat_specs():
    from company_ai.query.llm import ClaudeCodeChat, OllamaChat, OpenAIChat, label, make_chat
    assert isinstance(make_chat("qwen2.5:7b"), OllamaChat) and make_chat("qwen2.5:7b").model == "qwen2.5:7b"
    assert make_chat("ollama:llama3.2:3b").model == "llama3.2:3b"
    c = make_chat("claude:sonnet"); assert isinstance(c, ClaudeCodeChat) and label(c) == "claude:sonnet"
    o = make_chat("openai:deepseek-v4-flash@http://spark:8000/v1")
    assert isinstance(o, OpenAIChat) and o.model == "deepseek-v4-flash" and o.url == "http://spark:8000/v1"


def test_or_group_alternatives(tmp_path):
    from company_ai.query.planner import describe
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    sql, params, _ = build_sql({"table": "t_tickets", "aggregate": "count", "filters": [
        {"column": "priority", "op": "=", "value": "urgent"},
        {"column": "issue_type", "op": "=", "value": "Bug", "or_group": 1},
        {"column": "labels", "op": "contains", "value": "bug", "or_group": 1}]}, CEO)
    assert "(lower(t.priority) = lower(?)) AND ((lower(t.issue_type) = lower(?)) OR (t.labels LIKE ? ESCAPE" in sql
    assert params[:3] == ["urgent", "Bug", "%bug%"]
    either = run_lookup(st, CEO, {"table": "t_tickets", "aggregate": "count", "filters": [
        {"column": "labels", "op": "contains", "value": "ui", "or_group": 1},
        {"column": "title", "op": "contains", "value": "zzz-none", "or_group": 1}]})
    assert either["rows"][0]["value"] == 1  # OR, not AND
    spec, notes = clean_spec({"table": "t_tickets", "aggregate": "list", "filters": [
        {"column": "priority", "op": "=", "value": "P0", "or_group": 2},
        {"column": "labels", "op": "contains", "value": "bug", "or_group": 2}]}, st, "q")
    assert spec["filters"] == [{"column": "labels", "op": "contains", "value": "bug"}] and "not known" in notes[0]
    spec, _ = clean_spec({"table": "t_tickets", "aggregate": "list", "filters": [
        {"column": "issue_type", "op": "=", "value": "Bug", "or_group": 1},
        {"column": "labels", "op": "contains", "value": "bug", "or_group": 1}]}, None, "q")
    assert [f.get("or_group") for f in spec["filters"]] == [1, 1]
    assert describe(dict(spec, table="t_tickets")).startswith("tickets where (issue_type is Bug or labels contains bug)")


def test_max_used_by_later_step_becomes_top_record(tmp_path):
    st = _store(); build_tables(st, raw_dir=str(tmp_path))
    raw = {"goal": "g", "main_question": "m", "yes_no": [], "steps": [
        dict(DOC_DEFAULTS, action="table", why="w", table="t_deals", filters=[], group_by=None, aggregate="max",
             metric="arr_max", order="desc", limit=10),
        dict(DOC_DEFAULTS, action="documents", why="w", query="calls", collections=["meetings"], use_results_of=1)]}
    plan = validate_plan(raw, st, "q")
    sp = plan["steps"][0]["spec"]
    assert (sp["aggregate"], sp["metric"], sp["order"], sp["limit"]) == ("list", "arr_max", "desc", 1)
    assert any("max of arr_max -> the record with the highest arr_max" in n for n in plan["notes"])
    raw["steps"] = raw["steps"][:1]  # nobody reads the record: a plain max stays a max
    assert validate_plan(raw, st, "q")["steps"][0]["spec"]["aggregate"] == "max"


def test_record_fields_line_for_yes_no_checks():
    from company_ai.query.answer import record_fields, quote_in
    row = {"doc_id": "d1", "key": "INT-9821", "title": "Latency spike", "severity": "sev1", "priority": "urgent",
           "due_date": None, "labels": '["latency", "5xx"]'}
    line = record_fields(row, "T1")
    assert line == "Record fields (table T1): key: INT-9821; severity: sev1; priority: urgent; labels: latency, 5xx\n"
    assert quote_in("key: INT-9821; severity: sev1", line + "ticket text") and record_fields(None, "T1") == ""
