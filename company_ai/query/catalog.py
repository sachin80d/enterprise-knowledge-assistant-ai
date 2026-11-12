"""Data catalog + safe structured lookups (N38).

The planner model sees `catalog_text()` and may answer with a *lookup spec* (JSON, never SQL):

    {"table": "t_tickets", "filters": [{"column": "state", "op": "=", "value": "open"}],
     "group_by": "priority", "aggregate": "count", "metric": null, "order": "desc", "limit": 20}

`run_lookup()` checks every name against the catalog, builds parameterized SQL, and applies the
caller's document access (rows inherit their source document's ACL; t_people is the group directory).
The model never writes SQL, so it cannot reach other tables, other columns, or skip access checks.
"""
import re
import sqlite3
import time

from company_ai.core.access import sql_filter

MAX_ROWS = 50        # rows for lists
MAX_GROUPS = 300     # groups for per-X counts (e.g. every job title)
OPS = {"=": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">=", "contains": "LIKE", "in": "IN"}
AGGS = ("list", "count", "sum", "avg", "min", "max")

# table -> (what it is, {column: description}, [low-cardinality columns whose values are shown])
TABLES = {
    "t_tickets": ("Work items / issues / tickets: Redwood Linear + Jira, Apex Jira, Inazuma IT helpdesk tickets.", {
        "division": "firm",
        "system": "the tool the ticket lives in (linear, jira, it = Inazuma IT helpdesk)",
        "key": "ticket id / issue key, e.g. ENG-21022, INT-9821, HR-101",
        "title": "one-line summary",
        "issue_type": "kind of work item (each tool has its own names)",
        "status": "the tool's own status text (use state for lifecycle questions)",
        "state": "lifecycle stage, normalized across tools",
        "is_open": "1 = open / unresolved / active (any state except done), 0 = done",
        "priority": "how urgent the work is, normalized across tools (urgent = highest)",
        "severity": "how bad an incident/problem is, normalized; sev0 = worst, then sev1, sev2, sev3 (mostly Redwood Jira)",
        "assignee": "person name",
        "reporter": "person name",
        "team": "team name",
        "project": "project name",
        "created_at": "YYYY-MM-DD",
        "updated_at": "YYYY-MM-DD",
        "due_date": "YYYY-MM-DD",
        "customer_impact": "how much customers were affected",
        "labels": "free-form tags from Jira and Linear, as a list (e.g. topic, component, kind of work). Linear tickets "
                  "have no issue_type, so their kind of work (bug, feature, incident ...) shows only here; use op contains",
    }, ["division", "system", "state", "is_open", "priority", "severity", "issue_type", "team", "customer_impact"]),
    "t_deals": ("Redwood sales pipeline: one row per prospect/customer company in HubSpot.", {
        "company": "company name",
        "stage": "pipeline stage",
        "owner": "account executive name",
        "se": "sales engineer name",
        "csm": "customer success manager name",
        "tier": "account tier",
        "industry": "industry",
        "region": "HQ region",
        "arr_min": "estimated ARR lower bound, USD",
        "arr_max": "estimated ARR upper bound, USD",
        "close_month": "forecast close month YYYY-MM",
        "last_activity_at": "YYYY-MM-DD",
        "products": "JSON list of products of interest",
        "competitors": "JSON list of competitors in the deal",
    }, ["stage", "tier", "industry", "region"]),
    "t_sales": ("Inazuma retail sales: one row per purchase.", {
        "product_id": "product id (ASIN-like, e.g. B07JW9H4J1)",
        "customer_id": "customer id",
        "price": "paid price, INR",
        "list_price": "list price, INR",
        "discount_pct": "discount percent",
        "date": "purchase date YYYY-MM-DD",
    }, []),
    "t_clients": ("Inazuma B2B clients and their proof-of-concept status.", {
        "name": "client business name",
        "industry": "industry",
        "business_type": "kind of client business",
        "contact_name": "client contact person",
        "monthly_revenue": "USD per month",
        "onboarding_date": "YYYY-MM-DD",
        "poc_product": "product in proof of concept",
        "poc_status": "proof-of-concept status",
        "rep": "Inazuma employee who owns the client",
    }, ["industry", "business_type", "poc_status"]),
    "t_people": ("Group employee directory (all three firms): who works where, titles, managers.", {
        "name": "full name (Apex: first name only)",
        "email": "work email",
        "division": "firm",
        "department": "department",
        "title": "job title (none for Apex)",
        "level": "Inazuma level code, e.g. EN14",
        "manager": "manager's name",
        "skills": "comma-separated skills (Inazuma)",
        "active": "1 = current employee, 0 = left",
    }, ["division", "department"]),
}
# how each category value was spelled in the source tool: (table, column) -> raw column (shown as "stored from")
RAW_OF = {("t_tickets", "state"): "status", ("t_tickets", "priority"): "priority_raw",
          ("t_tickets", "severity"): "severity_raw"}
# category columns whose values differ per firm / per tool: shown split by that column
SPLIT_BY = {("t_people", "department"): "division", ("t_tickets", "issue_type"): "system",
            ("t_tickets", "team"): "division"}
# what a list returns besides the filtered/sorted columns: enough to recognise each record
LIST_COLUMNS = {
    "t_tickets": ["division", "system", "key", "title", "state", "priority", "severity", "created_at"],
    "t_deals": ["company", "stage", "owner", "tier", "region", "arr_min", "arr_max", "close_month"],
    "t_sales": ["product_id", "customer_id", "price", "list_price", "discount_pct", "date"],
    "t_clients": ["name", "industry", "business_type", "monthly_revenue", "poc_status", "onboarding_date", "rep"],
    "t_people": ["name", "division", "department", "title", "manager", "email"],
}
DEFAULT_SORT = {"t_tickets": "created_at", "t_deals": "last_activity_at", "t_sales": "date",
                "t_clients": "onboarding_date", "t_people": "name"}
DIRECTORY = {"t_people"}  # group-readable, no per-row document
TEXT_COLUMN = {"t_tickets": "title", "t_deals": "company", "t_sales": "product_id", "t_clients": "name",
               "t_people": "name"}  # where an unrecognized category value is searched instead
DATE_COLUMNS = {"created_at", "updated_at", "due_date", "date", "onboarding_date", "last_activity_at", "close_month"}


def values(store, table, column, n=15):
    """Plain distinct values (most common first), for validating a plan's filter values."""
    try:
        return [r[0] for r in store.db.execute(
            f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL AND {column} != '' "
            f"GROUP BY 1 ORDER BY count(*) DESC LIMIT {int(n)}")]
    except sqlite3.Error:
        return []


def _values(store, table, column, n):
    """Most common values, case variants folded ("Task" / "task" -> "Task (also task)")."""
    out = []
    for vals in store.db.execute(
            f"SELECT group_concat(DISTINCT {column}) FROM {table} WHERE {column} IS NOT NULL AND {column} != '' "
            f"GROUP BY lower({column}) ORDER BY count(*) DESC LIMIT {int(n)}"):
        vs = str(vals[0]).split(",")
        out.append(vs[0] + (f" (also {', '.join(vs[1:])})" if len(vs) > 1 else ""))
    return out


def values_text(store, table, column, n=15):
    """Planner-facing values of a category column, with the source tools' own spellings where they differ."""
    try:
        if (table, column) in RAW_OF:
            raw = RAW_OF[(table, column)]
            parts = []
            for v, src in store.db.execute(
                    f"SELECT lower({column}), group_concat(DISTINCT division || ' ' || system || ': ' || {raw}) "
                    f"FROM {table} WHERE {column} IS NOT NULL AND {column} != '' GROUP BY 1 ORDER BY count(*) DESC"):
                by = {}
                for x in (src or "").split(","):
                    tool, _, spelled = x.partition(": ")
                    by.setdefault(tool, []).append(spelled)
                parts.append(f"{v} (stored from " + "; ".join(f"{t}: {', '.join(sorted(set(w)))}" for t, w in by.items()) + ")")
            return "; ".join(parts)
        if (table, column) in SPLIT_BY:
            by = SPLIT_BY[(table, column)]
            parts = []
            for k, in store.db.execute(f"SELECT DISTINCT {by} FROM {table} WHERE {by} IS NOT NULL ORDER BY 1"):
                vs = [r[0] for r in store.db.execute(
                    f"SELECT {column} FROM {table} WHERE {by} = ? AND {column} IS NOT NULL AND {column} != '' "
                    f"GROUP BY 1 ORDER BY count(*) DESC LIMIT {int(n)}", (k,))]
                if vs:
                    parts.append(f"{k}: {', '.join(vs)}")
            return " | ".join(parts)
        return ", ".join(map(str, _values(store, table, column, n)))
    except sqlite3.Error:
        return ""


def catalog_text(store, tables=None, with_values=True):
    """Compact catalog for the planner prompts: tables, columns, and the real values of category columns.
    tables: only these tables (the filter step sees one); with_values=False: names and descriptions only (routing)."""
    out = []
    for t, (what, cols, cats) in TABLES.items():
        if tables is not None and t not in tables:
            continue
        out.append(f"TABLE {t}: {what}")
        for c, d in cols.items():
            v = values_text(store, t, c) if (with_values and c in cats) else ""
            out.append(f"  - {c}: {d}" + (f". Values: {v}" if v else ""))
    return "\n".join(out)


LOOKUP_SCHEMA = {
    "type": "object",
    "properties": {
        "table": {"type": "string", "enum": list(TABLES)},
        "filters": {"type": "array", "items": {"type": "object", "properties": {
            "column": {"type": "string"}, "op": {"type": "string", "enum": list(OPS)},
            "value": {"type": "string"}}, "required": ["column", "op", "value"]}},
        "group_by": {"type": ["string", "null"]},
        "aggregate": {"type": "string", "enum": list(AGGS)},
        "metric": {"type": ["string", "null"]},
        "order": {"type": "string", "enum": ["asc", "desc"]},
        "limit": {"type": "integer"},
    },
    "required": ["table", "filters", "aggregate"],
}


class LookupError_(ValueError):
    pass


def _col(table, c, what="column"):
    if c not in TABLES[table][1]:
        raise LookupError_(f"unknown {what} {c!r} for {table}")
    return f"t.{c}"


def _or_group(f):
    try:
        return max(0, int(f.get("or_group") or 0))
    except (TypeError, ValueError):
        return 0


def _condition(table, f):
    """One filter -> (sql, params), or None for an empty value. Raises LookupError_ on an unknown column/op."""
    col, op, val = _col(table, f.get("column")), OPS.get(f.get("op")), f.get("value")
    if op is None:
        raise LookupError_(f"unknown op {f.get('op')!r}")
    if val is None or str(val).strip() == "":
        return None
    if op == "LIKE":
        return f"{col} LIKE ? ESCAPE '\\'", ["%" + re.sub(r"([%_\\])", r"\\\1", str(val)) + "%"]
    if op == "IN":
        vals = [v.strip() for v in str(val).split(",") if v.strip()][:20]
        return f"lower({col}) IN ({','.join('?' * len(vals))})", [v.lower() for v in vals]
    if op in ("=", "!="):
        return f"lower({col}) {op} lower(?)", [str(val)]  # categories differ in case across systems
    return f"{col} {op} ?", [_num(val)]


def build_sql(spec, user):
    """Validate a lookup spec and return (sql, params, shown_columns). Raises LookupError_ on anything unknown."""
    table = spec.get("table")
    if table not in TABLES:
        raise LookupError_(f"unknown table {table!r}")
    cols = TABLES[table][1]
    where, params, groups = [], [], {}
    for f in spec.get("filters") or []:
        cond = _condition(table, f)
        if cond is None:
            continue
        g = _or_group(f)
        if g:  # K25: filters sharing an or_group are alternatives ("issue_type = Bug OR labels contains bug")
            groups.setdefault(g, []).append(cond)
        else:
            where.append(cond[0])
            params += cond[1]
    for g in sorted(groups):
        where.append(" OR ".join(f"({c})" for c, _ in groups[g]))
        params += [x for _, ps in groups[g] for x in ps]
    join = ""
    if table not in DIRECTORY:
        acl, acl_params = sql_filter(user)
        join = " JOIN documents d ON d.doc_id = t.doc_id"
        where.append(acl)
        params += acl_params
    agg = spec.get("aggregate") or "list"
    if agg not in AGGS:
        raise LookupError_(f"unknown aggregate {agg!r}")
    metric = spec.get("metric")
    group = spec.get("group_by")
    order = "ASC" if spec.get("order") == "asc" else "DESC"
    limit = max(1, min(int(spec.get("limit") or 20), MAX_ROWS))
    wsql = (" WHERE " + " AND ".join(f"({w})" for w in where)) if where else ""
    if agg == "list":
        sort = metric or DEFAULT_SORT[table]
        used = [f.get("column") for f in spec.get("filters") or []] + [sort]
        shown = list(dict.fromkeys(c for c in LIST_COLUMNS[table] + used if c in cols))
        sel = ", ".join(f"t.{c}" for c in shown)
        okey = _col(table, sort)
        if sort not in DATE_COLUMNS and not metric:
            order = "ASC"  # a default sort on a name is alphabetical
        sql = f"SELECT t.doc_id AS doc_id, {sel} FROM {table} t{join}{wsql} ORDER BY {okey} {order} LIMIT {limit}"
        if table in DIRECTORY:
            sql = f"SELECT {sel} FROM {table} t{wsql} ORDER BY {okey} {order} LIMIT {limit}"
        return sql, params, shown
    if agg == "count":
        val = "count(*)"
    else:
        if not metric:
            raise LookupError_(f"{agg} needs a metric column")
        val = f"{agg}({_col(table, metric, 'metric')})"
    if group:
        base, _, bucket = group.partition(":")  # "date:year" / "created_at:month" -> date buckets
        g = _col(table, base, "group_by")
        if bucket:
            if base not in DATE_COLUMNS or bucket not in ("year", "month"):
                raise LookupError_(f"bad bucket {group!r}")
            g = f"substr({g}, 1, {4 if bucket == 'year' else 7})"
        group = group.replace(":", "_")
        sql = (f"SELECT coalesce({g}, '(none)') AS {group}, {val} AS value FROM {table} t{join}{wsql} "
               f"GROUP BY 1 ORDER BY value {order} LIMIT {MAX_GROUPS}")  # the model's default limit would cut groups
        return sql, params, [group, "value"]
    return f"SELECT {val} AS value FROM {table} t{join}{wsql}", params, ["value"]


def _num(v):
    try:
        return float(v) if re.fullmatch(r"-?\d+(\.\d+)?", str(v).strip()) else str(v)
    except ValueError:
        return str(v)


def run_lookup(store, user, spec):
    """-> {"spec", "sql", "columns", "rows", "ms"} or {"spec", "error"}."""
    try:
        sql, params, shown = build_sql(spec, user)
    except (LookupError_, TypeError, ValueError) as e:
        return {"spec": spec, "error": str(e)}
    t = time.perf_counter()
    try:
        cur = store.db.execute(sql, params)
    except sqlite3.Error as e:  # e.g. tables not built yet (scripts/ingest/build_tables.py)
        return {"spec": spec, "sql": sql, "error": f"{type(e).__name__}: {e}"}
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    cap = re.search(r"LIMIT (\d+)$", sql)
    capped = bool(cap) and len(rows) == int(cap.group(1))
    total = len(rows)
    if capped and (spec.get("aggregate") or "list") == "list":  # say "50 of 40,440", not just "50"
        csql, cparams, _ = build_sql(dict(spec, aggregate="count", group_by=None, metric=None), user)
        total = store.db.execute(csql, cparams).fetchone()[0]
    return {"spec": spec, "sql": sql, "columns": names, "rows": rows, "capped": capped, "total": total,
            "ms": (time.perf_counter() - t) * 1000}
