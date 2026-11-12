"""Structured tables derived from documents (N37).

Every row points back to the document it came from (doc_id), so access is the document's access:
callers join `documents d ON d.doc_id = t.doc_id` and apply access.sql_filter(user). The tables are
derived data — `build_tables(store)` drops and rebuilds them from documents + document_body, so they
can never drift from the source of truth.

    t_tickets  Redwood Linear + Jira issues, Inazuma IT tickets
    t_deals    Redwood HubSpot companies/deals
    t_sales    Inazuma sales records
    t_clients  Inazuma B2B clients
    t_people   group directory: name, email, division, department, title, level, manager, skills, active.
               Directory facts only (no salary / ratings / leave — those stay in hr_records). It has no
               doc_id: the directory is readable by everyone in the group (D34).

Extra raw inputs (read as data only): Inazuma employees.json for job titles and skills, Apex
simulation_snapshot.json for Jira fields. Rows whose document does not exist are skipped.
"""
import json
import os
import re

TABLE_VERSION = "t3"  # t3: severity_raw (the tool's own spelling, shown to the planner)

SCHEMA = {
    "t_tickets": """doc_id TEXT PRIMARY KEY, division TEXT, system TEXT, key TEXT, title TEXT, issue_type TEXT,
        status TEXT, state TEXT, is_open INTEGER, priority TEXT, priority_raw TEXT, severity TEXT, severity_raw TEXT, assignee TEXT, reporter TEXT, team TEXT, project TEXT,
        created_at TEXT, updated_at TEXT, due_date TEXT, customer_impact TEXT, labels TEXT""",
    "t_deals": """doc_id TEXT PRIMARY KEY, division TEXT, company TEXT, domain TEXT, stage TEXT, owner TEXT,
        se TEXT, csm TEXT, tier TEXT, industry TEXT, region TEXT, employees TEXT, arr_min INTEGER,
        arr_max INTEGER, close_month TEXT, created_at TEXT, updated_at TEXT, last_activity_at TEXT,
        products TEXT, competitors TEXT, use_cases TEXT""",
    "t_sales": """doc_id TEXT PRIMARY KEY, division TEXT, sales_record_id TEXT, product_id TEXT, customer_id TEXT,
        price REAL, list_price REAL, discount_pct REAL, date TEXT""",
    "t_clients": """doc_id TEXT PRIMARY KEY, division TEXT, client_id TEXT, name TEXT, industry TEXT,
        business_type TEXT, contact_name TEXT, monthly_revenue REAL, onboarding_date TEXT, poc_product TEXT,
        poc_status TEXT, rep TEXT""",
    "t_people": """emp_id TEXT PRIMARY KEY, name TEXT, email TEXT, division TEXT, department TEXT, title TEXT,
        level TEXT, manager TEXT, manager_id TEXT, skills TEXT, active INTEGER, source TEXT""",
}
RAW_INAZUMA_EMP = "enterprisebench/repo/Human_Resource_Management/Employees/employees.json"
RAW_APEX_SNAPSHOT = "orgforge/supplemental/simulation_snapshot.json"
INDEXES = [
    "CREATE INDEX t_tickets_st ON t_tickets(division, state, priority)",
    "CREATE INDEX t_tickets_as ON t_tickets(assignee)",
    "CREATE INDEX t_tickets_key ON t_tickets(key)",
    "CREATE INDEX t_deals_stage ON t_deals(stage, owner)",
    "CREATE INDEX t_deals_company ON t_deals(company)",
    "CREATE INDEX t_sales_cust ON t_sales(customer_id, date)",
    "CREATE INDEX t_sales_prod ON t_sales(product_id)",
    "CREATE INDEX t_people_div ON t_people(division, department)",
    "CREATE INDEX t_people_name ON t_people(name)",
    "CREATE INDEX t_people_mgr ON t_people(manager_id)",
]

FIELD = re.compile(r"^([A-Za-z_][A-Za-z0-9_ ]{0,40}):\s?(.*)$")


def fields(text):
    """'key: value' lines of a flattened record -> dict (a value runs until the next key line)."""
    out, key = {}, None
    for line in text.splitlines():
        m = FIELD.match(line)
        if m:
            key = m.group(1).strip()
            out[key] = m.group(2).strip()
        elif key:
            out[key] += "\n" + line
    return out


def money(s):
    """'₹1,099' / '$1,097,117' / '64%' -> float; None when there is no number."""
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s or "")
    return float(m.group().replace(",", "")) if m else None


def arr_range(s):
    """'150000-300000' / '1000000+' -> (min, max)."""
    nums = [int(x) for x in re.findall(r"\d+", (s or "").replace(",", ""))]
    if not nums:
        return None, None
    return nums[0], (nums[1] if len(nums) > 1 else None)


def as_list(v):
    return json.dumps(v if isinstance(v, list) else ([v] if v else []))


INTRO = re.compile(r"^(hi|hello|dear|thanks)\b|^(i'm|i am|this is|my name is)\s+[A-Z][\w.' -]*\s+(from|in|with)\b", re.I)
PROBLEM = re.compile(r"issue|problem|unable|can't|cannot|error|fail|not working|experienc|trouble|locked|slow|access", re.I)


def _first_sentence(s, n=140):
    """The sentence that states the problem (skipping greetings and 'I'm X from Y' introductions)."""
    s = re.sub(r"^(hi|hello|dear)\b[^,.!]*[,.!]\s*", "", (s or "").strip(), flags=re.I)
    parts = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s) if x.strip()]
    rest = [x for x in parts if not INTRO.match(x)] or parts or [""]
    return next((x for x in rest if PROBLEM.search(x)), rest[0])[:n]


STATE = [  # normalized lifecycle state; "open" in questions means is_open = 1 (anything not done)
    ("done", re.compile(r"done|resolved|closed|complete|cancel|solved", re.I)),
    ("blocked", re.compile(r"blocked", re.I)),
    ("waiting", re.compile(r"waiting", re.I)),
    ("in_progress", re.compile(r"progress|review|triage", re.I)),
    ("not_started", re.compile(r"new|open|plann?ed|plned|backlog|to ?do", re.I)),
]
PRIO = {"p0": "urgent", "urgent": "urgent", "critical": "urgent", "p1": "high", "high": "high",
        "p2": "medium", "medium": "medium", "normal": "medium", "p3": "low", "p4": "low", "low": "low"}


def prio_of(v):
    """P0..P4 / Urgent / High / ... -> urgent | high | medium | low."""
    return PRIO.get((v or "").strip().lower())


def sev_of(v):
    """'Sev1' / 'SEV-1' / 'sev-1' / 'S1' -> 'sev1'; 'Critical' -> 'sev1', 'high' -> 'sev2'; else None."""
    v = (v or "").strip().lower()
    m = re.fullmatch(r"s(?:ev)?[\s_-]?(\d)", v)
    if m:
        return f"sev{m.group(1)}"
    return {"critical": "sev1", "high": "sev2", "medium": "sev3", "low": "sev4"}.get(v)


def impact_of(v):
    """Free-text customer impact -> high | medium | low | none (first word that matches)."""
    m = re.search(r"\b(high|medium|low|none|internal)", (v or "").lower())
    return None if not m else ("none" if m.group(1) == "internal" else m.group(1))


def _open(state):
    return None if state is None else int(state != "done")


def state_of(status):
    for name, rx in STATE:
        if status and rx.search(status):
            return name
    return None


def _load(raw_dir, rel):
    path = os.path.join(raw_dir, rel)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def inazuma_title(experience):
    """'Director of Engineering with 12+ years of ...' -> 'Director of Engineering'."""
    t = re.split(r"\s+with\s+|[,.;]", (experience or "").strip(), maxsplit=1)[0].strip()
    return t if 0 < len(t) <= 60 else None


def _people(db, raw_dir):
    inz = {r.get("emp_id"): r for r in (_load(raw_dir, RAW_INAZUMA_EMP) or [])}
    names = dict(db.execute("SELECT emp_id, name FROM employees"))
    for emp_id, name, email, div, dept, title, level, mgr, active, src in db.execute(
            "SELECT emp_id, name, email, division, department, title, level, reports_to, is_active, source FROM employees"):
        raw = inz.get(emp_id, {})
        yield "t_people", dict(
            emp_id=emp_id, name=name, email=email, division=div, department=dept,
            title=title or inazuma_title(raw.get("Experience")), level=level or None,
            manager=names.get(mgr), manager_id=mgr, skills=raw.get("skills"), active=active, source=src)


def _apex_tickets(db, raw_dir):
    snap = _load(raw_dir, RAW_APEX_SNAPSHOT) or {}
    have = {r[0] for r in db.execute("SELECT doc_id FROM documents WHERE deleted = 0 AND division = 'apex'")}
    for t in snap.get("jira_tickets") or []:
        doc_id = f"apex-{t.get('id')}"
        if doc_id not in have:
            continue
        yield "t_tickets", dict(
            doc_id=doc_id, division="apex", system="jira", key=t.get("id"), title=t.get("title"),
            issue_type=t.get("type"), status=t.get("status"), state=state_of(t.get("status")),
            is_open=_open(state_of(t.get("status"))), priority=prio_of(t.get("priority")),
            priority_raw=t.get("priority"), severity=None, severity_raw=None, assignee=t.get("assignee"), reporter=None,
            team=None, project=(t.get("id") or "").split("-")[0] or None,
            created_at=(t.get("created_at") or "")[:10] or None, updated_at=(t.get("updated_at") or "")[:10] or None,
            due_date=None, customer_impact=None, labels="[]")


def _rows(store, raw_dir):
    db = store.db
    yield from _people(db, raw_dir)
    yield from _apex_tickets(db, raw_dir)
    names = dict(db.execute("SELECT emp_id, name FROM employees"))
    meta_rows = db.execute(
        "SELECT doc_id, division, source_type, metadata FROM documents WHERE deleted = 0 AND division = 'redwood' "
        "AND source_type IN ('linear', 'jira', 'hubspot') AND metadata IS NOT NULL")
    for doc_id, div, src, meta in meta_rows:
        try:
            m = json.loads(meta)
        except ValueError:
            continue
        if src in ("linear", "jira"):
            yield "t_tickets", dict(
                doc_id=doc_id, division=div, system=src, key=m.get("key"),
                title=m.get("title") or m.get("summary"), issue_type=m.get("issue_type"),
                status=m.get("status"), state=state_of(m.get("status")), is_open=_open(state_of(m.get("status"))),
                priority=prio_of(m.get("priority")), priority_raw=m.get("priority"), severity=sev_of(m.get("severity")), severity_raw=m.get("severity"),
                assignee=m.get("assignee"), reporter=m.get("reporter") or m.get("creator"),
                team=m.get("team"), project=m.get("project"), created_at=m.get("created_at"),
                updated_at=m.get("updated_at"), due_date=m.get("due_date") or m.get("sla_due_at"),
                customer_impact=impact_of(m.get("customer_impact")), labels=as_list(m.get("labels")))
        else:
            lo, hi = arr_range(m.get("estimated_arr_range"))
            yield "t_deals", dict(
                doc_id=doc_id, division=div, company=m.get("company_name"), domain=m.get("company_domain"),
                stage=m.get("stage"), owner=m.get("owner"), se=m.get("se_assigned"), csm=m.get("csm_assigned"),
                tier=m.get("account_tier"), industry=m.get("industry"), region=m.get("hq_region"),
                employees=m.get("employee_count_range"), arr_min=lo, arr_max=hi,
                close_month=m.get("forecast_close_month"), created_at=m.get("created_at"),
                updated_at=m.get("updated_at"), last_activity_at=m.get("last_activity_at"),
                products=as_list(m.get("interested_products")), competitors=as_list(m.get("competitors")),
                use_cases=as_list(m.get("use_cases")))
    body_rows = db.execute(
        "SELECT d.doc_id, d.source_type, b.text FROM documents d JOIN document_body b USING (doc_id) "
        "WHERE d.deleted = 0 AND d.division = 'inazuma' AND d.source_type IN ('it_ticket', 'sale', 'client')")
    for doc_id, src, text in body_rows:
        f = fields(text)
        if src == "it_ticket":
            yield "t_tickets", dict(
                doc_id=doc_id, division="inazuma", system="it", key=f.get("id"),
                title=_first_sentence(f.get("Issue")), issue_type="it_request",
                status="resolved" if f.get("Resolution") else "open",
                state="done" if f.get("Resolution") else "not_started", is_open=0 if f.get("Resolution") else 1,
                priority=prio_of(f.get("priority")), priority_raw=f.get("priority"),
                severity=None, severity_raw=None, assignee=names.get(f.get("emp_id"), f.get("emp_id")),
                reporter=names.get(f.get("raised_by_emp_id"), f.get("raised_by_emp_id")), team="Information Technology",
                project=None, created_at=f.get("assigned_date"), updated_at=None, due_date=None,
                customer_impact=None, labels="[]")
        elif src == "sale":
            yield "t_sales", dict(
                doc_id=doc_id, division="inazuma", sales_record_id=f.get("sales_record_id"),
                product_id=f.get("product_id"), customer_id=f.get("customer_id"),
                price=money(f.get("discounted_price")), list_price=money(f.get("actual_price")),
                discount_pct=money(f.get("discount_percentage")), date=f.get("Date_of_Purchase"))
        else:
            yield "t_clients", dict(
                doc_id=doc_id, division="inazuma", client_id=f.get("client_id"), name=f.get("business_name"),
                industry=f.get("industry"), business_type=f.get("business_type"),
                contact_name=f.get("contact_person_name"), monthly_revenue=money(f.get("monthly_revenue")),
                onboarding_date=f.get("onboarding_date"), poc_product=f.get("current_POC_product"),
                poc_status=f.get("POC_status"),
                rep=names.get(f.get("business_representative_employee"), f.get("business_representative_employee")))


def build_tables(store, raw_dir="data/raw"):
    """Drop and rebuild every t_* table in one transaction. Returns {table: rows}."""
    db, counts, batch = store.db, {t: 0 for t in SCHEMA}, {t: [] for t in SCHEMA}
    rows = list(_rows(store, raw_dir))  # read fully before writing (same connection)
    with db:
        for t, cols in SCHEMA.items():
            db.execute(f"DROP TABLE IF EXISTS {t}")
            db.execute(f"CREATE TABLE {t} ({cols})")
        for ix in INDEXES:
            db.execute(ix)
        for t, r in rows:
            batch[t].append(r)
        for t, rs in batch.items():
            if rs:
                cols = list(rs[0])
                db.executemany(f"INSERT OR REPLACE INTO {t} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                               [[r[c] for c in cols] for r in rs])
            counts[t] = len(rs)
        db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('table_version', ?)", (TABLE_VERSION,))
    return counts
