"""Document collections (N40): the document side of the planner's catalog.

Every (division, source_type) belongs to exactly one collection, so the planner can say "search incidents at
apex" without knowing ~70 raw source types. `collections_text(store)` adds live counts and date ranges, so the
model knows e.g. that Inazuma documents end in 2022 and Apex ones in March 2026.
"""
COLLECTIONS = {
    "tickets": ("Issue-tracker tickets as full documents (description, comments, updates). Same tickets as table "
                "t_tickets, but with the text: use it to read what a ticket says",
                {"redwood": ["jira", "linear"], "apex": ["jira", "jira_ticket_created", "ticket_progress",
                 "zd_ticket", "zd_ticket_opened", "zd_tickets_escalated", "zd_tickets_resolved", "ticket_completion_email"],
                 "inazuma": ["it_ticket"]}),
    "incidents": ("Incidents, alerts, escalations and postmortems: what broke, impact, cause, fix. Redwood incidents "
                  "are Jira tickets (INC-..., sev0-sev3) plus Slack #incidents threads",
                  {"apex": ["incident_opened", "incident_resolved", "postmortem_created", "datadog_alert",
                            "escalation_chain", "retrospective"]}),
    "chat": ("Team chat messages (Slack channels, direct chats, async questions)",
             {"redwood": ["slack"], "apex": ["slack", "async_question", "watercooler_chat"], "inazuma": ["chat"]}),
    "email": ("Emails: internal, customer, vendor and sales email",
              {"redwood": ["gmail"], "apex": ["email", "inbound_external_email", "sales_outbound_email",
               "customer_email_routed", "customer_reply_sent", "vendor_ack_sent", "vendor_email_routed",
               "hr_outbound_email", "email_dropped"], "inazuma": ["email"]}),
    "docs": ("Written documents: wiki pages, specs, design docs, plans, playbooks, policies",
             {"redwood": ["confluence", "google_drive"], "apex": ["confluence", "confluence_created", "design_discussion",
              "dept_plan", "dept_plan_reasoning", "dept_plan_created"], "inazuma": ["policy"]}),
    "meetings": ("Meeting transcripts and notes: customer calls, 1:1s, standups, sprint planning, mentoring",
                 {"redwood": ["fireflies"], "apex": ["zoom_transcript", "1on1", "standup", "sprint_planned",
                  "agenda_item_deferred", "mentoring"]}),
    "code": ("Code and pull requests",
             {"redwood": ["github"], "apex": ["pr", "pr_review"], "inazuma": ["github"]}),
    "crm": ("Customers and sales pipeline: deal records, accounts, touchpoints, opportunities, NPS. Same deals as "
            "table t_deals, with notes",
            {"redwood": ["hubspot"], "apex": ["crm_touchpoint", "sf_opp", "external_contact_summarized",
             "proactive_outreach_initiated", "nps_survey", "invoice"], "inazuma": ["client", "customer", "invoice"]}),
    "store": ("Inazuma's retail store: products, sales records, product reviews, Q&A forum, support chats",
              {"inazuma": ["product", "sale", "product_review", "qa_forum", "support_chat"]}),
    "people": ("People and HR: resumes, hires, departures, social posts",
               {"inazuma": ["resume", "social_post"], "apex": ["employee_hired", "employee_departed"]}),
    "activity": ("Apex work-activity log: day summaries, deep-work sessions, knowledge gaps, ownership claims, "
                 "feature-request notes",
                 {"apex": ["day_summary", "end_of_day", "deep_work_session", "knowledge_gap_detected", "org_collision",
                           "domain_ownership_claimed", "feature_request_fyi"]}),
}
DIVISIONS = ("redwood", "apex", "inazuma")


def sources_for(collections, division=None):
    """-> list of (division, source_type) pairs for the named collections, limited to one division if given."""
    out = []
    for name in collections or []:
        for div, types in COLLECTIONS[name][1].items():
            if division in (None, "any", div):
                out += [(div, t) for t in types]
    return out


_text_cache = {}


def _span(dates):
    """Typical date span (2nd..98th percentile, to month): a few far-off dates in the data must not read as 'recent'."""
    dates = sorted(d for d in dates if d)
    if not dates:
        return "undated"
    lo, hi = dates[int(len(dates) * 0.02)], dates[min(len(dates) - 1, int(len(dates) * 0.98))]
    return f"{lo[:7]}..{hi[:7]}"


def collections_text(store):
    """Planner context: each collection, what it holds, and per firm how many documents and which dates."""
    if id(store) in _text_cache:
        return _text_cache[id(store)]
    dates = {}
    for div, st, d in store.db.execute("SELECT division, source_type, date FROM documents WHERE deleted = 0"):
        dates.setdefault((div, st), []).append(d)
    lines = []
    for name, (what, members) in COLLECTIONS.items():
        parts = []
        for div, types in members.items():
            ds = [d for t in types for d in dates.get((div, t), [])]
            if ds:
                tools = ", ".join(t for t in types if dates.get((div, t)))
                parts.append(f"{div} {len(ds):,} ({_span(ds)}; {tools})")
        lines.append(f"COLLECTION {name}: {what}. Documents: {'; '.join(parts)}")
    _text_cache[id(store)] = "\n".join(lines)
    return _text_cache[id(store)]
