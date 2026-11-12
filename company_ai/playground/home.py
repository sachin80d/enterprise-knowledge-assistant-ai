"""Home-page cards for the playground (N36): what a user sees before asking anything.

Every list goes through the same access rule as search (sql_filter, INFO.md 4.2) and only shows indexed docs
(searchable ones), dated on or before the reference date. No usage data exists, so there is no "trending":
"this week" is activity per source over the 7 days up to the reference date.
"""
import datetime as dt

from company_ai.core.access import can_read, sql_filter, user_from_email

COLS = "d.doc_id, d.title, d.date, d.division, d.source_type"


def _rows(store, user, where, params, limit):
    acl, acl_params = sql_filter(user)
    sql = (f"SELECT {COLS} FROM documents d JOIN index_state i ON i.doc_id = d.doc_id "
           f"WHERE {acl} AND {where} ORDER BY d.date DESC LIMIT ?")
    return [dict(r) for r in store.db.execute(sql, acl_params + params + [limit])]


def home(store, email, ref_date):
    user = user_from_email(store, email)
    ref = dt.date.fromisoformat(ref_date)
    nxt, week = (ref + dt.timedelta(days=1)).isoformat(), (ref - dt.timedelta(days=6)).isoformat()
    name = store.db.execute("SELECT name FROM employees WHERE emp_id=?", (user.emp_id,)).fetchone()
    first = (name["name"] if name else email).split()[0]
    recent = _rows(store, user, "d.date <> '' AND d.date < ?", [nxt], 10)
    # LIKE is a cheap prefilter (it would also match "malex@" for "alex@"); json_each checks exact membership
    mentions = _rows(store, user, "d.participants LIKE ? AND EXISTS (SELECT 1 FROM json_each(d.participants) "
                     "WHERE lower(value) = ?) AND d.date <> '' AND d.date < ?", [f"%{user.email}%", user.email, nxt], 10)
    today = _rows(store, user, "d.date >= ? AND d.date < ?", [ref.isoformat(), nxt], 6)
    acl, acl_params = sql_filter(user)
    activity = [dict(r) for r in store.db.execute(
        f"SELECT d.division, d.source_type, count(*) AS n FROM documents d JOIN index_state i ON i.doc_id = d.doc_id "
        f"WHERE {acl} AND d.date >= ? AND d.date < ? GROUP BY 1, 2 ORDER BY n DESC LIMIT 6",
        acl_params + [week, nxt])]
    return {"user": user.email, "first_name": "" if first == "Group" else first, "ref_date": ref_date,
            "recent": recent, "mentions": mentions, "today": today, "week": activity, "week_from": week}


def open_doc(store, email, doc_id, max_chars=60_000):
    """Full document for the side panel, only if the user may read it now (same check as search)."""
    user = user_from_email(store, email)
    acl = store.access_of([doc_id]).get(doc_id, {"deleted": True})
    if not can_read(user, acl):
        return None
    d = store.get(doc_id, with_text=False)
    text = store.text_of(doc_id) or ""
    return {"doc_id": doc_id, "title": d["title"], "date": d["date"], "division": d["division"],
            "source_type": d["source_type"], "author": d["author"], "source_ref": d["source_ref"],
            "text": text[:max_chars], "truncated": len(text) > max_chars}
