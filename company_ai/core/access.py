"""The access rule (INFO.md 4.2), expressed three ways so every retrieval path enforces the same thing:

  lance_filter(user)  -> LanceDB SQL filter, applied INSIDE the vector search (prefilter)
  sql_filter(user)    -> SQLite WHERE fragment over `documents d`, for keyword (FTS5) search
  can_read(user, acl) -> Python check, the query-time re-check against the CURRENT ACL in SQLite

A user may read a doc if: visibility=group; or visibility=division and same division; or
visibility=department, same division and user's department listed; or the user is a participant.
Policy overrides (app layer, not data): the Group CEO reads everything.
"""
from dataclasses import dataclass

from company_ai.index.vector_index import quote

GROUP_ADMINS = {"emp_0000"}  # synthetic Group CEO


@dataclass(frozen=True)
class User:
    email: str
    division: str
    department: str
    emp_id: str = ""

    @property
    def is_group_admin(self):
        return self.emp_id in GROUP_ADMINS


def user_from_email(store, email):
    r = store.db.execute("SELECT emp_id, email, division, department FROM employees WHERE lower(email)=lower(?)",
                         (email,)).fetchone()
    if r is None:
        raise LookupError(f"unknown user {email!r}")
    return User(email=r["email"].lower(), division=r["division"], department=r["department"] or "",
                emp_id=r["emp_id"])


def can_read(u, acl):
    if acl.get("deleted"):
        return False
    if u.is_group_admin:
        return True
    if u.email in [p.lower() for p in acl.get("participants") or []]:
        return True
    v = acl.get("visibility")
    if v == "group":
        return True
    if acl.get("division") != u.division:
        return False
    return v == "division" or (v == "department" and u.department in (acl.get("departments") or []))


def lance_filter(u):
    if u.is_group_admin:
        return None
    return (f"(visibility = 'group'"
            f" OR array_has_any(participants, [{quote(u.email)}])"
            f" OR (division = {quote(u.division)} AND (visibility = 'division'"
            f" OR (visibility = 'department' AND array_has_any(departments, [{quote(u.department)}])))))")


def sql_filter(u):
    """(sql, params) over alias d (documents)."""
    if u.is_group_admin:
        return "d.deleted = 0", []
    return ("d.deleted = 0 AND (d.visibility = 'group'"
            " OR EXISTS (SELECT 1 FROM json_each(d.participants) WHERE lower(value) = ?)"
            " OR (d.division = ? AND (d.visibility = 'division'"
            " OR (d.visibility = 'department' AND EXISTS (SELECT 1 FROM json_each(d.departments) WHERE value = ?)))))",
            [u.email, u.division, u.department])
