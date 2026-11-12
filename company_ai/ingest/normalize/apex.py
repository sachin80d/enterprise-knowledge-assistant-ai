"""Apex Athletics (OrgForge): one corpus row -> one Document.

Payload shape: {"record": {<corpus row: doc_id, doc_type, title, body, date, actors, tags, dept, ...>}}
"""
from company_ai.core.documents import make_doc
from .common import json_list, norm_date, slug_name

SKIP_TYPES = {"datadog_metric", "sim_config"}  # raw metrics / config aren't documents
DEPT_MAP = {"Engineering_Backend": "Engineering", "Engineering_Mobile": "Engineering", "QA_Support": "QA & Support",
            "Sales_Marketing": "Sales & Marketing", "HR_Ops": "HR", "CEO": "Management"}
CHANNEL_DEPT = {"engineering_backend": "Engineering", "engineering_mobile": "Engineering", "engineering": "Engineering",
                "sales_marketing": "Sales & Marketing", "design": "Design", "product": "Product",
                "qa_support": "QA & Support", "hr_ops": "HR"}
ARTIFACT_TYPES = {"slack", "email", "confluence", "jira", "zoom_transcript", "pr", "sf_opp", "zd_ticket",
                  "inbound_external_email", "dept_plan", "invoice", "nps_survey", "datadog_alert"}
EMAIL_TYPES = {"email", "inbound_external_email"}
PRIVATE_TYPES = {"1on1", "mentoring"}  # K3: private conversations, visible only to the people in them
# Activities only staff take part in; used to tell staff apart from vendors / customers in `actors`.
INTERNAL_TYPES = {"1on1", "deep_work_session", "standup", "mentoring", "watercooler_chat", "async_question",
                  "design_discussion", "dept_plan"}


def apex_email(name):
    return f"{slug_name(name)}@apexathletics.com"


def source_ref(source, payload):
    return f"orgforge/corpus/corpus-00000.parquet#doc_id={payload['record']['doc_id']}"


def row_dept(r):
    dept = DEPT_MAP.get(r.get("dept"), r.get("dept")) or None
    title = str(r.get("title") or "")
    channel = title[1:] if r.get("doc_type") == "slack" and title.startswith("#") else None
    if not dept and channel:
        dept = CHANNEL_DEPT.get(channel.lower())
    return dept, channel


def doc_id(source, payload):
    """The document id for a raw record. The only place Apex ids are made."""
    return f"apex-{payload['record']['doc_id']}"


def normalize(ctx, source, payload):
    r = payload["record"]
    t = r.get("doc_type") or source
    if t in SKIP_TYPES:
        return None
    dept, channel = row_dept(r)
    actors = json_list(r.get("actors"))
    by_people = (t in EMAIL_TYPES or t in PRIVATE_TYPES) and actors
    return make_doc(doc_id=doc_id(source, payload), division="apex", dataset="orgforge", source_type=t,
                    category=channel or dept, doc_subtype="artifact" if t in ARTIFACT_TYPES else "sim_event",
                    title=r.get("title"), text=r.get("body"), date=norm_date(r.get("date")),
                    author=apex_email(actors[0]) if actors else None,
                    visibility="participants" if by_people else ("department" if dept else "division"),
                    departments=[dept] if dept else [],
                    participants=[apex_email(a) for a in actors] if by_people else [],
                    metadata={"actors": actors, "tags": json_list(r.get("tags")), "is_incident": r.get("is_incident"),
                              "day": r.get("day")})
