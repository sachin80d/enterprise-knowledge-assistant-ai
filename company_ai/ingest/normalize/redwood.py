"""Redwood Inference (EnterpriseRAG-Bench original sources): one raw JSON file -> one Document.

Payload shape: {"path": "<source>/<...>.json relative to generated_data/sources", "record": {...raw json...}}
"""
import json
import os
import re

from company_ai.core.documents import make_doc
from .common import as_list, classify, epoch_date, fix_newlines, norm_date, slug_name

NOT_A_PERSON = re.compile(r"\bunassigned\b|^(none|null|n/?a|tbd|unknown|team|everyone|all|here|channel)$|bot$", re.I)

D = {  # Redwood department groups (directory department names)
    "eng": ["Engineering", "Infrastructure & SRE", "Applied ML / Research", "Developer Experience",
            "Security & Compliance"],
    "product": ["Product", "Design / UX"],
    "gtm": ["Sales", "Marketing", "Customer Success & Support", "Solutions Engineering / Professional Services"],
    "people": ["People"], "finlegal": ["Finance", "Legal"], "security": ["Security & Compliance"],
    "it": ["Operations / IT"], "sre": ["Infrastructure & SRE"],
    "cs": ["Customer Success & Support", "Solutions Engineering / Professional Services"],
}
OWNER_TEAM = {"engineering": D["eng"], "product": D["product"], "security": D["security"], "customer-success": D["cs"],
              "people-ops": D["people"], "finance-legal": D["finlegal"], "go-to-market": D["gtm"], "eng-sre": D["sre"]}
SLACK_RESTRICTED = {"people-ops": D["people"], "finance": D["finlegal"], "eng-security": D["eng"]}

GMAIL_TYPES = {"sales", "security_compliance", "procurement", "escalation", "finance_billing", "partner", "hiring",
               "leadership_update", "renewal", "implementation", "pricing", "onboarding", "incident", "events"}
SKIP_META = {"dataset_doc_uuid", "title_field_name", "content_field_names", "original_location", "file_path",
             "file_name", "dataset_noise_document"}
SCALAR_FIELDS = ("team", "space", "channel", "project", "stage", "call_type", "repo", "thread_type", "owner_team",
                 "confidentiality", "drive_area", "issue_type", "owner", "author", "reporter", "assignee", "creator",
                 "mailbox_owner", "redwood_owner", "se_assigned", "csm_assigned", "created_at", "recorded_at",
                 "first_email_at", "thread_ts", "first_message_ts")


class RedwoodContext:
    def __init__(self, directory):
        """directory: {department: [{name, email, title, manager}, ...]} from employee_directory.yaml"""
        self.email_by_slug = {slug_name(p["name"]): p["email"].lower()
                              for people in directory.values() for p in people}

    def email(self, person):
        """Directory email when the person is known, otherwise a canonical first.last@redwoodinference.com."""
        if not person or NOT_A_PERSON.search(slug_name(str(person).split("@")[0]).replace(".", "-")):
            return None
        s = str(person).strip()
        if "@" in s:
            local, dom = s.lower().split("@", 1)
            if "redwood" not in dom:
                return s.lower()
            return self.email_by_slug.get(slug_name(local), slug_name(local) + "@redwoodinference.com")
        sl = slug_name(s)
        return self.email_by_slug.get(sl, f"{sl}@redwoodinference.com") if sl else None


def source_ref(source, payload):
    return f"enterpriserag-bench-repo/repo/generated_data/sources/{payload['path']}"


def team_depts(team):
    t = (team or "").lower()
    if "people" in t or t in ("hr", "talent", "recruiting"):
        return D["people"]
    if "finance" in t or "legal" in t:
        return D["finlegal"]
    if "security" in t:
        return D["security"]
    return None


def gmail_type(t):
    t = re.sub(r"[^a-z_]+", "_", str(t or "").lower()).strip("_")
    if t in GMAIL_TYPES:
        return t
    for key, out in (("renewal", "renewal"), ("procure", "procurement"), ("billing", "finance_billing"),
                     ("finance", "finance_billing"), ("payment", "finance_billing"), ("incident", "incident"),
                     ("onboard", "onboarding"), ("implement", "implementation"), ("pricing", "pricing"),
                     ("packag", "pricing"), ("sales", "sales"), ("poc", "sales"), ("trial", "sales"),
                     ("pilot", "sales"), ("security", "security_compliance"), ("hiring", "hiring")):
        if key in t:
            return out
    return "other"


def _meta(d, content_fields):
    out = {}
    for k, v in d.items():
        if k in SKIP_META or k in content_fields or v in (None, "", [], {}):
            continue
        s = json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else str(v)
        if len(s) <= 600:
            out[k] = v
    return out


def content_fields(d):
    fields = d.get("content_field_names") or []
    if isinstance(fields, str):
        fields = [fields]
    return fields or [f for f in ("content", "text", "messages", "transcript", "description", "body", "notes")
                      if f in d]


def _content(d, src):
    fields = content_fields(d)
    parts = []
    for f in fields:
        v = d.get(f)
        if v in (None, "", [], {}):
            continue
        if isinstance(v, list):
            sep = "\n\n---\n\n" if src == "gmail" else "\n"
            v = sep.join(json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else str(x) for x in v)
        elif isinstance(v, dict):
            v = json.dumps(v, ensure_ascii=False, indent=1)
        parts.append(str(v) if len(fields) == 1 else f"## {f.replace('_', ' ').title()}\n{v}")
    return fix_newlines("\n\n".join(parts)), fields


def _title(d):
    tf = d.get("title_field_name")
    t = d.get(tf) if tf else None
    return t or d.get("title") or d.get("subject") or d.get("summary") or d.get("company_name") or d.get("key")


def doc_id(source, payload):
    """The document id for a raw record. The only place Redwood ids are made (the dataset's own UUID)."""
    return payload["record"]["dataset_doc_uuid"]


def normalize(ctx, source, payload):
    rel, d = payload["path"], payload["record"]
    if not isinstance(d, dict) or "dataset_doc_uuid" not in d:
        return None
    d = dict(d)  # copy: never mutate the landed raw payload
    src = source
    for k in SCALAR_FIELDS:  # a few generated files use a list where a string is expected
        if isinstance(d.get(k), list):
            d[k] = d[k][0] if d[k] else None
    text, cfields = _content(d, src)
    meta = _meta(d, set(cfields))
    title = _title(d)
    parts = rel.replace("\\", "/").split("/")  # e.g. confluence/eng-infra/runbooks/x.json
    base = dict(doc_id=doc_id(source, payload), division="redwood", dataset="enterpriserag-bench", source_type=src,
                title=title, text=text, metadata=meta, visibility="division")
    head = (text or "")[:300]
    tags = " ".join(str(x) for k in ("tags", "labels") for x in as_list(d.get(k)))
    em = ctx.email

    if src == "confluence":
        space = str(d.get("space") or (parts[1] if len(parts) > 2 else "")).split("/")[0]
        section = parts[2] if len(parts) > 3 else (str(d.get("space") or "").split("/") + [None])[1]
        conf = str(d.get("confidentiality") or "").lower()
        depts = OWNER_TEAM.get(d.get("owner_team")) or team_depts(space) or D["eng"]
        restricted = conf.startswith("restricted") or space in ("people-ops", "finance-and-legal")
        return make_doc(**base | {"visibility": "department" if restricted else "division"}, category=space,
                        doc_subtype=section or classify(f"{title} {tags}", head),
                        date=norm_date(d.get("created_at")), author=em(d.get("author")),
                        departments=depts if restricted else [],
                        participants=[em(d.get("author"))] if restricted else [])

    if src == "google_drive":
        owner = em(d.get("owner"))
        collab = [em(c) for c in as_list(d.get("collaborators"))]
        team = d.get("team")
        strong = classify(f"{title} {tags}")
        sub = strong if strong != "other" else classify(head)
        common = dict(category=team, doc_subtype=sub, date=norm_date(d.get("created_at")), author=owner)
        if d.get("drive_area") == "users":  # personal drive: owner + collaborators only
            return make_doc(**base | {"visibility": "participants"}, **common, participants=[owner] + collab)
        depts = team_depts(team) or (D["people"] if strong in ("hiring", "people") else None)
        if depts:
            return make_doc(**base | {"visibility": "department"}, **common, departments=depts,
                            participants=[owner] + collab)
        return make_doc(**base, **common)

    if src == "gmail":
        ppl = [em(d.get("mailbox_owner"))] + [em(p) for p in as_list(d.get("participants_internal"))]
        return make_doc(**base | {"visibility": "participants"}, category=gmail_type(d.get("thread_type")),
                        doc_subtype="email_thread", date=norm_date(d.get("first_email_at")), author=ppl[0],
                        participants=ppl)

    if src == "slack":
        ch = str(d.get("channel") or "").split("/")[-1] or None
        slug = re.sub(r"^\d+-", "", os.path.basename(rel)[:-5]).replace("-", " ")
        base["title"] = f"#{ch}: {slug}" if ch else slug
        depts = SLACK_RESTRICTED.get(ch)
        date = epoch_date(d.get("thread_ts")) or epoch_date(d.get("first_message_ts"))
        author = next((p for p in as_list(d.get("participants"))
                       if not NOT_A_PERSON.search(re.sub(r"\s*\(.*", "", str(p)))), None)
        return make_doc(**base | ({"visibility": "department"} if depts else {}), category=ch, doc_subtype="thread",
                        date=date, author=author, departments=depts or [])

    if src == "jira":
        internal = d.get("project") == "internal-support"
        return make_doc(**base | ({"visibility": "department"} if internal else {}), category=d.get("project"),
                        doc_subtype=str(d.get("issue_type") or "").lower().replace(" ", "_") or None,
                        date=norm_date(d.get("created_at")), author=em(d.get("reporter")),
                        departments=D["it"] if internal else [],
                        participants=[em(d.get("reporter")), em(d.get("assignee"))] if internal else [])

    if src == "linear":
        sub = classify(f"{title} {tags}")
        return make_doc(**base, category=d.get("team"), doc_subtype=sub if sub != "other" else "issue",
                        date=norm_date(d.get("created_at")), author=em(d.get("creator")))

    if src == "hubspot":
        return make_doc(**base | {"visibility": "department"}, category=d.get("stage"), doc_subtype="crm_account",
                        date=norm_date(d.get("created_at")), author=em(d.get("owner")),
                        departments=D["gtm"] + ["Product"],
                        participants=[em(d.get(k)) for k in ("owner", "se_assigned", "csm_assigned")])

    if src == "fireflies":
        attendees = [em(a) for a in as_list(d.get("redwood_attendees"))]
        return make_doc(**base | {"visibility": "department"}, category=d.get("call_type"),
                        doc_subtype="meeting_transcript", date=norm_date(d.get("recorded_at")),
                        author=em(d.get("redwood_owner")), departments=D["gtm"] + ["Product"],
                        participants=[em(d.get("redwood_owner"))] + attendees)

    if src == "github":
        return make_doc(**base, category=d.get("repo"), doc_subtype="pull_request",
                        date=norm_date(d.get("created_at")), author=em(d.get("author")))

    return make_doc(**base, doc_subtype=classify(f"{title} {tags}", head))
