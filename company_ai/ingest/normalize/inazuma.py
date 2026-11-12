"""Inazuma.co (EnterpriseBench): one raw record -> one Document.

Payload shapes:
  JSON-backed sources:  {"record": {...}, "index": <position in the source file>}
  PDF-backed sources:   {"path": "<path relative to the EnterpriseBench repo root>"}

Ids come from the record's own key (v4, E14), never from its position in the file, so an insertion or a
reorder upstream cannot shift ids. Sources without a single id field use a composite key, hashed so the id
stays short and safe: social posts (emp_id, Title) (a title edit therefore makes a new post id: the best
key the data offers) and GitHub files (repo_name, path).
"""
import hashlib
import os
import re
from urllib.parse import quote

from company_ai.core.documents import make_doc
from .common import norm_date, pdf_text, rec_text, safe_join

INZ = dict(division="inazuma", dataset="enterprisebench")
COMMERCIAL = ["Sales", "Business Development", "BPO", "Management"]

# source -> file (relative to the repo root). PDF sources use a glob instead.
JSON_SOURCES = {
    "email": "Enterprise_mail_system/emails.json",
    "chat": "Collaboration_tools/conversations.json",
    "social_post": "Enterprise Social Platform/posts.json",
    "qa_forum": "Inazuma_Overflow/overflow.json",
    "github": "Workspace/GitHub/GitHub.json",
    "it_ticket": "IT_Service_Management/it_tickets.json",
    "client": "Business_and_Management/clients.json",
    "customer": "Customer_Relation_Management/customers.json",
    "product": "Customer_Relation_Management/products.json",
    "sale": "Customer_Relation_Management/sales.json",
    "support_chat": "Customer_Relation_Management/Customer Support/customer_support_chats.json",
    "product_review": "Customer_Relation_Management/Product Sentiment/product_sentiment.json",
}
PDF_SOURCES = {
    "policy": "Policy_Documents/*.pdf",
    "invoice": "Customer_Relation_Management/Customer_orders/*.pdf",
    "resume": "Human_Resource_Management/Resume/resumes/*.pdf",
}
CRM_SOURCES = ("client", "customer", "product", "sale", "support_chat", "product_review")
EMPLOYEES_FILE = "Human_Resource_Management/Employees/employees.json"


class InazumaContext:
    def __init__(self, root, employees):
        self.root = root
        self.email_of = {e["emp_id"]: e["email"] for e in employees}

    def emails(self, *ids):
        return [self.email_of.get(i, i) for i in ids if i]


# source -> the record field(s) that identify a record (all verified unique, E14)
RECORD_KEYS = {
    "email": ("email_id",), "chat": ("conversation_id",), "qa_forum": ("Id",), "it_ticket": ("id",),
    "client": ("client_id",), "customer": ("customer_id",), "product": ("product_id",),
    "sale": ("sales_record_id",), "support_chat": ("chat_id",), "product_review": ("sentiment_id",),
    "social_post": ("emp_id", "Title"), "github": ("repo_name", "path"),
}


def record_key(source, r):
    """The record's identity: its id field, or a short hash of a composite key."""
    fields = RECORD_KEYS[source]
    if not isinstance(r, dict) or any(r.get(f) is None for f in fields):
        raise ValueError(f"{source} record without key {fields}")
    if len(fields) == 1:
        return str(r[fields[0]])
    return hashlib.sha256("\x1f".join(str(r[f]) for f in fields).encode()).hexdigest()[:16]


def source_ref(source, payload):
    if source in PDF_SOURCES:
        return f"enterprisebench/repo/{payload['path']}"
    r = payload["record"]
    loc = "&".join(f"{f}={quote(str(r.get(f)), safe='')}" for f in RECORD_KEYS[source])
    return f"enterprisebench/repo/{JSON_SOURCES[source]}#{loc}"


# source -> doc_id prefix (default: inz-<source>)
ID_PREFIX = {"email": "inz-email", "chat": "inz-chat", "social_post": "inz-post", "qa_forum": "inz-overflow",
             "github": "inz-github", "it_ticket": "inz-itticket"}


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def doc_id(source, payload):
    """The document id for a raw record. The only place Inazuma ids are made (seed, feed and tools call this)."""
    if source in PDF_SOURCES:
        base = os.path.basename(payload["path"])[:-4]
        return f"inz-policy-{_slug(base)}" if source == "policy" else f"inz-{source}-{base}"
    return f"{ID_PREFIX.get(source, f'inz-{source}')}-{record_key(source, payload['record'])}"


def _crm_title(name, r, i):
    if name == "sale":
        return f"Sale #{r.get('sales_record_id', i)}: product {r.get('product_id')} to customer {r.get('customer_id')}"
    if name == "product_review":
        return f"Customer reviews of product {r.get('product_id')}"
    return next((str(r[k]) for k in ("business_name", "product_name", "customer_name", "title", "name") if r.get(k)),
                f"{name} {i}")


def normalize(ctx, source, payload):
    did = doc_id(source, payload)
    if source in PDF_SOURCES:
        return _pdf_doc(ctx, source, payload["path"], did)
    r = payload["record"]
    key = record_key(source, r)
    em = ctx.email_of

    if source == "email":
        return make_doc(doc_id=did, **INZ, source_type="email",
                        category=(r.get("category") or "").lower() or None, doc_subtype="email", title=r["subject"],
                        text=f"From: {r['sender_name']} <{r['sender_email']}>\nTo: {r['recipient_name']} "
                             f"<{r['recipient_email']}>\nDate: {r['date']}\nSubject: {r['subject']}\n\n{r['body']}",
                        date=norm_date(r["date"]), author=r["sender_email"], visibility="participants",
                        participants=[r["sender_email"], r["recipient_email"]],
                        metadata={"thread_id": r.get("thread_id"), "importance": r.get("importance")})
    if source == "chat":
        return make_doc(doc_id=did, **INZ, source_type="chat",
                        doc_subtype="direct_message", title=r["text"].split("\n", 1)[0][:120], text=r["text"],
                        date=norm_date(r["date"]), author=em.get(r["sender_emp_id"]), visibility="participants",
                        participants=ctx.emails(r["sender_emp_id"], r["recipient_emp_id"]))
    if source == "social_post":
        return make_doc(doc_id=did, **INZ, source_type="social_post", doc_subtype="post",
                        title=r["Title"], text=r["Post"], author=em.get(r["emp_id"]), visibility="division")
    if source == "qa_forum":
        return make_doc(doc_id=did, **INZ, source_type="qa_forum",
                        doc_subtype="question" if r.get("PostTypeId") == 1 else "answer",
                        title=r["Title"] or f"Answer to #{r['ParentId']}", text=r["Body"],
                        date=norm_date(r["CreationDate"]), author=em.get(r["employee_id"]),
                        visibility="department", departments=["Engineering", "Information Technology"],
                        metadata={"score": r.get("Score"), "tags": r.get("Tags"), "parent_id": r.get("ParentId")})
    if source == "github":
        return make_doc(doc_id=did, **INZ, source_type="github", category=r["repo_name"],
                        doc_subtype="code_file", title=f"{r['repo_name']}/{r['path']}",
                        text=rec_text(r, skip=("hash", "copies")), date=norm_date(r["creation_date"]),
                        author=em.get(r["emp_id"]), visibility="department", departments=["Engineering"],
                        metadata={"language": r.get("language"), "license": r.get("license")})
    if source == "it_ticket":
        return make_doc(doc_id=did, **INZ, source_type="it_ticket", category="it_helpdesk",
                        doc_subtype="it_ticket", title=r["Issue"][:120], text=rec_text(r),
                        date=norm_date(r["assigned_date"]), author=em.get(r["raised_by_emp_id"]),
                        visibility="department", departments=["Information Technology"],
                        participants=ctx.emails(r["raised_by_emp_id"], r["emp_id"]),
                        metadata={"priority": r.get("priority")})
    if source in CRM_SOURCES:
        return make_doc(doc_id=did, **INZ, source_type=source, category="crm", doc_subtype=source,
                        title=_crm_title(source, r, key), text=rec_text(r),
                        date=norm_date(r.get("Date_of_Purchase") or r.get("onboarding_date")),
                        visibility="department", departments=COMMERCIAL)
    raise ValueError(f"unknown inazuma source {source!r}")


def _pdf_doc(ctx, source, rel, did):
    path = safe_join(ctx.root, rel)
    base = os.path.basename(path)[:-4]
    text = pdf_text(path)
    if source == "policy":
        return make_doc(doc_id=did, **INZ,
                        source_type="policy", category="policies", doc_subtype="policy", title=base, text=text,
                        visibility="group")
    if source == "invoice":
        return make_doc(doc_id=did, **INZ, source_type="invoice", category="crm",
                        doc_subtype=base.split("_")[0] if "_" in base else "invoice", title=base.replace("_", " "),
                        text=text, visibility="department", departments=COMMERCIAL + ["Finance"])
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return make_doc(doc_id=did, **INZ, source_type="resume", category="hiring",
                    doc_subtype="resume", title=f"Resume: {first[:100]}", text=text, visibility="department",
                    departments=["HR"])
