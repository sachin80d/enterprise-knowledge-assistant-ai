"""Small parsing helpers shared by all normalizers (moved from scripts/ingest/merge_datasets.py)."""
import json
import os
import re
import unicodedata
from datetime import datetime, timezone

import pandas as pd

ISO = re.compile(r"(\d{4}-\d{2}-\d{2})")
DASHES = re.compile(r"[‐-―−﹘﹣－]")  # K4: '2026‑04‑10' uses non-ASCII hyphens


def norm_date(s):
    """Return YYYY-MM-DD or None. Fast path for ISO-ish strings; pandas only for the odd formats."""
    if s is None or s == "":
        return None
    s = DASHES.sub("-", str(s).strip())
    if not s:
        return None
    m = ISO.match(s)
    if m:
        return m.group(1)
    s = re.sub(r"\s+(IST|UTC|GMT|PT|PDT|PST|ET)$", "", s).replace(" at ", " ")
    try:
        return pd.to_datetime(s, dayfirst=bool(re.match(r"\d{2}-\d{2}-\d{4}$", s))).date().isoformat()
    except (ValueError, OverflowError, TypeError):
        return None


def epoch_date(ts):
    """Unix seconds -> date, accepting only 2001..2033 (the sources contain fake 2037/2106 timestamps)."""
    try:
        t = float(ts)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(t, timezone.utc).date().isoformat() if 1.0e9 < t < 2.0e9 else None


def fix_newlines(t):
    """Some generated docs double-escape newlines ('\\n' as two characters)."""
    if t and "\\n" in t and t.count("\\n") > t.count("\n"):
        t = t.replace("\\n", "\n").replace('\\"', '"')
    return t


def rec_text(r, skip=()):
    """Render a JSON record as readable 'key: value' lines."""
    lines = []
    for k, v in r.items():
        if k in skip or v in (None, "", [], {}):
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False, indent=1)
        lines.append(f"{k}: {v}")
    return "\n".join(lines)


def pdf_text(path):
    from pypdf import PdfReader  # imported lazily: only PDF sources need it
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages).strip()


def safe_join(root, rel):
    """Resolve rel under root, refusing anything that escapes it (event payloads are untrusted)."""
    root = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"path escapes source root: {rel!r}")
    return path


def load_json(path):
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict):  # some files wrap the list in a single key
        d = next((v for v in d.values() if isinstance(v, list)), [d])
    return d


def slug_name(name):
    """'Dr. Grace O'Connor (AE)' -> 'grace.oconnor'"""
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"\(.*?\)", "", n)
    n = re.sub(r"^(dr|mr|ms|mrs)\.?\s+", "", n.strip())
    n = re.sub(r"[^a-z\s_-]", "", n).strip()
    return re.sub(r"[\s_]+", ".", n)


def as_list(v):
    if v in (None, ""):
        return []
    return v if isinstance(v, list) else [v]


def json_list(v):
    """OrgForge stores list columns as JSON text ('["Bill"]'), not real lists."""
    if v is None:
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return [v] if v.strip() else []
    return [x for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []


# Subtype rules: first match wins, so sensitive kinds come first. Checked against title + tags (+ opening text).
SUBTYPE_RULES = [
    ("hiring", r"\b(candidate pipeline|candidate (debrief|scorecard)|interview(s|ing|er)?|hiring|recruit\w*|"
               r"job description|offer letter|requisitions?)\b"),
    ("people", r"\b(compensation|salary|salaries|performance reviews?|promotion (cycle|packet)|promo cycle|headcount|"
               r"offboarding|benefits (enrollment|and perks)|payroll|perf cycle|pips?)\b"),
    ("postmortem", r"\b(post-?mortem|incident review|retro(spective)?|rca)\b"),
    ("runbook", r"\b(runbook|playbook|sop|checklist|on-?call|handover|handoff|passdown|shift log|triage)\b"),
    ("spec", r"\b(prd|spec|rfc|design doc|architecture|adr|requirements|proposal|api contract)\b"),
    ("decision", r"\b(decision (log|record)|tradeoffs?)\b"),
    ("plan", r"\b(plan|roadmap|okrs?|strategy|timeline|launch|milestones?)\b"),
    ("report", r"\b(report|analysis|evaluation|benchmark|findings|digest|metrics|dashboard|scorecard|"
               r"leaderboard|investigation)\b"),
    ("meeting_notes", r"\b(agenda|meeting notes|sync|1:1|standup|minutes|all-hands|qbr)\b"),
    ("finance_legal", r"\b(budget|forecast|invoice|contract|msa|dpa|legal|procurement|p&l)\b"),
    ("sales", r"\b(deal|negotiation|battle ?card|objection|seller|prospect|pipeline|account plan|"
              r"discovery|poc|demo|pricing)\b"),
    ("guide", r"\b(guide|how-?to|tutorial|faq|onboarding|readme|quickstart|primer|explainer)\b"),
    ("notes", r"\b(notes?|scratch\w*|notebook|brainstorm|draft|wip|journal|log|pad|sketch|ideas?)\b"),
]
SUBTYPE_RX = [(k, re.compile(rx, re.I)) for k, rx in SUBTYPE_RULES]


def classify(*texts):
    for t in texts:  # strongest signal first: title/tags, then opening text
        if not t:
            continue
        for kind, rx in SUBTYPE_RX:
            if rx.search(t):
                return kind
    return "other"
