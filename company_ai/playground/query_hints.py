"""Query hints for the playground (scripts/playground/playground.py): what this index can and cannot answer today.

Examples are real questions from the golden set (data/unified/questions.parquet) that ranked their expected
document 1st in the E18 recall check, plus Inazuma/Apex queries built from titles that exist in the index.
Answer mode writes an answer with a local model (llama3.2:3b) from the retrieved passages; search mode only
retrieves.
"""

PRESET_USERS = [
    ("ceo@inazuma.com", "Group CEO: reads everything (the E18 recall check ran as this user)"),
    ("alyssa.monroe@redwoodinference.com", "Redwood, Engineering"),
    ("aisha.bello@redwoodinference.com", "Redwood, Infrastructure & SRE"),
    ("aakash.bhardwaj@inazuma.com", "Inazuma, Engineering"),
    ("alex@apexathletics.com", "Apex, Engineering"),
]

HINTS = [
    {"kind": "Counts, lists and the directory (tables)",
     "why": "Answered from structured tables (tickets, deals, sales, clients, people) with your access applied; shown as table T.",
     "examples": ["how many open sev1 tickets does redwood have?",
                  "who does Peera Thongchai report to?",
                  "headcount by department at Redwood",
                  "list deals in procurement stage owned by Jordan Myers",
                  "total sales revenue in 2021"]},
    {"kind": "Questions with format and yes/no parts",
     "why": "The question is split: search terms, the main answer (in your format) and verified yes/no checks.",
     "examples": ["was there a production issue recently? 1 line summary only. Was it sev1?",
                  "any incident at PolarisPay recently? 2 bullets",
                  "what are the default size limits for multipart file uploads?"]},
    {"kind": "Exact names, IDs, numbers",
     "why": "Strong: the keyword leg matches IDs and product names exactly.",
     "examples": ["PayRight DPA incident notification window",
                  "multipart upload default size limits OpenAI-compatible API",
                  "STALE-ORPHAN test instances 72h grace window approval"]},
    {"kind": "A specific incident, customer or date",
     "why": "Strong (constrained / project questions: 100% in top 10).",
     "examples": ["Feb 12 2026 usage exports overstated output tokens root cause",
                  "Proxima Bank 429 spike after priority routing rollout",
                  "MedThink EU region outage failover sequence"]},
    {"kind": "Who / when / owner (metadata)",
     "why": "Good (84% in top 10).",
     "examples": ["who organized the security review call about on-prem backup and audit log retention",
                  "office equipment reconciliation and old access card deactivation",
                  "when is the deep cleaning for the 4th floor kitchen refrigerator"]},
    {"kind": "Procedures and how-tos",
     "why": "Finds a relevant doc, but not always every part (completeness: all docs found 64%).",
     "examples": ["emergency rollback of a Serving Runtime release",
                  "process for rotating secrets and credentials used by production services"]},
    {"kind": "Inazuma.co",
     "why": "Policies, IT tickets, Q&A forum, emails, product reviews, code.",
     "examples": ["acceptable use policy personal devices",
                  "VPN connectivity issue IT ticket",
                  "calculate age from a DateTime birthday in C#",
                  "IT asset management policy laptop return"]},
    {"kind": "Apex Athletics",
     "why": "Incidents, postmortems, Zoom transcripts, Slack, Confluence, Jira.",
     "examples": ["sprint retrospective",
                  "Metro United FC customer email",
                  "Zoom aws tagging strategy design",
                  "Project Titan overview objectives"]},
    {"kind": "Paraphrased (\"semantic\") questions",
     "why": "WEAK (55% in top 10): wording far from the document's. Try adding the document's own terms.",
     "examples": ["booking for the new top end 80GB accelerator in EU Central and India South"]},
]

LIMITS = [
    "Answers come from a small local model (3B): fine for one fact or a short summary, weaker on multi-part questions. Check the sources.",
    "Yes/no parts (\"was it Sev1?\") are answered only when a quoted sentence states it; otherwise \"Not stated in the documents\".",
    "\"Recently\" = the 30 days up to the reference date (default today). Inazuma data ends 2025-05 and Apex 2026-04, so set an earlier date for them.",
    "Only ~14% of Redwood is indexed (70,927 of 511,883 docs); all of Inazuma and Apex are.",
    "Counts and lists work for tickets, deals, Inazuma sales/clients and the people directory; other counts (e.g. \"how many emails mention X\") still are not exact.",
    "Apex has no job titles or managers in its data; Inazuma titles come from HR profiles.",
    "Counterfactuals (\"would X have happened if...\") are beyond the small model.",
    "No company filter: naming a firm in the query does not restrict results to it (Redwood is most of the corpus).",
    "Results depend on who you search as: other users only see docs their ACL allows.",
    "Vector search is exact (brute force over every vector): this is the speed to assess.",
]
