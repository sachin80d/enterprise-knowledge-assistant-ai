# Company AI: Project Info & Design Log

> Living document. Update it whenever a design decision is made or changed.
> Newest changes are at the bottom, under **Changelog**.

---

## 1. What we are building

An internal "Company AI" assistant, built up layer by layer (the layers follow the reference video):

| # | Layer | Purpose | Status |
|---|---|---|---|
| 1 | Persona / system prompt | Tone, scope and refusal rules | not started |
| 2 | RAG | Answers grounded in company documents | **ingestion done; chunker + indexer + hybrid retrieval built and smoke-tested; full subset run blocked on GPU (K11)** |
| 3 | MCP tools | Live actions/lookups (HR, Jira, Slack-like tools) | not started |
| 4 | RBAC + identity | Users only see what they are allowed to see | access fields modelled in data |
| 5 | Guardrails | Input classifier, jailbreak detection, PII redaction on output | not started |
| 6 | Semantic cache + model routing | Reuse answers; send easy queries to small models | not started |
| 7 | Observability + evals | Traces, logs, eval suite run on every change | 678 eval questions ready |
| 8 | Demo of the failure | Swap the model without running evals, watch the "30 paid leaves" hallucination return | not started |

**Constraints**
- Everything runs locally and free. No paid APIs (Ollama, local embeddings, embedded databases).
- Machine: 16 CPU cores, 30 GB RAM, RTX 3050 Ti with **4 GB VRAM**.
  - 3–4B LLMs fit on the GPU; 7–8B models partly offload to the CPU.
  - Embedding the full corpus (~634M tokens, ~2.0M chunks measured at 3.5 chunks/doc) takes hours even on a GPU, so we start with a subset.
  - **GPU caveat (K11):** NVIDIA driver 535 is too old for Ollama 0.34's CUDA backend (needs ≥ 550), so Ollama currently runs on the CPU.

---

## 2. The company: "one group, three divisions"

We merged three public synthetic-enterprise datasets into a fictional group company:

| Division key | Company | Source dataset | What it is |
|---|---|---|---|
| `inazuma` | **Inazuma.co**, corporate / HR | EnterpriseBench (GitHub) | 1,260 employees with salary and leave data, 24 policy PDFs, emails, chats, IT tickets, CRM/sales, résumés, invoices |
| `redwood` | **Redwood Inference**, AI division | EnterpriseRAG-Bench (Hugging Face + GitHub) | 167-person AI-inference startup: Slack, Gmail, Confluence, Drive, Jira, Linear, GitHub, HubSpot, Fireflies |
| `apex` | **Apex Athletics**, engineering org | OrgForge (Hugging Face) | Simulated engineering org: Slack, Jira, Confluence, PRs, incidents, 1:1s, standups |

A synthetic **Group CEO** (`emp_0000`) sits above all three division heads.

---

## 3. Folder layout

Code layout since 2026-11-12 (D48): the library is grouped by stage, ingest -> store -> index -> retrieve -> query; `README.md` has the annotated tree. Earlier entries in this log that name a module by its old flat path (`company_ai/planner.py`) were rewritten to the new path.

```
company-ai/
├── INFO.md · README.md · .gitignore      (git: github.com:sachin80d/enterprise-knowledge-assistant-ai, private; data/ and .venv not tracked)
├── company_ai/
│   ├── core/        documents.py, access.py
│   ├── ingest/      sources.py, seedplan.py, pipeline.py, normalize/ (__init__, common, inazuma, redwood, apex)
│   ├── storage/     store.py, tables.py
│   ├── index/       chunking.py, embedding.py, vector_index.py, indexer.py
│   ├── retrieval/   retrieve.py
│   ├── query/       catalog.py, collections.py, llm.py, planner.py, answer.py
│   └── playground/  home.py, query_hints.py
├── scripts/
│   ├── ingest/      merge_datasets.py, seed.py, make_feed.py, replay_feed.py, build_tables.py, migrate_ids_v4.py
│   ├── index/       indexer.py, search.py
│   ├── eval/        eval_plans.py
│   ├── playground/  playground.py, playground_ui.html
│   └── explore/     peek.py, peek2.py, scan_redwood.py, survey_redwood.py, stats.py
├── tests/           test_ingestion.py, test_indexing.py, test_tables.py, plan_cases.json, planner_cases.json
└── data/            raw/, unified/, feed/, raw_events/, company.db, blobs/, index/ (see below; ~26 GB)
```

data/ in detail:
```
data/
├── raw/                 ← untrusted downloads, never edited
│   ├── enterprisebench/repo/            (235 MB)
│   ├── enterpriserag-bench/             (1.4 GB, HF Parquet: 4 columns only)
│   ├── enterpriserag-bench-repo/repo/   (5.1 GB, full original JSON sources with metadata)
│   └── orgforge/                        (23 MB)
├── unified/             ← output of the one-time merge (the "seed")
├── feed/                ← live feed: events.jsonl (23,716 events) + manifest.json
├── raw_events/          ← landing zone: every received event as-is
├── company.db           ← SQLite: documents, bodies, chunk map, FTS, HR, t_* tables, ingestion state
├── blobs/               ← bodies > 1 MB as content-addressed files (none today)
└── index/               ← LanceDB: chunks__nomic-embed-text-v1.5__c1
```

Run order (from the project root): `scripts/ingest/merge_datasets.py data` → `scripts/ingest/seed.py data` → `scripts/ingest/make_feed.py data` → `scripts/ingest/replay_feed.py data` → `replay_feed.py data --verify` → `scripts/ingest/build_tables.py` → `scripts/index/indexer.py data` → `scripts/index/search.py data "…" --as <email>`.

Rule: Python that reads `data/raw/` runs with `python -I`. The downloads are untrusted, so we never run anything from inside them.

---

## 4. Data anatomy

### 4.1 `documents.parquet`: one row per document, all divisions mixed

Rows are written division by division (Inazuma → Redwood → Apex) and grouped by source inside each division. **Row order has no meaning.** Always filter by `division` / `source_type`.

| Column | Type | Meaning |
|---|---|---|
| `doc_id` | str | Globally unique, stable identity from the source's own key (normalizer v4, E14), never a file position. Redwood keeps original `dsid_…` IDs (the eval set references them). Apex `apex-{doc_id}`. Inazuma `inz-{source}-{key}`: e.g. `inz-email-{email_id}`, `inz-product-{product_id}`, `inz-sale-{sales_record_id}`; posts and GitHub files use a 16-hex hash of `(emp_id, Title)` / `(repo_name, path)` |
| `division` | str | `inazuma` / `redwood` / `apex` |
| `dataset` | str | Origin dataset name |
| `source_type` | str | Originating system: `slack`, `gmail`, `confluence`, `jira`, `sale`, `policy`, … |
| `category` | str | Source-specific grouping: Slack channel, Confluence space, Drive folder, Jira project, email category |
| `doc_subtype` | str | What kind of document it is: `runbook`, `spec`, `postmortem`, `thread`, `email_thread`, `resume`, … (see 4.4) |
| `title` | str | Human title (generated when the source has none, e.g. `#eng-infra: region placement costs`) |
| `text` | str | Full plain-text body. This is what gets chunked and embedded. |
| `date` | str `YYYY-MM-DD` / null | Creation or event date. Null when the source has none or it is bogus. |
| `author` | str / null | Email where resolvable (`first.last@domain`), otherwise the raw name |
| `visibility` | str | **Access scope:** `group` / `division` / `department` / `participants` |
| `departments` | list[str] | Departments allowed when `visibility = department` |
| `participants` | list[str] | Emails that **always** get access (sender, recipients, owner, assignee…) |
| `metadata` | JSON str | Leftover source fields (thread IDs, Jira key, status, labels, reviewers…) |
| `source_ref` | str | Where the original lives, relative to `data/raw/`: a file path, or `file#key=value` for records inside a file (e.g. `sales.json#sales_record_id=5`, `corpus-00000.parquet#doc_id=…`); key-based since v4, so it survives reordering |

> This is the **Parquet / normalizer** shape. In SQLite, `text` lives in `document_body` (or `data/blobs/`), not in the `documents` row; see section 5.

**Counts by division and source**

| Division | Sources (docs) | Total |
|---|---|---|
| inazuma | email 11,928 · sale 13,510 · product_review 13,510 · qa_forum 9,999 · chat 2,897 · product 1,351 · support_chat 1,000 · resume 1,013 · social_post 971 · github 750 · client 400 · invoice 270 · it_ticket 163 · customer 90 · policy 24 | 57,876 |
| redwood | slack 285,604 · gmail 121,390 · linear 35,308 · google_drive 25,107 · hubspot 15,016 · fireflies 10,173 · github 8,052 · jira 6,118 · confluence 5,189 | 511,957 |
| apex | 55 simulation event types: slack 3,303 · knowledge_gap_detected 2,435 · deep_work_session 2,119 · async_question 1,445 · … · jira 304 · confluence 479+656 · zoom_transcript 208 | 16,769 |
| **All** | ~2.5 billion characters of text | **586,602** |

### 4.2 Access model (RBAC fields)

A user **U** may read a document **D** if any of these holds:

1. `D.visibility == "group"`: everyone in the group (e.g. Inazuma policies).
2. `D.visibility == "division"` and `U.division == D.division`.
3. `D.visibility == "department"` and `U.division == D.division` and `U.department ∈ D.departments`.
4. `U.email ∈ D.participants`, whatever the visibility. Participants always get access.
5. *(App policy layer, not stored in the data)*: HR/exec overrides, e.g. the Group CEO sees everything, HR sees HR documents across divisions.

| Division | group | division | department | participants |
|---|---|---|---|---|
| inazuma | 24 | 971 | 42,056 | 14,825 |
| redwood | 0 | 329,666 | 54,708 | 127,583 |
| apex | 0 | 3,648 | 12,208 | 913 |

**How visibility was assigned (Redwood):**
- Gmail → participants: the mailbox owner plus internal participants.
- Personal Drive (`drive_area = users`) → owner + collaborators.
- Confluence with `confidentiality: restricted*`, or the `people-ops` / `finance-and-legal` spaces → the owning department.
- Slack channels:
  - `#people-ops` → People.
  - `#finance` → Finance & Legal.
  - `#eng-security` → the engineering group.
- Jira `internal-support` → Operations/IT, plus reporter and assignee.
- HubSpot and Fireflies → go-to-market (GTM) departments + Product.
- Drive docs whose title or tags (not the body) indicate hiring or people topics → People.
- Everything else → division.

**Inazuma:** emails and chats → participants. Sales, CRM and invoices → sales/business departments. Résumés and HR material → HR. Policies → group.

**Apex:** channel/department based; 1:1 and mentoring events → department (see known issue K3).

### 4.3 Example rows (truncated)

**Inazuma, email (participants-only)**
```json
{ "doc_id": "inz-email-4226322d-…", "division": "inazuma", "source_type": "email",
  "category": "internal", "doc_subtype": "email",
  "title": "HR Synergy: Discussing Cross-Departmental Goals for Upcoming Quarterly Reviews",
  "text": "From: Ravi Kumar <ravi.kumar@inazuma.com>\nTo: Rohan Varma <rohan.varma@inazuma.com>\nDate: 2012-03-18 …",
  "date": "2012-03-18", "author": "ravi.kumar@inazuma.com",
  "visibility": "participants", "departments": [],
  "participants": ["ravi.kumar@inazuma.com", "rohan.varma@inazuma.com"],
  "metadata": {"thread_id": "THR_20241104_d2b538", "importance": "High"} }
```

**Inazuma, sale (department-restricted, structured record rendered as text)**
```json
{ "doc_id": "inz-sale-0", "source_type": "sale", "category": "crm", "doc_subtype": "sale",
  "title": "Sale #0: product B07JW9H4J1 to customer hungc",
  "text": "product_id: B07JW9H4J1\ndiscounted_price: ₹399\nactual_price: ₹1,099\ndiscount_percentage: 64%\ncustomer_id: hungc\nDate_of_Purchase: 2013-02-06",
  "date": "2013-02-06", "visibility": "department",
  "departments": ["BPO", "Business Development", "Management", "Sales"] }
```

**Inazuma, policy (group-wide)**
```json
{ "doc_id": "inz-policy-it-asset-management-policy", "source_type": "policy", "category": "policies",
  "title": "IT Asset Management Policy",
  "text": "Inazuma.co \nIT Asset Management (ITAM) Policy \n1. Introduction …",
  "date": null, "visibility": "group" }
```

**Inazuma, résumé (HR only)**
```json
{ "doc_id": "inz-resume-000e3eb2-…", "source_type": "resume", "category": "hiring",
  "title": "Resume: Professional Summary",
  "text": "Professional Summary\nResults-driven Banking Professional with 15+ years …",
  "visibility": "department", "departments": ["HR"] }
```

**Redwood, Slack thread (division-wide)**
```json
{ "doc_id": "dsid_207184bb…", "source_type": "slack", "category": "eng-infra", "doc_subtype": "thread",
  "title": "#eng-infra: region placement costs",
  "text": "Alex: Quick cost comp across regions for reserved vs on-demand GPUs. …\nMaria: Got it — opening link now. …",
  "date": "2024-03-15", "author": "Alex", "visibility": "division",
  "metadata": {"channel": "eng-infra", "thread_ts": "1710501234", "participants": ["Alex","Maria","Ryan","Sophia","infra-bot"]} }
```

**Redwood, Gmail thread (participants-only)**
```json
{ "doc_id": "dsid_1b3840b2…", "source_type": "gmail", "category": "leadership_update", "doc_subtype": "email_thread",
  "title": "Private upgrades: beta plan w/ design partners (VPC + on-prem) — approvals + timeline",
  "date": "2025-05-14", "author": "vivek.kulkarni@redwoodinference.com", "visibility": "participants",
  "participants": ["vivek.kulkarni@…", "connor.obrien@…", "irene.choi@…", "markus.klein@…"],
  "metadata": {"thread_id": "gmail-20250514-…", "mailbox_owner": "vivek_kulkarni", …} }
```

**Redwood, Confluence (restricted to a department)**
```json
{ "doc_id": "dsid_ddf655ed…", "source_type": "confluence", "category": "security-and-compliance",
  "doc_subtype": "risk-and-exceptions", "title": "Access Certification FastPath Guideline",
  "date": "2027-01-15", "author": "aisha.patel@redwoodinference.com",
  "visibility": "department", "departments": ["Security & Compliance"],
  "participants": ["aisha.patel@redwoodinference.com"],
  "metadata": {"space": "security-and-compliance", "owner_team": "security", "status": "published",
               "last_updated": "2027-03-01", "reviewers": ["Liam O'Connor", …]} }
```

**Redwood, Google Drive (subtype classified from title, tags and opening text)**
```json
{ "doc_id": "dsid_acaf4900…", "source_type": "google_drive", "category": "customer-success", "doc_subtype": "plan",
  "title": "Adoption Velocity Radar — Customer Implementation Compact",
  "text": "## Summary\nOne-page compact tracker designed for weekly check-ins …",
  "visibility": "division",
  "metadata": {"owner": "Priya Singh", "drive_area": "shared_drives", "doc_type": "doc", "collaborators": […]} }
```

**Redwood, Jira internal-support (Ops/IT + reporter/assignee)**
```json
{ "doc_id": "dsid_246707d2…", "source_type": "jira", "category": "internal-support", "doc_subtype": "bug",
  "title": "Intermittent long boot delay after suspend/resume … on Dell Latitude fleet",
  "visibility": "department", "departments": ["Operations / IT"],
  "participants": ["aisha.patel@redwoodinference.com", "liam.chen@redwoodinference.com"],
  "metadata": {"key": "INT-1000001", "status": "In Progress", "priority": "P2", "severity": "Sev2"} }
```

**Apex, Slack (department)**
```json
{ "doc_id": "apex-slack_engineering_backend_2026-01-01T11:43:00", "source_type": "slack",
  "category": "engineering_backend", "doc_subtype": "artifact", "title": "#engineering_backend",
  "text": "Jax: stuck on enforcing aws cost-tagging via terraform …\nLiam: Can you confirm …",
  "visibility": "department", "departments": ["Engineering"],
  "metadata": {"actors": ["Jax","Liam","Tasha","Yusuf"], "tags": ["slack"], "is_incident": false, "day": 0} }
```

**Apex, simulation event (1:1)**
```json
{ "doc_id": "apex-EVT-1-1on1-52", "source_type": "1on1", "doc_subtype": "sim_event", "title": "1On1",
  "text": "event_type: 1on1\nsummary: 1:1 between Jax and Deepa.\nparticipants: [\"Jax\", \"Deepa\"]\nmessage_count: 4",
  "visibility": "department", "departments": ["Engineering"], "participants": [] }
```

### 4.4 `doc_subtype`

Where the source has a native type, we keep it:
- Jira/Linear issue type
- Confluence space sub-folder, e.g. `runbooks`, `design-specs`, `postmortems`
- Gmail → `email_thread`, Slack → `thread`, Fireflies → `meeting_transcript`, GitHub → `pull_request`

Where the source has no type (e.g. Google Drive), a keyword classifier (`SUBTYPE_RULES` in `merge_datasets.py`) reads the title, tags and opening text and checks the rules in this order:

> hiring → people → postmortem → runbook → spec → decision → plan → report → meeting_notes → finance_legal → sales → guide → notes → `other`

Sensitive classes (hiring, people) are checked first so they win ties. About 4% of Drive docs end up as `other`.

Top subtypes: thread 285,604 · email_thread 121,390 · issue 18,345 · crm_account 15,016 · runbook 14,184 · product_review 13,510 · sale 13,510 · email 11,928 · sim_event 11,058 · meeting_transcript 10,173 · pull_request 8,052 · …

### 4.5 Structured tables (never embedded)

**`employees.parquet`**: 1,476 people across the three divisions.
```
emp_id=emp_0431  name=Raj Patel  email=raj.patel@inazuma.com  division=inazuma
department=Engineering  title=null  level=EN14  reports_to=emp_0000  is_active=True  source=enterprisebench
```
Apex staff = 48 (internal actors only, with vendors and customers excluded; 4 have departed, so `is_active=False`).

**`hr_records.parquet`**: 1,260 Inazuma HR rows (**sensitive**). Numbers are stored as strings.
```
emp_id=emp_0431 salary=51000 date_of_joining=2012-01-03 performance_rating=5 age=28 gender=Male
marital_status=Married total_casual_leaves=8 remaining_casual_leaves=1 total_sick_leaves=10
remaining_sick_leaves=5 total_vacation_leaves=15 remaining_vacation_leaves=10 total_leaves_taken=17
```
These are only reachable through permission-checked **tools** (MCP layer), never through vector search. Ground truth for leave entitlements: **8 casual + 10 sick + 15 vacation**, which is the fact the "30 paid leaves, unlimited sick leave" hallucination gets wrong.

**`questions.parquet`**: 678 eval questions with `gold_answer` and `expected_doc_ids`. Every expected doc exists in the corpus.

| Division | Question types |
|---|---|
| redwood (600) | basic 175 · semantic 125 · metadata 100 · intra_document_reasoning 40 · project_related 40 · constrained 30 · completeness 20 · conflicting_info 20 · info_not_found 20 · miscellaneous 20 · high_level 10 |
| apex (78) | PERSPECTIVE 30 · SILENCE 27 · COUNTERFACTUAL 21 |

**Derived query tables `t_*` in `company.db` (N37, built 2026-11-10, version t2).** Rebuilt from documents by `scripts/ingest/build_tables.py` (17 s); every row except the directory carries `doc_id`, so it inherits that document's access.
| Table | Rows | Source | Normalized columns |
|---|---|---|---|
| `t_tickets` | 41,874 | Redwood Linear 35,304 + Jira 6,118 (`metadata`), Inazuma IT 162 (record text), Apex Jira 290 (`simulation_snapshot.json`, matched to `apex-<id>` docs) | `state` not_started / in_progress / waiting / blocked / done; `is_open`; `priority` urgent / high / medium / low (raw kept in `priority_raw`); `severity` sev0–sev4; `customer_impact` high / medium / low / none |
| `t_deals` | 15,016 | Redwood HubSpot `metadata` | `arr_min` / `arr_max` from the ARR range text; lists as JSON |
| `t_sales` | 13,510 | Inazuma sale record text | prices as numbers (INR), discount % |
| `t_clients` | 399 | Inazuma client record text | revenue as a number; rep resolved to a name |
| `t_people` | 1,476 | `employees` + Inazuma `employees.json` (titles from the `Experience` text, 142 distinct; skills) | manager name resolved; **no salary / ratings / leave** (D34) |
Gaps that stay: Apex has no titles, levels or managers anywhere in its data (only names + departments); 14 Inazuma people have no parsable title.

### 4.6 Date ranges (these are synthetic, so don't trust "now")

| Division | Dated docs | Range | Undated |
|---|---|---|---|
| inazuma | 39,647 | 2012 → 2025 (mostly 2012–2022) | 18,229 |
| redwood | 402,326 | 2024 → **2035** (the dataset invents future dates) | 109,631 |
| apex | 16,752 | 2024-06 → 2026-04 (a 2026 simulation) | 17 |

### 4.7 Known issues / quirks

| ID | Issue | Decision |
|---|---|---|
| K1 | 38% of Redwood Slack threads have no date; the source timestamps are fake (2037, 2106) | Leave null; never invent dates |
| K2 | ~11,950 docs contain a literal `\n`, mostly inside code snippets | Accepted (legitimate in code) |
| K3 | Apex 1:1 / mentoring events were `visibility=department`, though they are private conversations | **Fixed** (normalizer v2): participants-only, actors → emails. 657 docs |
| K4 | Apex had a date with Unicode hyphens (`2026‑04‑10`); Apex dates bypassed `norm_date` | **Fixed** (normalizer v2) |
| K5 | Redwood Slack `author` is a first name only ("Alex"), and first names are ambiguous | Keep as-is; Slack is division-visible anyway |
| K6 | Inazuma Leave Policy PDF has `[Number]` placeholders | **Open:** fill with 8/10/15 to match HR records |
| K7 | Apex Jira rows often contain only the title as text | Accepted (source limitation) |
| K8 | 823 Inazuma records (and 4 Redwood files) share a doc_id with another record | First occurrence wins in the seed (unchanged behaviour); now counted and reported by the merge |
| K9 | Apex `category` is derived from the department, so a department change is a *content* change, not ACL-only | Accepted; noted because it affects which ingestion path such changes take |
| K10 | Redwood sources name ~9,200 internal people (`@redwoodinference.com`) who are not in the 167-person directory, so they cannot sign in. 5,114 of 127,591 participants-only docs (4%) have **no** directory member and are readable only by the Group CEO | **Open:** accept, or synthesize directory entries (department unknown) for frequent internal participants |
| K11 | **GPU unavailable to Ollama:** Ollama 0.34.4 logs `NVIDIA driver too old … driver=535 required_driver="550 or newer"`, disables CUDA and falls back to Vulkan, which only sees `llvmpipe` (a software device on the CPU). The system service embeds at < 1 chunk/s; a CPU-only Ollama at ~2–4 chunks/s. Also affects `llama3.2` chat (a `/api/chat` timed out after 7m58s on Sep 25) | **Resolved 2026-11-07:** driver 570.133.07 installed (no Ubuntu upgrade). Ollama now runs nomic-embed-text fully in VRAM (323 MB of 4 GB, RTX 3050 Ti): **~60–70 chunks/s** vs ~3 on CPU |
| K12 | **Stale snippet window on update (found 2026-11-04, Q: how is an indexed doc updated?):** the ingest commit replaces the body at once, but the `chunks` offsets still belong to the old version until the indexer re-chunks. In that window `Retriever.search` reads `body[char_start:char_end]` of the NEW text with OLD offsets and can return a shifted or wrong snippet. `retrieve.py` selects `doc_version` but never compares it with `documents.version`. Also: `VectorIndex.replace` is delete-then-add (not atomic), so for a moment a doc has no vectors (keyword leg still finds it) | **Fixed 2026-11-07:** `Retriever.search` compares `chunks.doc_version` with `documents.version` (version bumps only on content change); on mismatch it re-chunks the current body and uses the chunk with the same `chunk_hash`, or drops the hit. The delete-then-add gap is closed by E15 |
| K13 | **GPU thermal throttling during long runs (2026-11-07):** after ~5 min of indexing the RTX 3050 Ti sits at 90 °C with the clock at 210 MHz of 2,100 (`clocks_event_reasons` 0x20 = SW thermal slowdown); throughput falls from ~64 to ~10–15 chunks/s. The GPU shares the laptop's cooling with the CPU, which was also busy (tracker-miner, mysqld) | **Open:** cooling (hard surface / stand, clean vents, max fan profile), fewer other CPU loads during runs; possibly cap GPU power (needs sudo, may be unsupported on laptops) |
| K14 | **Head-of-line blocking on the embedder (2026-11-07):** query latency p50 2.4 s while bulk indexing runs: the 10 ms query embedding waits behind 32-chunk indexing batches in the same Ollama queue on a throttled GPU. Retrieval itself: vector 67 ms p50 (exact, 53k vectors), FTS5 114 ms p50 | **Open:** separate online lane (second Ollama instance or priority), smaller bulk batches, rate-limited backfill |
| K15 | **Thermal shutdown mid-run corrupted the newest LanceDB version (2026-11-07 22:58):** the laptop powered off from overheating during the backfill (79,168/119,176 docs). LanceDB's newest commit, version 1738, was left as three 0-byte files (manifest, transaction, data fragment) that never reached disk; `latest_version_hint.json` pointed at it, so every open failed with `Invalid range 0..0`. SQLite (WAL) was intact (`quick_check` ok) | **Recovered 2026-11-08:** moved the three empty files to `data/index_quarantine_v1738/` (not deleted), set the hint to 1737. Version 1737 opens with 308,627 rows, and its chunk_ids equal SQLite's `chunks` one-to-one (0 missing, 0 extra), so the lost batch was never recorded in SQLite and the backfill redoes it. Confirms the write order (LanceDB first, then one SQLite commit). Prevention: startup self-check that opens the table and falls back to the newest readable version; cooling (K13) |
| K16 | **Playground treats the whole question as search text** (2026-11-10). Query: "was there production issue recently? show me 1 line summary only, no details needed. Also let me know if this was sev1". (1) No answer step (F13 LLM 🔜), so format instructions ("1 line summary", "is it sev1") cannot be followed: it returns passages. (2) The instruction words are searched too: "summary"/"details" pulled #incidents threads *about* summaries, DMs and a USB-cable support chat; the bare query "recent production incident sev1" retrieves incident and severity docs. (3) "Recently" has no meaning to search: no date filter or recency ranking, and Redwood dates run 2001–2035 (future-dated synthetic data), so "recent" is undefined without a reference date | mitigated (D31) | Answer step built 2026-11-10: the question is split into search terms / main question / yes-no parts / time window; "recently" = 30 days up to a reference date (UI field, default today), applied inside both search legs |
| K17 | **Small answer model (llama3.2:3b) guesses and drops parts** (2026-11-10). Seen: claimed "Sev1: Yes" with no passage stating a severity (prompt said "never guess"); "quotes" are paraphrased; question parser sometimes tags an explicit-date question as "recent" (filtered the right doc out), labels a "who" question yes/no, or drops a yes/no part ("was the invoice affected?") | open (mitigated) | Code-side guards (D31): yes/no verdicts only from a quote found in the cited passage (fuzzy, 0.85, case/space/punctuation-insensitive) + a narrow second judgement; explicit date in the question overrides relative windows; only questions starting like yes/no count. 2026-11-10 later: the model's own quote+judge still let a wrong "Sev1: No" through (it quoted an unrelated sentence and agreed with itself) and missed a "[SEV1]" title, so evidence finding moved to code (D33). Remaining: dropped sub-questions, conservative "not stated" when the evidence is paraphrased, answer quality on multi-part questions. Next: a scored answer eval on the golden set; a larger model if quality is insufficient |
| K19 | **Vector leg weaker than expected** (E21): hit@10 0.704 overall and 0.30 on *semantic* (paraphrased) questions, where embeddings should be strongest | open | E22 (2026-11-10): index consistent (re-embed cosine 1.0000), no truncation, titles embedded; cause seen is topic crowding; a cross-encoder reranker lifts hit@1 0.632 → 0.693 and semantic hit@10 0.552 → 0.640, but costs ~4.7 s on CPU; bge-m3 comparison pending (K20). Earlier list: chunk text is embedded without title/source context; possible silent truncation in Ollama (`num_ctx` default vs chunk length); nomic `search_query:`/`search_document:` prefixes are applied (check); compare with another local embedding model; error analysis on the 71 questions neither leg finds |
| K20 | **GPU heat limits sustained GPU work** (2026-11-10): RTX 3050 Ti Laptop idles at 76–81 °C (10 W, lowest clock) and reaches the 87 °C guard after ~20 s of full load; ~100 back-to-back llama calls (planner eval) reached 90 °C and the driver throttled to 210 MHz (latency 1.5 → 5 s). A parallel CPU job heat-soaks the shared cooler: the guard paused the GPU job for 70 min (never reached 75 °C). The first guard loop also froze itself (`pgrep -f` matched its own shell) | open | Jobs now run one at a time; one watchdog (anchored process match) guards 87/75 and reports stalls; ~~evals wait for ≤ 80 °C before each GPU call~~ removed 2026-11-11 (user): queries and evals run unguarded; the driver protects the hardware itself (throttles at 87 °C, slows at 97, shuts down at 100) and a query writes nothing a shutdown could corrupt. Guards stay only for long jobs that write the index (K15). Proposed to the user: cap the GPU clock (`sudo nvidia-smi -lgc 300,1200`, undo `-rgc`) for steady work. 2026-11-10: user approved 90 °C pause / 82 °C resume for read-only scoring jobs (checkpointed; a shutdown loses minutes, not data); indexer keeps 87/75. Result: only the warm-up got faster; heat-soaked steady state ~2–3 q/min, ~90% resting |
| K21 | **Planner residual errors** (E23): wrong table on ambiguous words ("sales" = retail sales or deal pipeline), department vs title for "engineering managers", superlatives without a cue word can route to documents | open | Code rules cover the systematic slips (D35); remaining are model judgement. Measure on a fresh held-out set; consider a bigger planner model if GPU heat allows |
| K22 | **No single plan: the model never decides where data lives or how to combine it** (2026-11-11, user review). Today two separate model calls run blind to each other: `understand` (search terms + time window for documents) and `plan_lookup` (one table lookup), with a regex cue gate in front. Live: "give me recent sev 1 issue" never reached the model (gate missed "sev 1" / singular "issue") → documents only; "what caused the latest sev1 incident?" needs a table step (find the latest sev1) then a document step (its postmortem), which the design cannot chain; "recent" is a date window for documents but a sort for tables | open | Proposed (user direction): one planner call → an ordered plan of steps over all sources (tables + document collections), with later steps using earlier results, then sort/rerank and answer; code validates and executes; measure model plan vs rules-only vs no plan (E24) |
| K23 | **A table step finds records the search cannot read** (2026-11-11, E27). Tables hold every record (t_tickets 41,874) but the search index is the subset: Redwood jira 748/6,118 docs, linear 3,739/35,304, slack 46,838/285,547, gmail 12,575/121,380, hubspot 1,597/15,016 (Apex and Inazuma fully indexed). Live: the newest sev0 SUP-112358 has 0 chunks, so the follow-up documents step (use_results_of) cannot find it, even by its exact key; it returned other incidents. Also a carried key is lost among long query words | open | Proposed: a step that uses table results reads those records' own documents directly by doc_id (rows carry it), then searches for related threads; and/or index the documents behind table rows first |
| K24 | **The planner is never told about ticket labels** (2026-11-11, E27). t_tickets.issue_type comes from Jira/IT only; Redwood Linear (35,304 tickets) has none, and the kind of work is in free-form labels (bug, bugfix, production-bug, prod-bug ...). t_tickets DOES store them (`labels`: Linear 35,303/35,304, Jira 6,114/6,408; 117 urgent tickets carry a bug-like label), but catalog.py does not list the column, so the planner prompt never mentions it and "P0 bugs" finds 1 ticket. (First written as "labels not kept in t_tickets": wrong, corrected after checking the table) | open | Add `labels` to the catalog (op contains); optionally a normalized `kind` column (bug / incident / task / request) from issue_type + labels (pending the user) |
| K25 | **A table step cannot OR across columns** (2026-11-12, E31). Filters are ANDed. "P0 bugs" needs urgent AND (issue_type = Bug OR labels contains bug): Jira/IT say bug in issue_type, Redwood Linear only in labels. Every planner so far (external LLM #1, Claude) picks issue_type = Bug and gets 1 row instead of ~118 | fixed 2026-11-12 | D44: OR groups in the filter spec. (A `kind` column was proposed first, but building it from 16,589 free-form labels needs a hand-written word list, which the user ruled out.) "P0 bugs" -> urgent AND (issue_type Bug OR labels contains bug) = 118 tickets, written by the planner itself |
| K26 | **Yes/no checks could not see a record's table fields** (2026-11-12, user report). "was there a production issue recently? 1 line summary only. Was it sev1?": the plan found INT-9821 (severity sev1 in t_tickets) and the answer said Sev1, but the check marked "Was it sev1?" not stated: it only quotes sentences from document passages, and the ticket text never says sev1 (severity lives in the tool's fields) | fixed 2026-11-12 | A record read for a later step (K23) now starts with a code-written line of its table fields ("Record fields (table T1): ... severity: sev1; ..."), so the check can quote it; re-run: yes, quoting that line. Plans with only table steps run no check (the answer and the code-written records line carry it) |
| K27 | **LanceDB keeps every table version** (2026-11-12): `data/index` is 8.9 GB (8.8 GB `data/`, 2,372 versions) for 365,623 vectors, i.e. about 1.1 GB of live vectors (365,623 × 3 KB) plus fragments that only old versions reference. `optimize()` compacts but nothing calls `cleanup_old_versions()` | open | Proposed (not done, user's call): keep the last N versions or the last few days with `cleanup_old_versions`, after the startup self-check (K15) exists so a rollback target is always kept |
| K28 | **`--watch` mode never calls `optimize()`** (2026-11-13): `scripts/index/indexer.py` calls `vx.optimize()` only after the loop exits, and with `--watch` the loop never exits; `drain_outbox()` has no periodic optimize (only `backfill()` does, every 200 batches). A continuously running indexer therefore never compacts the small fragments that each outbox batch writes, and, once an IVF-PQ index exists, never adds new rows to it (they stay in the exact-scanned unindexed part, so search stays correct but slows). **Fixed 2026-11-13:** `OptimizeSchedule` (company_ai/index/indexer.py) runs `optimize()` in watch mode at most every `--optimize-every` s (default 600) and only after outbox writes; Ctrl+C on a watch run still optimizes before exiting. Unit-tested (fake clock); not run against the live index. |
| K29 | **Keyword search hung for minutes on collection-limited steps** (2026-11-14, found by the answer eval): with a source filter (division + source_type) SQLite planned the FTS join from `documents` (index documents_div_src) and re-ran the MATCH for every chunk: 260 s for one redwood docs query. The retrieval eval never hit it (no source filter). | fixed | `CROSS JOIN` pins FTS first (`retrieve.py keyword_hits`): 0.36 s, identical 40 rows; 64 tests pass. Running playground needs a restart to pick it up |
| K30 | **Date in the embedding header adds noise** (2026-11-15, user review): every chunk is embedded with 'title · source · category · date'; a date carries little meaning for semantic search, is the same for all chunks of a document, and date questions are served by the date filter column. | TODO (later) | Drop the date from `header()` in `chunking.py` (keep title/source/category), bump CHUNKER_VERSION, re-embed, compare retrieval (E-run) before switching. Not now: needs a full re-index |
| K31 | **Own chunker where a library would do** (2026-11-15, user review): `chunking.py` is ~150 lines of custom recursive splitting; D16 compared it only with fixed-size chunks. LangChain's RecursiveCharacterTextSplitter covers most of it: `add_start_index=True` gives character positions (end = start + length), so chunks can stay spans into the body. It does not detect chats or emails by itself: needs per-source separators (messages: line breaks; Gmail: the '---' separator, then paragraphs). Bonus: the splitter can size chunks in real tokens via the embedding model's tokenizer (`from_huggingface_tokenizer`), removing the ~4 chars/token guess that IDs/code can overrun (silent truncation past 512 tokens). | TODO (later, with K30) | Replace the splitting core with the library + a source-type -> separators map; keep spans, chunk_hash, header and the never-split-a-message rule; check offsets stay exact (whitespace stripping) and that chunks match or beat today's retrieval in the same re-index as K30 |

---

## 5. Storage architecture

```
 source event          1. RAW LANDING        2. SQLite  data/company.db  (source of truth)          3. LanceDB  data/index/
 (Slack msg, email, ─► data/raw_events/  ─►  documents      slim row per doc: ACL, hashes,   ─indexer─►  one row per chunk:
  Confluence edit…)    one JSON per event     │              version, source_ref, body_ref               chunk_id + vector +
                       exactly as received    ├ document_body full cleaned text (≤ 1 MB)                 copied filter/ACL columns
                                              ├ data/blobs/   bodies > 1 MB, content-addressed files     (vectors only: no text)
 originals stay in data/raw/ ◄─ source_ref ───┤ chunks        chunk map: doc, version, char offsets, hash
                                              ├ chunks_fts    FTS5 keyword index over chunk text
                                              └ outbox, index_state, cursors, dead letters, employees, hr_records
```

| Store | Role | Why |
|---|---|---|
| **`data/raw/`** (downloads) | The originals (PDFs, JSON, Parquet rows) | Never copied; each doc points to its original via `source_ref` |
| **`data/raw_events/`** | Immutable log of every feed event as received | Fix a normalizer → replay; never re-fetch from sources |
| **SQLite `documents`** | Slim row per doc: identity, ACL, hashes, version, tombstone, `source_ref`, `body_ref` | Fast ACL checks and scans; transactional ingestion rules |
| **SQLite `document_body`** / **`data/blobs/`** | Full cleaned text (inline ≤ 1 MB, else a file named by SHA-256) | Chunker and citations need the text; deletes can really purge it |
| **SQLite `chunks` + `chunks_fts`** | Chunk map (offsets into the body) + FTS5 keyword index | Single source of truth for chunks; ranked keyword search without a second engine |
| **LanceDB `data/index/`** | `chunk_id` + vector + copied filter columns (division, source_type, date, visibility, departments, participants) | ANN search with ACL filtering *inside* the search; on disk; rebuildable from SQLite |
| **SQLite `employees`, `hr_records`** | Structured people data | Reached only through permission-checked tools, never embedded |

Both stores sit behind small interfaces (`DocStore`, `VectorIndex`), so moving later to Postgres + pgvector (the production-like alternative, which needs a server) is a contained change.

---

## 5b. Design evaluations (questions raised, options weighed, outcome)

Kept in full so later readers see *why*, including where an earlier answer was corrected.

### E1. Why a Parquet middle stage at all? Why not straight into the vector DB?
- **Options:** (a) parse sources and embed directly into the vector DB; (b) parse → clean staging → embed.
- **Evaluation:** the vector DB holds *chunks*, not documents; there are several consumers (vector index, keyword search, HR tools, eval harness); parsing takes minutes but embedding takes hours, and six parsing bugs surfaced in the first session, each of which would have forced a full re-embed under (a).
- **Why Parquet specifically:** my default for a columnar, compressed batch snapshot that streams to disk (it was *not* from a memory or instruction). DuckDB, SQLite, JSONL or Postgres would also have worked.
- **Outcome:** (b). Parquet became the one-time **seed snapshot** only (D4, D7).

### E2. Data arrives incrementally: rebuild the Parquet every time?
- **No.** Rebuilding is a bootstrap for static datasets. Ongoing data is processed **one event at a time**: normalize → upsert by `doc_id` with hashes → re-embed only what changed; deletes and ACL changes handled explicitly; sync cursors; periodic reconcile.
- **Outcome:** incremental pipeline (D7); the newest ~5% per division is held back and replayed as a simulated live feed (D9).

### E3. Which datastore does the feed write to?
- **Options:** SQLite + LanceDB · Postgres + pgvector (one DB, needs a server) · Qdrant + SQLite · Parquet + DuckDB.
- **Evaluation:** everything must be local, free, and fit a 30 GB / 4 GB-VRAM laptop; needs transactions for the ingestion rules, and upsert/delete/filter in the vector store.
- **Outcome:** raw landing files + SQLite (truth) + LanceDB (vectors) (D8). Postgres stays the documented migration path.

### E4. Why LanceDB and not ChromaDB (the more popular choice)?

| Concern | ChromaDB | LanceDB |
|---|---|---|
| RAM on a 30 GB laptop | HNSW in RAM: full corpus ≈ 1.6–1.8M chunks × 768 dims ≈ 5.5 GB + ~1 GB graph. Feasible but competes with Ollama | Disk-based, memory-mapped |
| Ranked keyword search | Substring filter only, locally | Built-in FTS + hybrid ranking |
| ACL filters on list fields (`departments`, `participants`) | Metadata historically scalar-only (to re-verify for current versions) | List columns + SQL filters inside the search |
| Versioning / rollback | No | Yes, every write is a version |

- **Correction (2026-11-04):** my first estimate (3–5M chunks, 10–15 GB, "tight to impossible") was too high. From the real corpus (2.5B chars ≈ 634M tokens) it is ≈ 1.6–1.8M chunks ≈ 6–7 GB. *Refined after building the chunker:* overlap gives 3.5 chunks/doc ≈ 2.0M chunks ≈ 6.2 GB of vectors. Memory is a modest advantage, not a deciding one. "Fine for a 50k-doc prototype" meant: 50k docs ≈ 150k chunks ≈ 0.5 GB, where storage location doesn't matter.
- **Later shift (E9):** with keyword search moved to SQLite FTS5, LanceDB's FTS advantage no longer applies to us. **The remaining deciding reason is list-valued ACL filtering inside the vector search**, plus lower RAM and versioning. The margin over Chroma is narrower than first stated.
- **Outcome:** LanceDB (D10); swapping is one file behind `VectorIndex`.

### E5. Why 768 dimensions?
- The dimension is fixed by the embedding model, not chosen freely. `nomic-embed-text` v1.5 (the proposed model) outputs 768.

| Model | Dims | Vectors for ~1.7M chunks |
|---|---|---|
| bge-small-en-v1.5 | 384 | ~2.6 GB |
| nomic-embed-text v1.5 / bge-base | 768 | ~5.2 GB |
| mxbai-embed-large / bge-large | 1024 | ~7 GB |
| OpenAI text-embedding-3-small (paid, ruled out) | 1536 | ~10 GB |

- More dimensions = finer distinctions but linearly more RAM, disk and search time; gains flatten past ~768. nomic v1.5 is Matryoshka-trained (can be truncated to 512/256/128); LanceDB's PQ index also compresses vectors for search.
- A measured comparison (nomic 768 vs nomic 256 vs bge-small on the eval set) was offered; **the user declined it**.
- **Outcome:** `nomic-embed-text` v1.5 at 768 dims via the existing Ollama (D17).

### E6. Chunk at ingestion time or at index time?
- **Outcome:** at index time, in the indexer (D16). The store keeps whole documents; chunks are derived, so changing the chunker or the model is a re-index, not a re-ingestion. Design in section 7b.

### E7. Replays and data consistency
- Guards (all implemented and tested): event_id dedupe, `source_ts` ordering, tombstones, transactional outbox, cursor-in-transaction, atomic raw landing, dead letters, `--reprocess`, reconcile, query-time ACL re-check. Details in section 7.

### E8. Is the real document stored in SQLite as a text blob? Why not just a reference to a file?
- **What is stored:** the complete *cleaned text* (not the original file). Lossless for text sources; JSON records flattened to `key: value`; PDFs lose layout, tables and images.
- **Pure reference to the raw original:** rejected. The raw file isn't the searchable document (PDFs would be re-extracted on every read, JSON re-normalized), and in a real company the "original" is a live system (Slack, Confluence) that changes underneath you, breaking chunk offsets and citations.
- **Reference to a cleaned-text file per doc:** workable, but loses what SQLite gives for free: atomicity with the row (needs write-file → commit → orphan GC), purge-on-delete in one step, and speed for small values.
- **Outcome:** cleaned text stays in SQLite; **originals stay in `data/raw/`**, referenced by a new `source_ref` column for "open original" citations and audits (D18).

### E9. Can the same SQLite map chunks?
- **Yes**, and it is better than the first sketch (chunk text inside LanceDB). A `chunks` table stores `chunk_id`, `doc_id`, `doc_version`, `char_start/char_end` into the body, `chunk_hash` (embedding-cache key), model and chunker version. Chunk text is *derived* from the body by offsets, not copied.
- LanceDB keeps only what must be inside the search: `chunk_id`, vector and the filter columns. **ACL columns must still be copied into LanceDB**: the ANN search can't join SQLite mid-search, and filtering after the search can return 10 hits of which the user may see 0.
- **Keyword search:** (1) LanceDB FTS, with the chunk text copied there; or (2) **SQLite FTS5 over chunks**, contentless (index only, text stays in the body), with the app fusing vector and keyword results. Chose **(2)**: one source of truth, no duplicated text, and keyword search works even without the vector index (D19). Verified: FTS5 phrase search finds exact IDs like `"INT-1000001"`.

### E10. How much can a column hold? Do lookups stay fast with long text values?
- **Limits:** SQLite's default max value is 1 GB (compile-time up to ~2 GB); the DB can reach ~281 TB. We store extracted text, which is far smaller than the files (a 500-page PDF ≈ 1–2 MB of text). Corpus: 13,520 docs > 10 KB, **16 > 100 KB, 0 > 1 MB**; average 4.3 KB, max 456 KB.
- **How it's stored:** rows live in 4 KB B-tree pages; a value that doesn't fit spills into a chain of **overflow pages**. Lookups by primary key stay fast (measured: 2,000 random ACL lookups in 48 ms) because the B-tree search doesn't touch overflow pages.
- **Flaw found in the first schema:** SQLite reads a row's columns left to right, so reading a column stored *after* a long value means walking that value's overflow chain. `text` sat before `visibility`/`departments`/`participants`/hashes, so every ACL check or reconcile on a long doc read through its body.
- **SQLite's guidance:** values under ~100 KB read faster from the DB than from separate files; above ~100 KB, separate files win.
- **Outcome (D20):** (1) **split the body** out of `documents` into `document_body`, so `documents` is slim (ACL checks and scans never touch text; long `metadata` is the last column); (2) bodies **> 1 MB go to content-addressed files** in `data/blobs/` (`body_ref = blob:<sha256>`): written before commit, retry-safe because the name is the hash, orphans removed by `gc_blobs()`, released blobs removed after commit only when no other doc references them. This affects 0 docs today: insurance for large future files, similar to what Postgres TOAST does automatically. (3) Chunk text is read by offsets only for the ~10 chunks returned per query.
- **Measured after the split:** 2,000 random ACL lookups 48 ms → **16 ms**; full scan on `visibility` 0.9 s → **0.20 s**. Every live doc has exactly one body; tombstones have none.

### E11. Where does the embedding cache live?
- **Options:** (a) a separate `embed_cache(chunk_hash, model, vector)` table; (b) reuse the vectors already in the doc's LanceDB rows, looked up by `chunk_hash` before re-embedding.
- **Evaluation:** (a) would duplicate every vector (~6 GB at full scale) and need its own eviction. (b) costs one read of the doc's existing rows, and the table is per model, so the model is implied.
- **Outcome:** (b) (D23). Measured in tests: editing a long doc re-embeds only the changed chunks.

### E12. How much overlap, and may overlap cut text?
- The first chunker carried only *whole* trailing pieces. Testing showed documents with paragraphs longer than the overlap budget got **no overlap at all**.
- **Outcome:** conversations carry whole messages only (never cut a message). Other sources carry the tail of the last paragraph from a word boundary when no whole piece fits (D24).

### E13. Embedding speed on this laptop (blocked: K11)
- Measured: system Ollama (Vulkan → llvmpipe) < 1 chunk/s; CPU-only Ollama ~2.3–3.7 chunks/s (with other apps running). The subset is ~366k chunks → ~27 h on CPU vs ~0.5–2 h on a working GPU.
- **Root cause:** Ollama 0.34.4 needs NVIDIA driver ≥ 550 for CUDA; installed is 535. Pinning Vulkan to the NVIDIA device did not help: in this environment Vulkan only sees llvmpipe.
- **Options:** (a) upgrade the driver to ≥ 550: one system change, fixes the embedder *and* the later LLM layer; needs sudo + reboot. (b) PyTorch + sentence-transformers with CUDA in the venv: works with driver 535 today, ~3 GB download, same nomic weights but loaded with `trust_remote_code`; the LLM would still be on CPU. (c) CPU only.
- **Outcome (2026-11-04):** option (a). `nvidia-driver-570` (570.133.07, from the Ubuntu 20.04 repos, no release upgrade; dry run: 20 installed, 19 × 535 removed) installed by the user. **Verified after reboot (2026-11-07):** `nvidia-smi` 570.133.07; Ollama 0.34.4 holds the model fully in VRAM; benchmark 63 chunks/s (64-chunk batch), 70 chunks/s (256); real indexing ~60 chunks/s → subset ≈ 1.5–2 h. The code is backend-agnostic (`embedder.name/dims/embed_documents/embed_query`).

### E14. How is `doc_id` built? (Q, 2026-11-04)
- Not computed: each source's own key + a division prefix. Redwood keeps `dsid_…` (eval questions reference them); Apex `apex-{doc_id}`; Inazuma `inz-email-{email_id}`, `inz-chat-{conversation_id}`, `inz-itticket-{id}`, PDFs from the file name.
- Identity is separate from content (`content_hash`), so an edit updates the same row instead of creating a new doc.
- **Weakness:** **31,582** Inazuma records (8 sources) get their position in the JSON file as id (`inz-sale-{i}`). An insertion or reorder upstream shifts every later id → fake updates with content swapped between ids. Fine for a static dataset, not for a live feed. Plus K8 duplicate ids. (An earlier count of ~16.7k missed client, support_chat and product_review.)
- **Checked 2026-11-07:** 6 of the 8 sources already carry a unique id the normalizer ignored: `client_id` (400/400), `customer_id` (90/90), `product_id` (1,351/1,351), `sales_record_id` (13,510/13,510), `chat_id` (1,000/1,000), `sentiment_id` (13,510/13,510). The other two have unique composite keys: social posts `(emp_id, Title)` 971/971, GitHub `(repo_name, path)` 750/750. No hash fallback needed.
- **Proposed:** use those keys (normalizer v4) and apply as a migration: old id → delete event, new id → insert, through the store, so the outbox re-indexes only these docs (~31.6k mostly one-chunk docs ≈ 10 min GPU).
- **Outcome (2026-11-07, D28):** done. Finding: the sequential ids (`sales_record_id`, `chat_id`, `sentiment_id`) equal the file position for every record, so 28,020 ids keep their value and only **3,562** change (posts 971, GitHub 750, clients 400, customers 90, products 1,351). Parity: all 57,876 Inazuma docs have identical content and ACL hashes under v4. Migration `scripts/ingest/migrate_ids_v4.py` (N33): 3,561 moved + 1 tombstone carried; 52,999 `source_ref`s rewritten; feed (455 events, 453 manifest keys), `index_scope` and the Parquet remapped; the running indexer processed the 3,562 delete jobs at once (priority 0) and re-indexes the new ids from the outbox (no vector reuse across ids: ~3.6k short chunks). **Proof:** a fresh seed from the remapped Parquet + full feed replay → `VERIFY: PASS`, and the migrated live DB equals that fresh build on (doc_id, content_hash, acl_hash, source_ref) for all 586,512 docs. Backup of the v3 state in `data/backup_v3/` (≈ 5 GB, delete when no longer needed).

### E15. Updating chunks in LanceDB (Q, 2026-11-04)
- LanceDB 0.41 has `update(where, values)` and `merge_insert(key)` (upsert, with `when_not_matched_by_source_delete`). Lance files are immutable, so an update is internally delete + add + new table version (hence `optimize()`).
- We replace **per document**, not per chunk: chunk count changes (5 → 6 or 6 → 4) and per-chunk updates would leave orphans; replace-by-doc is idempotent.
- Which chunks change is found by `chunk_hash` (sha256(header + text)[:32], stored in the LanceDB row and in SQLite `chunks`): re-chunk the whole doc, reuse vectors whose hash exists, embed the rest. Edits early in a doc can re-group a few following chunks; title/date/category changes re-embed all chunks (they are in the header).
- **Proposed:** switch `VectorIndex.replace` (delete then add = 2 commits, a moment with no vectors) to one `merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().when_not_matched_by_source_delete("doc_id IN (…)")` = one atomic commit. **Outcome: done 2026-11-07** (D27); test checks a shrinking doc leaves no orphans and costs exactly one table version.

### E16. Is LanceDB an extension of a conventional DB? (Q, 2026-11-04)
- No. Unlike pgvector (Postgres extension) or sqlite-vec (SQLite extension), it is its own embedded engine: Lance columnar file format (Rust) + Apache Arrow in memory + DataFusion for SQL filters + vector indexes + Delta/Iceberg-style table versions. No server, no joins, no multi-table transactions.
- That is why the split exists: SQLite does transactions/joins (documents, outbox, chunk map, FTS); LanceDB holds vectors + copied ACL columns for prefiltered search.
- Alternative: Postgres + pgvector (one transaction for docs, chunks and vectors; removes the write-order rule D22 and the K12 window) at the cost of running a server; sqlite-vec is less mature. Not adopted; noted for revisiting.
- E14 timing: started the subset run before deciding E14. If natural ids are adopted, only the ~16.7k affected Inazuma docs (mostly one short chunk each, ~5 min of GPU) are re-indexed, provided the id change is applied as a migration (delete old id + insert new id through the store), not a fresh re-seed.

### E17. Should the bulk seed have been modelled as events? (Q, 2026-11-08)
- **Today:** the seed writes 563,426 docs straight into the store from Parquet (~90 s), sharing only the normalizer with the feed. Seed docs have no raw-log entry and no `processed_events` row; their lineage is `source_ref` into `data/raw/`.
- **Proposal (user):** every seeded doc enters as an event through the same pipeline, so there is one write path, one raw log, one replay mechanism.
- **Industry precedent:** Debezium's initial snapshot does exactly this: each existing row is emitted as a `read` event (`op: r`) into the same topic as later changes; Flink CDC likewise. So the proposal is standard practice (Kappa: one path, the log is the history).
- **Costs, if done naively:** per-event files = 563k small files in `data/raw_events/`; one transaction per event ran at ~100 events/s on the feed, i.e. ~94 min for the seed instead of ~90 s; a raw copy of the corpus (~10 GB) next to `data/raw/`.
- **Costs, if done right:** snapshot events written to append-only **segment files** (JSONL, one per batch, fsync + atomic rename), applied in **batched transactions** (e.g. 1,000 events per commit) with the same idempotency key, LWW and outbox rules. Event id derived from (source, record key, content hash), so a re-run of the snapshot is a no-op. Throughput expected near the current seed rate (not measured).
- **Gains:** uniform lineage and audit (every doc traceable to a logged event), one replay command for normalizer fixes (`--reprocess` over the whole log; E14-style migrations become a replay), seed and feed proven by the same tests, no special seed code path.
- **Outcome:** pending user decision. Recommendation: adopt, with segment files + batched commits; keep `data/raw/` as the snapshot source.
- **User's concern is the code path itself (2026-11-08).** Audit of `DocStore.bulk_seed` vs `apply_event`: shared = `_row_values`, `content_hash`/`acl_hash`, `_store_body`, normalizer. Divergent = (1) `INSERT OR IGNORE`: an existing doc is skipped, never compared or updated, so a re-seed with corrected data silently does nothing; (2) duplicates in the input: first occurrence wins (K8) vs newest `source_ts` wins in the feed; (3) no `validate()` / dead letters / `ignored` rule (empty text is filtered upstream in the merge instead); (4) no outbox jobs: indexing triggered by `reconcile()` instead; (5) no `processed_events`, cursor or raw landing. Every rule fixed in `apply_event` must be re-fixed in `bulk_seed` or the two drift.
- **Plan if adopted:** one `apply_events(batch)` that runs the existing per-event logic (`_upsert` / `_delete`, dedupe, LWW, outbox) for N events inside one transaction; `apply_event` = batch of one; seed = snapshot events through `Ingestor.handle` in batches; `bulk_seed` deleted; `reconcile()` kept as repair only. Parity test: snapshot + feed == current DB, doc for doc.
- **Done now (D29), independent of the rest:** id generation extracted into `doc_id_of()`; verified 0 mismatches against `normalize()` on all 58,699 Inazuma + 16,769 Apex records and 20k Redwood, ids identical to the stored ones (only differences: the 3,562 v3-id tombstones from the E14 migration); test `test_doc_id_of_is_the_rule_normalize_uses`. Write-path unification (`apply_events(batch)`) still pending.

### E18. First recall check on the indexed subset (2026-11-08)
- **Setup:** 678 eval questions; 570 have expected docs (all Redwood: Apex has 78 questions without expected ids, 30 Redwood questions have none). Run as the Group CEO (all-access, C4) so ACLs don't mask retrieval. Hybrid search (vector + BM25, RRF k=60), top 40 chunks deduplicated to docs. Every expected doc is live and indexed.
- **Index composition:** 145,556 docs = all Inazuma (57,867) + all Apex (16,762) + 70,927 of 511,883 Redwood (eval docs + a sample). The Redwood haystack is ~14% of the full corpus, so these numbers are optimistic for the full index.
- **Results (doc level):** hit@1 0.632, hit@5 0.812, hit@10 0.851, recall@10 0.827 (share of expected docs found; was mislabelled "all-expected@10"), all expected found@10 0.795, MRR 0.709; recall@1/@5 = 0.539/0.776. The 93 multi-doc questions: hit@10 0.989, recall@10 0.843, all found@10 0.645; 47 questions (8%) had no expected doc in the top 40 chunks.
- **By question type:** strong on constrained (hit@10 1.0), conflicting_info (1.0), project_related (1.0), intra_document (0.975), basic (0.937); weak on **semantic (hit@1 0.248, hit@10 0.552, n=125)** and metadata (0.84, n=100); completeness finds one doc (0.95) but all of them only 0.636.
- **Latency (no indexing running):** query embedding 6 ms (K14 confirmed as head-of-line blocking: it was 2.3 s during indexing); vector leg ~590 ms (exact scan of 365,623 vectors), keyword leg ~620 ms (FTS5), full search ~1.1 s single query, p50 1.77 s / p95 2.29 s over the run.
- **Next:** (1) ANN index (IVF-PQ) on LanceDB, sized for the full corpus; (2) look at FTS5 query cost (OR-of-terms over 365k chunks); (3) error analysis of the 125 semantic questions (query rewriting / HyDE, a reranker, chunk size); (4) agree the recall@10 gate with the client before the generation layer.

### E19. Comparison with Glean (glean.com) (2026-11-10)
Same category, same core pattern: permission-aware enterprise search + an AI assistant answering from company documents (RAG with citations). Glean is a mature commercial SaaS product; this is a local, free Phase-1 build.
- **Same idea:** connectors pull many sources into one index; hybrid (keyword + semantic) retrieval; results filtered by each user's permissions; LLM answers grounded in retrieved passages with citations.
- **Glean has, we don't (yet):** 100+ maintained connectors with live permission sync; a knowledge/people graph and personalized ranking (who you work with, what you open, freshness/popularity signals); large hosted LLMs; agents/actions; a polished web app, Slack/Teams/browser integrations; admin, analytics, compliance and scale.
- **We have / differ:** runs fully on one machine at no cost (local models, no data leaves the box); every design choice is visible and logged (D/K/E); exact vector search; code-verified yes/no verdicts (D31); event pipeline + SQLite source of truth built here.
- **Gap that matters most for answer quality:** ranking signals beyond text match and the model size (3B vs frontier models).

### E20. Data gaps for a varied range of questions (2026-11-10)
Trigger: test questions "what are the different roles in the company?" (answered with IAM permission roles from security docs; job titles live in `employees`, not in the index), "how many leaves are remaining?" (balances in `hr_records`, not searchable, and depend on who asks), "what was the last policy published by HR?" (policies have no dates). User asked for the full gap list, not quick fixes. Measured on company.db.

**Question classes → what each needs → state**
| # | Question class | Example | Needs | State |
|---|---|---|---|---|
| Q1 | Fact in a document | "default multipart upload limits?" | text index | ✅ (Redwood only 14% indexed) |
| Q2 | People / org | "roles in the company", "who reports to X", "who is on SRE" | people directory as a table | ❌ not searchable; titles only for Redwood |
| Q3 | Personal HR | "my remaining leaves" | `hr_records` + per-user access policy | ❌ no access rule decided |
| Q4 | Counts / totals / top-N over records | "sales of product X in 2013", "top-rated product", "clients in Healthcare" | records as tables + a query tool | ❌ Inazuma records are flattened text |
| Q5 | Work status | "open P1 Jira tickets assigned to Priya", "deals in negotiation" | ticket/deal fields (status, priority, severity, assignee, stage) | ⚠️ present in `metadata` JSON (Redwood), not filterable |
| Q6 | Time / recency | "latest policy", "incidents last week" | trustworthy dates + sort by date | ❌ see G5 |
| Q7 | Entity-centric | "everything about PolarisPay", "status of Project Titan" | customer/project/product registry + doc links | ❌ text match only |
| Q8 | Person-centric | "what is Priya working on", "who knows Terraform" | identity resolution across tools | ❌ names/emails/handles not linked |
| Q9 | Multi-hop / causal | Apex COUNTERFACTUAL / PERSPECTIVE / SILENCE (78 golden questions) | event links (incident → postmortem → follow-ups) | ❌ to verify in raw OrgForge data |
| Q10 | Not in the data | golden `info_not_found` type | reliable "not found" | ⚠️ works via "Not stated", not measured |
| Q11 | Actions | EnterpriseBench tasks: "fix the price of…", "update HR record", "send a message" (451 + 2,000 tasks) | write tools + approvals | ❌ read-only by design (Phase 1) |

**Data gaps (G) found**
- **G1 Index coverage:** 441k of 512k Redwood docs not indexed (86%).
- **G2 People data not queryable:** `employees` (1,476) and `hr_records` (1,260, Inazuma only) are tables outside the index. Job titles: Redwood 167/167, Inazuma 1/1,261 (only level codes like EN09, meaning unknown), Apex 0/48. Reporting lines: Apex all 48 report to the synthetic Group CEO (real hierarchy missing). HR records exist only for Inazuma.
- **G3 Records stored as text:** Inazuma sale 13,510, product_review 13,507, product 1,351, invoice 270, client 399, customer 90 are flattened `key: value` text; fields (price, discount, date, customer, category, industry) are not columns, so no totals/top-N.
- **G4 Structured fields hidden in `metadata` JSON:** Redwood jira (status, priority, severity, assignee, components), linear (status, priority, assignee, due_date, project, cycle), hubspot (stage, owner, ARR range, industry), github (state, reviewers, ci_status, merged_at), fireflies (customer_company, competitors_mentioned, action_items), confluence (space, owner_team, status), gmail (related_account, deal_id), slack (channel, participants). The index filters only on division, source_type, category, date, visibility.
- **G5 Dates:** Redwood 136,088 docs (27%) dated after 2026-11-10 (up to 2035) and 109,626 (21%) undated (Slack 38% undated); indexed set: 32,013 future + 29,266 undated. Inazuma product_review, product, resume, support_chat, social_post, invoice, customer and all 24 policies undated. Many have better timestamps in metadata (created_at, first_message_ts, recorded_at). Policies have no effective date or version at all. No defined "as-of" date per firm.
- **G6 Generic titles:** most Apex event docs share one title per type ("Incident Opened", "Postmortem Created": 0–3% unique), so lists, cards and title evidence carry no meaning.
- **G7 Participants:** Redwood Slack has 0% in the `participants` column (they exist in metadata), Jira 75% and Confluence 84% empty: breaks Mentions, "who discussed X" and participant-based access.
- **G8 Identity:** the same person appears as email, full name, first name ("Jax"), Jira assignee string, Slack handle; no person registry maps them to `emp_id`.
- **G9 Entities:** customers, projects, products and services appear across HubSpot, Gmail, Fireflies, Linear, Drive with no shared registry.
- **G10 Golden set:** Redwood document questions only (570 scorable); no Inazuma questions, Apex without expected docs, nothing for Q2–Q8, no answer-quality scoring.

**Capabilities the gaps imply (C):** C1 query routing (document search vs table lookup vs both); C2 table query tools over people/records/tickets (fixed, permission-checked queries first; text-to-SQL later); C3 access policy for personal HR data (decision); C4 date-sorted retrieval for "latest/last"; C5 entity and person registries with doc links; C6 Apex event graph; C7 an eval set per question class.

**Suggested order (breadth unlocked ÷ effort):** (1) promote existing metadata to columns + fix dates from metadata timestamps (G4, G5, G7; data already there); (2) people directory + records tables + routed table tools (G2, G3, C1, C2); (3) person/entity registries (G8, G9); (4) HR access policy, then personal HR tools (C3); (5) eval set per class (G10, C7); (6) index the rest of Redwood (G1; needs D30 revisited); (7) Apex event graph (C6); (8) actions (Q11), later phase.

### E21. Vector-only vs keyword-only vs hybrid (2026-11-10)
User asked why keyword search (FTS5) is used at all, instead of vector search only. Measured on the 570 scorable E18 questions, same index, as the Group CEO, top-40 per leg (scratchpad `leg_check.py`).
| Leg | hit@1 | hit@10 | all@10 | MRR | not in top 40 |
|---|---|---|---|---|---|
| vector only | 0.509 | 0.704 | 0.672 | 0.575 | 22.1% |
| keyword only | **0.681** | 0.837 | 0.815 | **0.732** | 9.3% |
| hybrid (RRF k=60) | 0.632 | **0.851** | **0.827** | 0.709 | **8.2%** |
- Per type (hit@10, vector / keyword / hybrid): semantic 0.30 / 0.58 / 0.55; metadata 0.71 / 0.82 / 0.84; basic 0.76 / 0.89 / 0.94.
- Overlap (top 10): both legs 379, keyword only 98, vector only 22, neither 71. Hybrid loses 16 that one leg had, gains 2 neither had alone.
- **Conclusion:** dropping keyword search would cut hit@10 from 0.851 to 0.704 (−15 points); keyword search is the stronger leg here. Equal-weight RRF lowers rank-1 accuracy vs keyword alone (0.632 vs 0.681): fusion weights should be tuned.
- **Caveat:** golden questions were written from the documents and reuse their names, dates and IDs, which favours keyword search; real users paraphrase more. Still, vector search losing on *semantic* questions (0.30) is unexpected → K19.

### E22. Why is the vector leg weak, and does a reranker or another embedding model help? (2026-11-10/11)
Test: for each of the 570 questions take the hybrid top-40 chunks (22,800 rows, 19,723 distinct chunks; scratchpad `build_pools.py`), reorder them with each method, score doc-level hit@k / MRR (`score_pools.py`, `eval_pools.py`). Same candidates for every method, so only the ordering differs. Ceiling (expected doc anywhere in the 40): 0.918; at depth 20: 0.874; depth 10: 0.842.
- **Index is not the problem:** re-embedding 171 stored chunks gives cosine 1.0000 with the stored vectors; chunks fit the 2,048-token context; titles are already in the embedded text. Cause seen: topic crowding (the right topic, a near-duplicate document).
| Ordering | hit@1 | hit@5 | hit@10 | all@10 | MRR | semantic hit@1 / hit@10 | added time / question |
|---|---|---|---|---|---|---|---|
| hybrid (today) | 0.632 | 0.812 | 0.851 | 0.827 | 0.709 | 0.248 / 0.552 | — |
| + MiniLM-L12 cross-encoder (CPU) | **0.693** | **0.839** | **0.874** | 0.839 | **0.754** | 0.296 / 0.640 | ~4.7 s (40 passages, 16 threads) |
| + bge-reranker-base cross-encoder (CPU) | 0.688 | **0.858** | **0.884** | **0.858** | **0.761** | **0.384 / 0.672** | ~12.7 s (40 passages, 16 threads) |
| + bge-reranker-v2-m3 int8 cross-encoder (CPU) | **0.744** | **0.874** | **0.904** | **0.879** | **0.803** | **0.496 / 0.744** | ~22 s (40 passages, 16 threads) |
| nomic dense only (stored vectors; control) | 0.509 | 0.654 | 0.704 | 0.673 | 0.582 | 0.144 / 0.304 | 7 ms (query embed) |
| bge-m3 dense only (GPU, re-embeds the 40) | 0.589 | 0.767 | 0.816 | 0.785 | 0.670 | 0.208 / 0.488 | ~1.7 s (re-embed); 0 if pre-indexed |
- **bge-m3 vs nomic (dense against dense, same pools):** bge-m3 is clearly the better embedding model (+8 points hit@1, +18 on semantic hit@10), but dense-only it still trails today's hybrid (keyword leg + fusion). Switching would mean re-embedding all 365,623 chunks with a ~3x slower model on a heat-limited GPU (K20); not worth it while a reranker gives more on top of hybrid. The nomic control used the vectors already in LanceDB (read-only) instead of re-embedding on the GPU: same numbers, minutes instead of hours.
- Run notes: bge-m3 re-scoring took ~3.5 h with the guard relaxed to 90/82 °C (user-approved for read-only scoring; indexer stays 87/75). Steady rate fell from ~30 to ~2–3 questions/min once the laptop heat-soaked (resting ~90%): the cooler, not the guard, is the limit.
- bge-reranker-base: same hit@1 as MiniLM but better deeper (hit@10 0.884) and much better on paraphrased questions (semantic hit@1 0.384 vs 0.296); ~2.7x slower on CPU (12.7 s vs 4.7 s at depth 40). bge-reranker-v2-m3-int8: best on every metric (hit@1 +11 points over hybrid, semantic hit@1 0.248 → 0.496) but ~22 s / question on CPU at depth 40. One transient slowdown (4 questions at 2–3.5 min, memory pressure / CPU contention) tripped the 10-min no-progress watchdog; the job recovered by itself.
- **Rerank depth (rerank only the top D, rest keep hybrid order; time scales with D):**

| Reranker | D | hit@1 | hit@10 | MRR | semantic hit@1 | ~time (CPU) |
|---|---|---|---|---|---|---|
| MiniLM-L12 | 10 | 0.700 | 0.851 | 0.755 | 0.272 | 1.2 s |
| MiniLM-L12 | 20 | 0.698 | 0.861 | 0.756 | 0.296 | 2.4 s |
| bge-base | 10 | 0.716 | 0.851 | 0.768 | 0.336 | 3.2 s |
| bge-base | 20 | 0.696 | 0.867 | 0.763 | 0.360 | 6.4 s |
| bge-v2-m3 int8 | 10 | 0.735 | 0.851 | 0.783 | 0.400 | 5.5 s |
| bge-v2-m3 int8 | 20 | 0.742 | 0.870 | 0.794 | 0.456 | 11.1 s |
| bge-v2-m3 int8 | 40 | 0.744 | 0.904 | 0.803 | 0.496 | 22.2 s |

- Reading: most of the hit@1 gain comes from reordering the top 10; deeper reranking mainly helps hit@10 and paraphrased questions. Caveat: these 570 questions are the dev set (step 4 will re-check on held-out questions). Choice of reranker/depth = speed vs quality, pending the user (D37).
- **So far:** a reranker clearly helps (+6 points hit@1, +9 on semantic hit@10) but costs too much on CPU at depth 40. Open: GPU scoring with a clock cap, or depth 20; then pick (step 3 of the plan).

### E23. Planner: does the model pick tables and fill lookups correctly? (2026-11-10)
`scripts/eval_planner.py` on `tests/planner_cases.json` (36 questions: 29 table questions across all 5 tables, 7 document questions; scores route, table, aggregate, group_by, required filter columns, and that the lookup returns rows). llama3.2:3b, temperature 0.
| Round | Route | Fully right | Notes |
|---|---|---|---|
| 12 tuning questions, first prompt | 9/12 | — | "open" read as a state value, P1 vs "high", ANDed alternatives, date = 2021-01-01, ticket key not routed |
| 36 held-out, after prompt + normalization fixes | 33/36 | 25/36 | misses: "per X" grouping (3), placeholder values "<name>" / "YYYY-MM" (2), which/who answered as count/max (2), firm / open words not filtered (2), routes for 2 document questions |
| same 36 after code rules (D35) | 35/36 | **33/36** | no longer held out (rules were written after seeing these failures) |
- Remaining 3: "biggest discount" routed to documents; "sales per year" picked the deals table; "engineering managers" filtered department instead of title.
- Planner call ~1.4–2 s on a cool GPU; ~5 s when thermally throttled (K20). Skipped entirely when the question has no table cue.
- Next: a fresh held-out set (step 4) to measure the rules honestly.

### E25. Plan prompt: translation rule before vs after the catalog (2026-11-11)
D38 planner, llama3.2:3b, plan only (no search/answer). Same prompt text; "translate the user's words" moved from rule 4 (after ~12k chars of catalog) to a section ahead of the catalog. 5 phrasings of one need (smoke, not a score):
| Question | Rule late | Rule first | Right plan |
|---|---|---|---|
| give me recent sev 1 issue | severity = sev1 ✓ | severity = sev1 ✓ | same |
| show me Sev-1 incidents | system = jira, issue_type = "Major Incident / Post-incident Follow-up", severity = sev1 ✗ | severity = sev1 but division = apex (not asked) ✗ | severity = sev1 |
| critical issues this year | issue_type in "Sev1 Sev2", system = linear ✗ | severity in sev1,sev2 ~, division = apex (not asked), no 2026 range ✗ | severity = sev1 (Linear "Critical" is stored as sev1), created_at in 2026 |
| very high priority tickets at redwood | priority = high, redwood ✗ | same ✗ (misses urgent) | priority in urgent,high, redwood |
| P0 bugs | issue_type in "P0 Bug" ✗ | severity = sev0 ✗ (P0 is a priority) | priority = urgent, issue_type/title bug |
- Reading: moving the rule fixed the vocabulary choice (values now come from the right column's list) in 2/4 hard phrasings, but new slip: an invented firm filter (division = apex, likely copied from the first example) and a lost year filter. Also found: `clean_spec` checks only "=" values against the stored list; an "in" filter with unknown values ("Sev1 Sev2") passes unchecked and returns 0 rows.

### E26. Plan prompt examples fixed; llama3.2:3b vs qwen3:4b (2026-11-11)
Examples rewritten (fixes 2+3 of the prompt review): the Apex-first example replaced by a firm-less one ("stuck tickets" -> state in blocked,waiting); "data platform team" (no such department) replaced by "platform team at redwood" -> title contains "Platform" (checked in t_people); new "deals we lost in Europe in 2025" (closed-lost, eu, two date filters). Then the same 5 phrasings, same prompt, two models (qwen3:4b with think=false; plan only):
| Question | llama3.2:3b | qwen3:4b |
|---|---|---|
| give me recent sev 1 issue | sev1, list desc 1 ✓ | sev1 but count grouped by state ✗ |
| show me Sev-1 incidents | sev1, list ✓ (was division = apex) | sev1, count by state ✗ |
| critical issues this year | sev1, list, no year filter ~ | sev1 + 2026 range ✓, but count ✗ |
| very high priority tickets at redwood | priority = high ✗ (misses urgent) | grouped by priority, priority filter dropped ✗ |
| P0 bugs | priority in urgent,high, count ✗ | priority = urgent (+ invented sev1), count ✗ |
| time per plan | 5–14 s | 18–47 s (3.8 GB with 8k context: 30% runs on CPU; GPU at 90 °C) |
- Reading: the example fixes removed llama's invented firm filter and fixed 2 phrasings. qwen3:4b maps vocabulary better (year, P0 -> urgent) but ignores "show/give me = list" in all 5 and is 4–8x slower here; not a clear upgrade on this GPU. Both still fail on reading a ~4.7k-token prompt with every table's catalog at once.


### E27. External LLM plans vs llama, run through the same code (2026-11-11)
The user pasted the planner prompt (`plan_prompt_v3_paste.txt`: prompt + JSON schema as text) into other chat LLMs; replies are cleaned, checked by `validate_plan`, and executed like `Answerer.ask` (scratchpad `run_plan.py`, no answer step).
- Q "what caused the latest sev0 and who worked on it?", external LLM #1: correct plan (t_tickets severity = sev0, list desc 1, no firm filter -> documents tickets/incidents/chat, use_results_of 1); code check: no changes. SQL found SUP-112358 (Redwood Jira, newest sev0). The documents step did NOT find it: the ticket is not in the search index (K23), so the hits were other incidents.
- llama3.2:3b on the same question: timed out at 300 s (GPU 92 °C, clock 210 MHz, throttled), so the code fell back to a plain search.
- External LLM #1, Q2 "show me Sev-1 incidents": severity = sev1, list desc, no firm ✓ (same as llama after E26); 4,244 sev1 tickets, newest INT-9821. Asked limit 100: code clamps to 50 WITHOUT a note (gap). Neither model limited issue_type to Incident (2,114 of the 4,244 are Incidents; defensible, no rule added).
- External LLM #1, Q3 "critical issues this year": severity = sev1 + created_at 2026-01-01..2027-01-01, list ✓ (llama dropped the year); 4,148 rows.
- External LLM #1, Q4 "very high priority tickets at redwood": division redwood + priority in urgent,high, list ✓ (llama: high only); 40,440 rows (7,158 urgent + 33,282 high).
- External LLM #1, Q5 "P0 bugs": priority = urgent + issue_type = Bug, list ✓ as a plan, but returns 1 row: Redwood Linear (6,942 of the urgent tickets) has no issue type in t_tickets; its kind of work lives only in free-form `labels` (10,633 distinct; bug / bugfix / production-bug / prod-bug ...: 113 P0 Linear tickets carry a bug-like label), which t_tickets stores but the catalog does not show the planner. A catalog gap, not a planning error (K24).
- Tally (5 phrasings + Q6): external LLM #1 right on all 5 it answered (Q2-Q6); llama3.2:3b 2/5; qwen3:4b 0/5. Same prompt, so the prompt carries enough context; the 3B model does not follow it reliably.
### E28. Two-call planner (D39), first smoke trace (2026-11-11)
Route prompt 13,275 chars (no value lists; was 18,332 for the one-call prompt), filter prompt 6,352 chars for t_tickets (one table with values + translation rules). Q "P0 bugs", llama3.2:3b: route 9.3 s, filters 1.8 s.
- Route: right table and aggregate (t_tickets, list), but conditions = ["kind of work bug"]: it dropped "P0" and echoed the labels column's description wording.
- Filters: issue_type = "it_request | Request | Bug": it copied the catalog's per-tool value-list format ("it: it_request | jira: ...") as a value; did not add P0 from the question although rule 1 says to check it. Code turned the unknown value into title contains -> 0 rows.
- Reading: smaller prompts did not fix this question for the 3B model. Two prompt-side causes seen (per-tool value format is easy to copy; a column description's wording leaked into the conditions), plus plain dropped conditions.

### E29. qwen2.5:7b as planner: two-call vs one-call (2026-11-11)
Same 6 questions (5 phrasings + "what caused the latest sev0 and who worked on it?"), plan only, ref date 2026-11-11. qwen2.5:7b runs 52% CPU / 48% GPU (5.4 GB with 8k context).
| Question | two-call (D39) | one-call (D38) |
|---|---|---|
| give me recent sev 1 issue | sev1, list desc 1 ✓ | sev1 + is_open = 0 (invented) ✗ |
| show me Sev-1 incidents | sev1, list ✓ (code dropped an extra "SEV-1") | sev1, list ✓ |
| critical issues this year | sev1 + 2026 range ✓, but count instead of list ~ | 2023 range, urgent/high, sev1, open, count ✗ |
| very high priority tickets at redwood | redwood + urgent only + system = jira (invented) ✗ | redwood + urgent,high, list ✓ |
| P0 bugs | urgent + issue_type Bug ~, count ✗ | same, count ✗ |
| latest sev0, cause + who | chain right, but filter created_at = 2026-11-11 (invented from "latest") -> 0 rows ✗ | max(created_at) by division ✗ |
| time per plan | 22-63 s | 44-120 s |
- Reading: 7B translates far better than 3B (P0 -> urgent, critical -> sev1, "this year" -> 2026 dates all right in two-call). Two-call beats one-call on 7B, in quality and time. Remaining errors are not vocabulary: (a) count chosen for bare noun phrases ("critical issues", "P0 bugs") although route rule 3 says list; (b) invented filters (system = jira; created_at = today from "latest"). Strict score: two-call 2/6 (+1 near), one-call 2/6; llama3.2:3b 2/5; external LLM #1 5/5.

### E30. qwen2.5:7b two-call planner with constrained filter values (D41) (2026-11-11)
Same 6 questions; prompt text unchanged (D40); the filter call's JSON schema now allows only stored values per category column.
| Question | Plan | Verdict |
|---|---|---|
| give me recent sev 1 issue | sev1, list desc 1 | ✓ |
| show me Sev-1 incidents | sev1, list | ✓ (E29 needed a code repair for "SEV-1"; now impossible) |
| critical issues this year | is_open = 1, urgent, sev1/sev2, no 2026 range, + an extra documents step | ✗ (E29 run of the same route call got sev1 + 2026 right) |
| very high priority tickets at redwood | redwood + urgent,high, list (+ an unneeded documents step) | ~ filters ✓ |
| P0 bugs | urgent + issue_type Bug, count | ✗ (count; labels not used) |
| latest sev0 + who worked on it | sev0 (all firms) list desc 1 -> documents uses 1 | ✓ |
| time per plan | 37-134 s (GPU throttled to 210 MHz, 79-92 °C) | |
- Constraint works: no invented or tool-spelling values reached the code check. Remaining errors are all in the route call (count vs list, invented conditions, extra steps).
- **Run-to-run variance:** the route call is identical to E29 (unconstrained, temperature 0), yet Q3 and Q4 changed plans between runs. With the model split across CPU/GPU, numerics are not bit-stable, so a 7B model at the edge of the task flips between right and wrong. One run per question is not a measurement; a held-out set with repeats is needed to score planners.
- 3B vs 7B vs external on the same frozen prompt: 2/5, 2-3/6, 5/5.

### E31. Claude (headless Claude Code, subscription) as planner, same frozen prompt (2026-11-12)
Backend `claude:sonnet` (D43): two-call planner unchanged, same 6 questions as E29/E30, plans run through `validate_plan` and the tables.
| Question | Plan | Rows | Verdict |
|---|---|---|---|
| give me recent sev 1 issue | severity sev1, list desc 5 | 4,244 | ✓ |
| show me Sev-1 incidents | sev1 + issue_type in Incident, Major Incident, list | 2,171 | ✓ (narrower than external LLM #1; defensible) |
| critical issues this year | sev1 + created_at 2026-01-01..2027-01-01, list | 4,148 | ✓ |
| very high priority tickets at redwood | redwood + priority in urgent,high, list | 40,440 | ✓ |
| P0 bugs | urgent + issue_type Bug, list | 1 | ✓ as E27 graded it; misses the Linear bugs, which only labels carry (K25) |
| latest sev0 + who worked on it | sev0 list desc 1 -> documents tickets/incidents/chat uses 1 | 104 (SUP-112358) | ✓ |
| time per plan | 9-11 s (route ~5 s + filters ~4 s per table step), no code repairs, no notes | | |
- The schema-constrained filter values (D41) pass through `--json-schema` unchanged; replies came back as structured output.
- Tally on the frozen prompt: llama3.2:3b 2/5, qwen3:4b 0/5, qwen2.5:7b 2-3/6 with variance, external LLM #1 5/5, Claude Sonnet 6/6. Confirms D40: the prompt carries enough context; the local models are the limit.
- Not yet measured: the 40-question held-out set (`tests/plan_cases.json`, E24) with repeats.

### E32. E24 held-out set (40 questions, written before tuning) with Claude Sonnet as planner, 2 runs (2026-11-12)
`scripts/eval/eval_plans.py claude:sonnet --runs 2` (two-call planner, frozen prompt + D44 OR groups; plans scored step by step against the human plan, table steps executed). Strict score: run 1 35/40, run 2 36/40; 35/40 right in both runs, 1 question changed between runs; median 8 s per plan (4 in parallel).
- Real errors (both runs): "which Redwood deal is the biggest by ARR and what did they say in our calls" and "the client with the highest monthly revenue ... emails with them" -> aggregate max (one number, no record) instead of a list sorted by the metric, limit 1, so the next step has no record to read. (The missing division filter on t_deals is harmless: every deal is Redwood.)
- Defensible, graded strictly: "any vendor emails this month about licensing?" got one yes/no sub-question; "tell me about Abbeygate Capital" looked up the deal (and client) record before the documents; "boot delay on the Dell Latitude fleet" ran a ticket lookup first in run 1 only.
- Compare: qwen2.5:7b 2-3/6 on the six phrasings with run-to-run flips; Claude is stable (1 flip in 40) and 5-15x faster per plan on this laptop.
- Fixed (D46): a min/max step that a later step uses becomes "the record with the highest/lowest metric" (list, sorted by it, limit 1), so its doc_id is carried on. Re-trace: both chains now return the record (Cerberus National Infrastructure deal, White-Sanders client) and the documents step reads it.

### E33. Reranker in the live path + paraphrased questions (2026-11-12/13)
- **Why:** golden questions reuse document wording (favours keyword search); real users paraphrase. Semantic questions were weakest (E18: hit@1 0.248). User priority: relevance first (D49).
- **Paraphrased set (N43):** each of the 570 questions rewritten by claude:sonnet from the question text only (no document, no gold answer), keeping IDs / people / customer / product names and every condition, rewording the rest. Smoke test (8): mean 3-word-phrase overlap 0.22, meaning kept. Full set: 570/570 written in one pass, none missing, mean overlap 0.21.
- **Runs (N44, live `Retriever.search`, CEO, top 40 chunks → docs):** original × {off, v2-m3 @10}, paraphrased × {off, v2-m3 @10}. Smoke (4 questions, rerank on): ~6.7 s / question.
- **Original questions (live path):** off: hit@1 0.632, hit@5 0.812, hit@10 0.851, recall@10 0.827, MRR 0.709, semantic hit@1 0.248 (= E18, so the script matches). v2-m3 @10: hit@1 **0.744**, hit@5 0.830, hit@10 0.851 (unchanged by design: reorders only the top 10), recall@10 0.827, MRR **0.787**, semantic hit@1 **0.408** (E22 predicted 0.735 / 0.400). Per type hit@1: basic 0.697 -> 0.863, intra_document 0.75 -> 0.925, conflicting 0.8 -> 1.0, metadata 0.63 -> 0.64 (no gain: owner/date questions), semantic 0.248 -> 0.408.
- **Latency:** search p50 1.8 s -> 9.7 s with the reranker over a 95-min sustained run. Cool laptop ~6.7 s (smoke); under sustained load the CPU throttled to ~1 GHz average (GPU 89 °C on the shared cooler), 13-15 s per question late in the run. One-box cost: the reranker is CPU-bound and heat-limited like the GPU (K20).
- **Paraphrased questions (N43):** off: hit@1 0.609, hit@5 0.779, hit@10 0.832, recall@10 0.800, MRR 0.685, semantic hit@1 0.296 (basic 0.697 -> 0.646 vs the originals; semantic rose, the originals were already paraphrased). v2-m3 @10: hit@1 **0.689**, hit@5 0.811, hit@10 0.832, recall@10 0.800, MRR **0.744**, semantic hit@1 **0.448**, basic 0.766, metadata 0.59. Top-1 changes: 85 questions gained, 39 lost. Search p50 14.1 s, p90 16.2 s (throttled CPU all run).
- **Reading:** the reranker holds up on paraphrased questions (+8 points hit@1, +15 on semantic) and never changes hit@10/recall@10 at depth 10. What it cannot fix: 17% of paraphrased questions have no correct document in the top 10 (hit@10 0.832); deeper reranking lifted that on the originals in E22 (depth 20: 0.870, 40: 0.904) at 2-4x the time. Cost on this laptop: ~14 s per search under sustained load.

### E34. IVF-PQ (ANN) index vs exact vector search (2026-11-13)
- **Setup:** fresh copy of the current table in `data/index_ann` (live `data/index` untouched; copy 4 s, 2.2 GB without old versions). IVF-PQ: 605 partitions (~sqrt N), 96 sub-vectors (96 B/vector), cosine. **Build 34 s on CPU, index 39 MB.** N45 builds, N46 benchmarks.
- **Vector leg alone (N46, k=40, user ACL as prefilter, 570 questions x original + paraphrased):** users CEO (365,623 visible vectors), Redwood Ops/IT (161,890), Apex HR (7,315), Inazuma BPO (47,073).
  - nprobes 20, no refine: ~11-60 ms but recall@10 vs exact only 0.41-0.62 (PQ ordering noise). Refine 10: CEO 0.97, Redwood 0.96, Apex 0.79, **Inazuma BPO 0.08**, unchanged at nprobes 50/100 (nprobes barely changed anything; LanceDB 0.41 search effort Auto).
  - Inazuma BPO cause: the user's visible chunks sit in clusters far from the question (best exact distance 0.39 vs ANN 0.42), so probing near clusters finds 40 visible but worse chunks. Probing all 605 clusters reached 0.71; the rest is PQ error, fixed by refine 50.
  - **Chosen: search_effort 1.0 (every cluster's PQ codes) + refine_factor 50.** recall@10 vs exact: CEO 1.000, Redwood 1.000, Apex 1.000, BPO 0.998 (recall@40 0.983-1.000); expected docs found by exact still found 882/882 and 665/665. p50: CEO 372 -> **55 ms**, Redwood 507 -> 112 ms, Apex 291 -> 63 ms, BPO 377 -> 73 ms (p95 68-133 ms).
  - Golden questions have no expected doc visible to the Apex HR or Inazuma BPO users, so for them only chunk overlap with exact is measured, not answer recall.
- **End to end (N44, live Retriever.search on the copy, CEO, reranker off):** original: hit@1 0.632, hit@5 0.812, hit@10 0.851, recall@10 0.827, MRR 0.709, p50 1,811 -> 1,655 ms; paraphrased: 0.609 / 0.779 / 0.832 / 0.800 / 0.685, p50 2,086 -> 1,644 ms. **Identical to exact (E33) on every metric.** The vector leg was ~20% of search time, so the whole search gains ~0.15-0.45 s (part of the paraphrased gap is E33 running warmer).
- **Reading:** at 366k the index buys ~300-450 ms per search with no measurable relevance loss. effort 1.0 still scans every cluster's codes, i.e. linear in N (~32x cheaper than exact); at 100M narrow-ACL users need per-firm partitions/tables (Scaling tab), not more probes.

## 5c. Pipeline entities registry (input for the final flow graph)

> **Maintenance rule:** every new store, queue, log, process or state table gets an entry here (node `N#`), every data movement an edge (`F#`), every lifecycle a state machine (`T#`). The pipeline flow graph will be drawn from this section at the end. Status: ✅ built · 🔜 planned.

### Nodes

**Kinds:** `store` (data at rest) · `queue` (work items, consumed) · `log` (append-only record) · `state` (bookkeeping) · `process` (runs code) · `function` (library code called by processes) · `service` (external runtime).

| ID | Entity | Kind | Physical location | Written by | Read by | Status |
|---|---|---|---|---|---|---|
| N1 | Raw downloads | store (immutable) | `data/raw/` | one-time download | N2, N7, citation links via `source_ref` | ✅ |
| N2 | Source readers | function | `company_ai/ingest/sources.py` | | N1 → yields `(division, source, payload)` | ✅ |
| N3 | Normalizer | function | `company_ai/ingest/normalize/` (v3) | | called by N4, N7, N10 | ✅ |
| N4 | Batch merge | process | `scripts/ingest/merge_datasets.py` | | N2 + N3 → N5 | ✅ |
| N5 | Seed snapshot | store | `data/unified/*.parquet` | N4 | N6, N7, eval harness (`questions.parquet`) | ✅ |
| N6 | Seed loader | process | `scripts/ingest/seed.py` | | N5 → N12, N13/N14, N27, N28 | ✅ |
| N7 | Feed generator (simulated connectors) | process | `scripts/ingest/make_feed.py` | | N1, N5, N28 → N8 | ✅ |
| N8 | Event stream + expected-state manifest | queue (file) | `data/feed/events.jsonl`, `manifest.json` | N7 | N9 | ✅ |
| N9 | Feed replayer (simulated delivery) | process | `scripts/ingest/replay_feed.py` | | N8 → N10; `--verify` reads N12 vs manifest | ✅ |
| N10 | Ingestor | process | `company_ai/ingest/pipeline.py` | | validate → N11 → N3 → N12…N18 in one txn | ✅ |
| N11 | Raw landing | log | `data/raw_events/<day>/<event_id>.json` | N10 (atomic write) | replay / audit; dead-letter `raw_path` | ✅ |
| N12 | Documents (slim rows) | store | `company.db: documents` | N6, N10 | N19, N20, retriever ACL re-check | ✅ |
| N13 | Document bodies (≤ 1 MB) | store | `company.db: document_body` | N6, N10 | N20 (chunking), citations | ✅ |
| N14 | Blob bodies (> 1 MB) | store (files) | `data/blobs/<sha[:2]>/<sha>.txt` | N6, N10 (before commit) | N20, citations; N29 | ✅ (0 files today) |
| N15 | Processed events | log + dedupe key | `company.db: processed_events` | N10 | N10 (duplicate check), N9 `--verify` | ✅ |
| N16 | Sync cursors | state | `company.db: sync_cursors` | N10 (same txn as the event) | N9 (resume point) | ✅ |
| N17 | Dead letters | queue (manual) | `company.db: dead_letters` | N10 (invalid / normalize error) | operator; 🔜 retry command | ✅ |
| N18 | **Index queue (outbox)** | queue | `company.db: index_outbox` | **N10, inside the doc's transaction**: `index` (p1), `acl` (p0), `delete` (p0) | **N20** (security jobs first) | ✅ |
| N19 | Reconciler | function (query) | `DocStore.reconcile()` | | N12 vs N26 → work list for N20 (backfill + nightly safety net) | ✅ |
| N20 | Indexer worker | process | `company_ai/index/indexer.py` + `scripts/index/indexer.py` (one-shot, or `--watch N` loop; systemd user service later) | | N18 first (security jobs), then N19 within N31 → N21 → N22 → N25, then N23/N24/N26 + jobs done in one txn | ✅ |
| N21 | Chunker | function | `company_ai/index/chunking.py` (v1) | | N13/N14 → spans + embed_text (header + chunk) + chunk_hash | ✅ |
| N22 | Embedder | service | Ollama `nomic-embed-text` v1.5 (768-d) via `company_ai/index/embedding.py`; `COMPANY_AI_OLLAMA` selects the server | | N21 embed_text (`search_document:` prefix) → unit vectors | ✅ (GPU, ~60–70 chunks/s since 2026-11-07) |
| N23 | Chunk map | store | `company.db: chunks` (offsets, hash, version) | N20 | N30 (text by offsets) | ✅ (677 rows, smoke run) |
| N24 | Keyword index | store (index) | `company.db: chunks_fts` (FTS5, contentless; indexes header + chunk text) | N20 | N30 (keyword top-k, bm25) | ✅ |
| N25 | Vector index | store | LanceDB `data/index/chunks__nomic-embed-text-v1.5__c1` (`chunk_id` + vector + copied ACL/filter columns; brute-force search for now) | N20 | N30 (vector top-k, ACL prefilter); N20 (vector reuse) | ✅ (677 rows) |
| N26 | Index state | state | `company.db: index_state` | N20 | N19, N20 (skip already-current docs) | ✅ |
| N27 | People data | store | `company.db: employees`, `hr_records` | N6 | 🔜 MCP HR tools (permission-checked), RBAC identity | ✅ |
| N28 | Seed manifest | state | `company.db: meta.seed_manifest` (cut-offs, counts) | N6 | N6 (re-run), N7 | ✅ |
| N29 | Blob GC | function | `DocStore.gc_blobs()` + post-commit release | | N14 vs N12 `body_ref` → deletes orphans | ✅ |
| N30 | Retriever | function | `company_ai/retrieval/retrieve.py`: N25 + N24 → RRF (k=60) → ACL re-check on N12 → text from N13/N14 by offsets; CLI `scripts/index/search.py` | | per query | ✅ (basic) |
| N31 | Index scope | state | `company.db: index_scope` + `meta.index_scope` (subset definition) | `scripts/index/indexer.py --scope subset` | N19 (backfill filter) | ✅ (125,377 docs) |
| N32 | Access rule | function | `company_ai/core/access.py`: `lance_filter` / `sql_filter` / `can_read` + `user_from_email` (N27) | | N30 | ✅ |
| N33 | Id migration v3 → v4 | one-off process | `scripts/ingest/migrate_ids_v4.py` (map in `data/id_map_v4.json`) | | N28 raw + N12 current rows → upsert new id / delete old id through N10 (jobs in N18), remap N31, feed, Parquet | ✅ ran 2026-11-07 |
| N34 | Query playground | process | `scripts/playground/playground.py` (web UI on 127.0.0.1:8790 from `scripts/playground/playground_ui.html`: icon rail, greeting + composer, Suggested/Recent/Mentions, Today, This week, chat view with steps/citations, document side panel; `?q=` deep link; or `--console`); hints in `company_ai/playground/query_hints.py`; per-stage timings from `Retriever.search(timings=)`; modes answer (N35) / search only; reference-date field | user | N30 (per query) | ✅ 2026-11-10 |
| N35 | Answerer | function | `company_ai/query/answer.py`: `understand()` (LLM, JSON schema) → `pick_window()` → N39 plan + N38 lookup (passage [T]) → N30 with date window → `ANSWER_PROMPT` (main question; [T] first) + `check()` per yes/no part (quote match + judge); `OllamaChat` client, model `llama3.2:3b` (`$COMPANY_AI_LLM`) | N34 | N30, N39 | ✅ 2026-11-10 |
| N36 | Home cards | function | `company_ai/playground/home.py`: `home()` (recent, mentions = exact participant match, today, 7-day activity by source; all through `sql_filter`, indexed docs only, up to the reference date) + `open_doc()` (side panel; `can_read` re-check) | N34 `/api/home`, `/api/doc` | N12, N27 | ✅ 2026-11-10 |
| N37 | Query tables `t_*` | state + function | `company_ai/storage/tables.py` `build_tables()` (drop + rebuild in one transaction) via `scripts/ingest/build_tables.py`; `t_tickets`, `t_deals`, `t_sales`, `t_clients`, `t_people` (4.5) | manual / after ingestion | N12 + N13 + raw HR / Apex snapshot → `company.db` | ✅ 2026-11-10 |
| N38 | Catalog + lookup runner | function | `company_ai/query/catalog.py`: `TABLES` (descriptions, columns, category columns), `catalog_text()` (with live common values), `build_sql()` (allow-listed table / columns / ops / aggregates, parameterized, LIKE escaped, `JOIN documents` + `sql_filter` except the directory, 50-row cap, year/month buckets), `run_lookup()` | N39 | N37 | ✅ 2026-11-10 |
| N41 | Chat backends | module | `company_ai/query/llm.py`: `OllamaChat`, `ClaudeCodeChat` (`claude -p`), `OpenAIChat` (OpenAI-compatible), `make_chat(spec)`, `label()` (D43) | N39, answer step | Ollama / Claude Code CLI / OpenAI-compatible server | ✅ 2026-11-12 |
| N39 | Planner | function | `company_ai/query/planner.py`: `plan_lookup()` (ticket key → direct lookup; no table cue → skip; else LLM fills `PLAN_SCHEMA` → `clean_spec()` + `apply_cues()` repairs), `identifiers()`, `format_lookup()` → passage [T] | N35 | N38 | ✅ 2026-11-10 |
| N42 | Reranker | module | `company_ai/retrieval/rerank.py`: `CrossEncoderReranker` (fastembed ONNX, CPU, model files in `data/models/fastembed/`), `FakeReranker` (tests), `make_reranker(spec)`; used by `Retriever.search` on the top `rerank_depth` fused hits (D49) | N32 (retriever) | ✅ |
| N43 | Paraphrased retrieval set | data | `tests/retrieval_paraphrased.json` from `scripts/eval/make_paraphrases.py` (question only → rewrite, claude:sonnet, written once) | golden questions | E33 |
| N44 | Retrieval eval | script | `scripts/eval/eval_retrieval.py`: live `Retriever.search`, original or paraphrased set, reranker on/off, hit@k / recall@10 / MRR per type; results in `data/eval/` | N42, N43 | E33 |
| N45 | ANN index build | script | `scripts/index/build_ann.py`: `--copy-from` writes the current table to a new store, then `VectorIndex.build_ann_index()` (IVF-PQ, ~sqrt N partitions, dims/8 sub-vectors). Reads stored vectors only, no re-embedding. E34 |
| N46 | ANN benchmark | script | `scripts/eval/bench_ann.py`: vector leg only, exact vs ANN settings (`nprobes:refine` or `eE:refine`), per test user with ACL prefilter; recall@10/40 vs exact, expected-doc retention, p50/p95. Question vectors cached in `data/eval/qvec_*.npy`. E34 |

### Flows (edges)

| ID | From → To | What moves | Mode |
|---|---|---|---|
| F1 | N1 → N2 → N3 → N4 → N5 | raw records → Documents → Parquet | batch, one-time |
| F2 | N5 → N6 → N12/N13/N14, N27, N28 | seed docs (minus held-back), people, cut-offs | batch, one-time, idempotent |
| F3 | N1 + N5 + N28 → N7 → N8 | raw payloads of held-back docs + synthetic edits/ACL/deletes/duplicates/stale/poison | batch, deterministic |
| F4 | N8 → N9 → N10 | one event at a time, from the cursor | streaming |
| F5 | N10 → N11 | event exactly as received (before processing) | per event, fsync + rename |
| F6 | N10 → N3 | payload → Document | per event |
| F7 | N10 → N12, N13/N14, N15, N16, **N18** | doc change + body + dedupe record + cursor + **index job** | **one SQLite transaction** |
| F8 | N10 → N17 | failed event + error (+ cursor advance) | per event |
| F9 | N18 → N20 | pending jobs, ordered by priority then seq, grouped by doc | pull (poll; `--watch`) ✅ |
| F10 | N12 + N26 (+ N31) → N19 → N20 | docs not indexed / outdated version / outdated ACL, within the scope | pull ✅ |
| F11 | N12 + N13/N14 → N21 → N22 | current doc text → chunks → vectors (unchanged chunk_hash: vector reused from N25) | per batch of 64 docs ✅ |
| F12 | N20 → N25, then N20 → N23, N24, N26, N18 (done) | vectors + ACL copies first; then chunk map, keyword rows, index state, jobs done in ONE SQLite txn | idempotent replace per doc ✅ |
| F13 | query + user → N35 understand → N32 → N30 (+ date window) → N25 + N24 → N12 (ACL re-check) → N13/N14 → N35 answer + yes/no checks | candidates → fused → re-checked → chunk text → answer with [n] citations + verified verdicts | per query ✅ (local LLM) |
| F14 | N14 ↔ N29 | orphan / released blob removal | after commit; periodic GC |

### State transitions

**T1. Event lifecycle** (N8 → N10)
```
received ─validate✗─► dead_letter (N17)
   │✓
landed (N11) ─normalize✗─► dead_letter (N17)
   │✓
applied → outcome ∈ {inserted, updated, acl_updated, meta_updated, unchanged, restored,
                     deleted, delete_unknown, stale, ignored, duplicate_event}
   └─ recorded in N15 + cursor N16 advanced   (same transaction as the doc change)
```

**T2. Document lifecycle** (N12)
```
(absent) ─upsert─► live v1 ─content change─► live v(n+1)
                      │ ─ACL change─► live v(n), new acl_hash
                      │ ─metadata/source_ref change─► live v(n) (meta_updated)
                      └─delete─► tombstone (body purged) ─newer upsert─► live v(n+1) (restored)
(absent) ─delete─► tombstone (delete_unknown)
any state ─older source_ts─► unchanged (stale)
```

**T3. Index job lifecycle** (N18)
```
pending ─claimed by N20─► processed ─► done (done_at set)
   └─ failure ─► pending (attempts+1, last_error)
Multiple jobs for one doc collapse: N20 reads the doc's CURRENT state, so one re-index serves all.
Today: single worker, no lease. 🔜 For several workers: claimed_by / claimed_until lease columns.
```

**T4. Body / blob lifecycle** (N13, N14)
```
text ≤ 1 MB → row in document_body;  text > 1 MB → blob written (before commit)
   blob ─commit─► referenced (body_ref)      blob ─rollback─► orphan ─gc_blobs()─► removed
   referenced ─edit/delete/shrink─► released ─after commit, if no other doc refs─► removed
delete → body row removed / blob released (content purged)
```

**T6. Indexer decision per doc** (N20)
```
read CURRENT doc from N12 + its N26 row
  missing / deleted                                     → remove from N25, N23, N24, N26
  N26 version = doc version, same model + chunker:
        acl_hash differs                                → re-tag N25 rows (no embedding), update N26 acl
        otherwise                                       → nothing (already current)
  otherwise                                             → chunk → reuse vectors by chunk_hash → embed the rest
                                                          → replace in N25 → replace in N23/N24 → N26
```

**T5. Index state of a doc** (N26 vs N12)
```
not indexed ─N20─► indexed(version, acl_hash, model, chunker)
indexed ─doc version or acl_hash changes─► out of date (found by N18 job or N19) ─N20─► indexed
indexed ─doc deleted─► chunks removed from N23/N24/N25, row removed
model or chunker change → new N25 table built alongside → evals → switch
```

---

## 6. One-time bulk seed

The Parquet files in `data/unified/` are the **seed**: a one-time snapshot of the static benchmark datasets. They are **not** rebuilt for new data.

```
merge_datasets.py (batch, ~15 min)  →  data/unified/*.parquet  →  seed loader  →  company.db + index
```

**Seed / feed split.** To demo incremental ingestion, roughly the latest 5% of *dated* documents per division are **held back** from the seed and replayed later as a live feed:

| Division | Held back: date ≥ | Seeded | Held back |
|---|---|---|---|
| inazuma | 2022-06-30 | 55,886 | 1,990 |
| redwood | 2030-10-19 | 491,838 | 20,119 |
| apex | 2026-03-20 | 15,702 | 1,067 |
| **total** | | **563,426** | **23,176** |

Undated documents always go into the seed. Cut-offs are stored in `company.db` (`meta.seed_manifest`), so re-running the seed is idempotent. The seed takes ~90 s (writes `documents` + `document_body`; `company.db` ≈ 3.8 GB); it creates **no** outbox jobs: the indexer backfills seeded docs via `reconcile()` (documents vs. `index_state`). The eval set is run after the feed has been replayed, because some expected docs sit in the held-back part.

**Parity checks:** v2 reproduced the original merge exactly across all 586,602 docs and 13 columns, except the intended K3/K4 fixes. v3 is identical to v2 in those 13 columns and adds `source_ref` to every doc (0 missing).

---

## 7. Incremental ingestion (the ongoing path)

Every new or changed document goes through the same per-document pipeline:

```
event ─► save raw ─► normalize(source, payload) ─► upsert into SQLite ─► (if changed) chunk ─► embed ─► replace chunks in LanceDB
```

**Event format**
```json
{ "event_id":  "slack:T123:1710501234.000200",   // unique per change, stable across redeliveries
  "op":        "upsert" | "delete",               // ACL changes arrive as upserts of the new record
  "division":  "redwood", "source": "slack",
  "doc_id":    "dsid_…",                          // required for delete; checked against the payload on upsert
  "source_ts": "2030-10-21T09:00:00Z",            // when it changed AT THE SOURCE: the ordering key
  "payload":   { "path": "slack/…json", "record": { …raw source record… } } }
```

**Normalizers.** `company_ai.ingest.normalize.normalize(ctx, division, source, payload)`: the bulk seed (`merge_datasets.py`) and the live feed (`pipeline.Ingestor`) call **the same code**. Every stored doc records `normalizer_version` (currently `3`: adds `source_ref`).

**Upsert rules in `company.db`**

| Situation | Action |
|---|---|
| New `doc_id` | Insert at version 1 → index it |
| `event_id` already processed | `duplicate_event`: no-op |
| `source_ts` older than the stored one | `stale`: ignored (out-of-order delivery) |
| Same `doc_id`, nothing changed | `unchanged` |
| Only `metadata` changed | `meta_updated`: row updated, nothing to re-index |
| Index-relevant content changed | `updated`: version+1, outbox `index` job |
| Only access fields changed | `acl_updated`: outbox `acl` job (priority 0), **no re-embedding** |
| Content **and** ACL changed | both jobs; the `acl` job is claimed first |
| `delete` | `deleted`: content **purged**, tombstone kept, outbox `delete` job (priority 0) |
| `delete` for an unknown doc | `delete_unknown`: tombstone created so a late, older upsert can't create it |
| Newer upsert onto a tombstone | `restored`: version+1, re-indexed |
| Validation / normalizer error | `failed` → `dead_letters` table; the stream continues |

Hashes: `content_hash` covers only what the index is built from: dataset, source_type, category, doc_subtype, title, text, date, author. **`metadata` is excluded**, because raw source fields such as `confidentiality` change together with ACLs and would otherwise force re-embedding. `acl_hash` covers division, visibility, departments and participants.

**Consistency guards**

| Risk | Guard |
|---|---|
| Duplicate delivery | `processed_events` keyed by `event_id` + content hash |
| Out-of-order delivery | `source_ts` comparison per doc; older events are `stale` |
| Deleted doc resurrected by a late event | Tombstones keep `source_ts`; only a *newer* upsert restores |
| Crash between SQLite and LanceDB | **Transactional outbox**: the doc change and the index job commit together; the indexer retries idempotently (delete chunks by doc_id, then insert) |
| Indexer acting on an outdated snapshot | Jobs are hints; the indexer reads the doc's *current* state, so many edits collapse into one re-index |
| Permission change / delete not yet in the index | Priority-0 jobs **plus a query-time re-check** of every retrieved chunk against SQLite's current ACL + `deleted` (`DocStore.access_of`) |
| Crash midway through a feed | Cursor advances in the **same transaction** as the event; resume is exact |
| Half-written raw file | Temp file + fsync + atomic rename |
| Untrusted payloads | `event_id` regex (also a safe filename), `safe_join` for file paths, doc_id must match payload |
| Silent drift | `reconcile()` compares `documents` with `index_state` |
| Replay after a normalizer fix | `--reprocess` bypasses event dedupe; hashes still prevent useless churn |
| Lost write between read and write | `BEGIN IMMEDIATE`: the write lock is taken before reading current state |

**Sync state.** The `sync_cursors` table stores the last processed position per source (e.g. Slack: last timestamp; Confluence: last `updated_at`). A periodic **reconcile** job compares the source and the store to catch missed events.

**Simulated live feed** (`make_feed.py`, deterministic: seed 42). Events carry **raw** source payloads, so the replay exercises the same normalizers as the seed:

| Kind | Count | Expected outcome |
|---|---|---|
| insert (held-back docs, date order) | 23,176 | inserted |
| edit (150 held-back + 50 seeded docs) | 200 | updated |
| stale (older edit delivered after the newer one) | 30 | stale |
| acl: Confluence → restricted (40), Gmail participant removed (35), Drive doc → personal (20) | 95 | acl_updated |
| delete (60 held-back + 40 seeded) | 100 | deleted |
| restore (deleted, then re-created later) | 10 | restored |
| duplicate (same event_id redelivered) | 100 | duplicate_event |
| poison: missing path, bad timestamp, bad event_id, unknown op, path traversal | 5 | dead letters |

`manifest.json` stores the expected final state of all 23,361 touched docs, computed independently with "newest `source_ts` wins".

**Result (2026-11-04, re-run on the v3 schema with identical outcomes):** replayed in two runs (stopped at 5,000 on purpose, resumed from line 5,001). Every outcome count matches the table. `--verify`: **0 mismatches** in content/ACL/deleted state. A full second replay produced 23,711 `duplicate_event` + 5 dead letters again and **no changes**. Store after replay: 586,512 live docs + 90 tombstones; outbox holds 23,386 index, 95 acl and 100 delete jobs for the indexer. Throughput is ~100 events/s, dominated by the fsync of the raw landing file plus one SQLite commit per event (fine for a feed; the bulk path exists for backfills).

---

## 7b. Chunking, indexing & retrieval (built; subset indexed 2026-11-08)

**Chunker** (`chunking.py`, `CHUNKER_VERSION = 1`)
- Character spans into the body (chunk text is never stored). Sizes in characters (~4 chars/token): target 1,600 (~400 tokens), hard max 2,000, overlap 240.
- Separators by source:
  - conversations (Slack, chats, transcripts, Apex chat events): new message line → line → sentence → word;
  - Gmail: the `---` message separator → paragraph → …;
  - everything else: heading → paragraph → line → sentence → word.
- Overlap (E12): whole trailing pieces; for non-conversations, the tail of a too-long last paragraph from a word boundary.
- `embed_text` = `title · source_type · category · date` + blank line + chunk text. `chunk_hash` = sha256(embed_text), the vector-reuse key.
- Measured on 6,046 real docs: 3.5 chunks/doc, median 1,417 chars, p90 1,591, max 1,998, **0 non-space characters lost**. Slack chunks start and end on whole messages.

**Embedder** (`embedding.py`): Ollama `/api/embed`, batches of 32, `truncate: true`, vectors L2-normalized. nomic task prefixes `search_document:` / `search_query:` are applied automatically (forgetting them silently hurts retrieval).

**Vector index** (`vector_index.py`): one LanceDB table per (model, chunker): `chunks__nomic-embed-text-v1.5__c1`.
- Columns: chunk_id, doc_id, doc_version, chunk_no, chunk_hash, division, source_type, category, date, visibility, departments[], participants[], vector[768].
- Writes are replace-by-doc (delete `doc_id IN (…)`, then add); quotes in ids/emails are escaped.
- `optimize()` compacts every 200 batches and at the end of a run.
- Search is **brute force** (exact) for now: fine at the subset's ~366k rows. An IVF-PQ ANN index is to be added when the full corpus is indexed.

**Indexer** (`indexer.py`): decision per doc = T6.
- Order: outbox first (priority 0 jobs before priority 1), then backfill from `reconcile()` restricted to the scope.
- Batches of 64 docs. Write order: LanceDB, then one SQLite transaction (D22).

**Subset scope** (D21): all Inazuma + Apex docs, the 812 Redwood docs expected by eval questions, and the first 50,000 seeded Redwood docs by `doc_id` (random UUIDs, so a deterministic random sample) = **125,377 docs**. Plus 23,361 outbox docs from the feed → **145,646 docs ≈ 365,623 chunks** (`indexer.py --estimate`).

**Retrieval** (`retrieve.py` + `access.py`)
- The vector leg runs in LanceDB with `lance_filter(user)` as a **prefilter**. The keyword leg uses FTS5 `MATCH`; the query is sanitized into OR-ed quoted tokens, so `INT-1000001` becomes a phrase. It is ACL-filtered by `sql_filter(user)` over `documents` and ranked by `bm25`.
- The two legs are merged with reciprocal-rank fusion (k = 60). Then `can_read()` re-checks each hit against the *current* ACL and `deleted` flag in SQLite, and the text is read from the body by offsets.
- Policy override: the Group CEO (`emp_0000`) reads everything.

**Updating an indexed document** (walkthrough, 2026-11-04). Example: an Apex runbook already indexed as 5 chunks gets an appendix.
1. **Event in** (F: feed → Ingestor): validate → land raw JSON atomically → `processed_events` dedupe.
2. **Normalize** with the shared normalizer → same `doc_id`, new text.
3. **Store transaction** (`_upsert`): stale `source_ts` → stop. Compare `content_hash` / `acl_hash`: content changed → new body, `version` 2, `index` job (priority 1); ACL changed → also an `acl` job (priority 0); only metadata → `meta_updated`, no job. Commit together with the event record and cursor.
4. **Window:** search still serves version 1 vectors/keywords; the re-check uses the current ACL (D15); snippets are affected by K12.
5. **Indexer claims the job**, reads the CURRENT row (jobs are hints), T6: indexed version 1 ≠ 2 → re-index.
6. **Re-chunk** the new body → 6 chunks. Chunks 0–3 have unchanged `chunk_hash` (same header + text) → vectors reused from LanceDB; chunks 4–5 embedded (2 Ollama calls instead of 6). A title/date/category change alters the header, so every chunk re-embeds.
7. **LanceDB replace:** delete rows `doc_id = …`, add 6 rows tagged version 2 with the current ACL copy.
8. **SQLite transaction:** drop old `chunks` + `chunks_fts` rows, insert new ones, `index_state` → version 2, job `done_at`. Crash between 7 and 8 → job still pending, redone idempotently.

**Smoke run (2026-11-04, CPU-only Ollama):**
- 150 docs from the outbox: the 48 delete jobs ran first, then 102 docs were indexed into 677 chunks, at 2.3 chunks/s.
- `search.py`: an Infrastructure & SRE user finds the restricted "GPU tenant degradation simulator" page via vector + keyword. A user outside the doc's departments does not see it.
- Tests (fake embedder): only changed chunks re-embedded; ACL change re-tags without embedding; deletes remove vectors, chunks and keyword rows; a crash between LanceDB and SQLite is redone without duplicates; the query-time re-check blocks a tightened ACL before the re-index.

---

## 8. Design decisions log

| # | Date | Decision | Reason | Alternatives considered |
|---|---|---|---|---|
| D1 | 2026-11-03 | Fully local and free stack | User does not want paid API costs | Hosted LLM/embedding APIs |
| D2 | 2026-11-03 | Merge 3 datasets into one group with 3 divisions | Realistic cross-division RBAC and scale | Use a single dataset |
| D3 | 2026-11-03 | Rebuild Redwood from the original GitHub JSON instead of the HF Parquet | HF dropped metadata (participants, spaces, subtypes) needed for RBAC | HF 4-column Parquet only |
| D4 | 2026-11-03 | Parquet as the seed/staging format, streamed writes | Separates parsing (minutes) from embedding (hours); columnar and compressed | JSONL, DuckDB, SQLite |
| D5 | 2026-11-03 | Access stored as `visibility` + `departments` + `participants`; overrides in the app layer | Simple, filterable inside vector search | Per-doc ACL lists of every user |
| D6 | 2026-11-03 | HR/salary/leave data never embedded; only via tools | Avoid leaking sensitive data through retrieval | Embed HR records |
| D7 | 2026-11-04 | Parquet = one-time seed only; ongoing data goes through incremental per-document ingestion | Rebuilding everything per change doesn't scale | Rebuild Parquet per batch |
| D8 | 2026-11-04 | Storage: raw JSON landing + SQLite (truth) + LanceDB (index) | Embedded, free, supports upsert/delete/filter + hybrid search; fits the laptop | Postgres + pgvector; Qdrant + SQLite |
| D9 | 2026-11-04 | Hold back ~5% latest dated docs per division as a simulated live feed | Demonstrates edits, deletes and ACL changes realistically | Synthetic events only |
| D10 | 2026-11-04 | LanceDB over ChromaDB | List-valued ACL filters inside the vector search (deciding); lower RAM and versioning (secondary). Its FTS advantage no longer applies after D19 (E4) | ChromaDB, Qdrant |
| D11 | 2026-11-04 | Normalizers extracted into `company_ai.ingest.normalize`, shared by seed and feed | One code path → seed and feed can't drift; verified by an exact parity check | Keep the batch script, write separate feed parsers |
| D12 | 2026-11-04 | Transactional outbox + idempotent indexer instead of writing LanceDB inside ingestion | No distributed transaction between SQLite and LanceDB; crash-safe | Dual writes |
| D13 | 2026-11-04 | `metadata` excluded from `content_hash` | ACL changes at the source also change raw metadata; avoid needless re-embedding | Hash every field |
| D14 | 2026-11-04 | Deletes purge content and keep a tombstone | Deleted content must really be gone; tombstone keeps ordering safe | Hard delete row |
| D15 | 2026-11-04 | Query-time ACL re-check against SQLite for every retrieved chunk | Closes the window where the index lags a permission change or delete | Trust index ACL copies |
| D16 | 2026-11-04 | Chunk in the indexer, structure-aware, ~400 tokens, contextual header | Chunking/model changes become re-indexes, not re-ingestion | Chunk at ingestion; fixed-size chunks |
| D17 | 2026-11-04 | Embedding model `nomic-embed-text` v1.5, 768 dims, via Ollama; no model comparison | Already installed, no new dependencies; user declined the comparison (E5) | bge-small (384), nomic truncated to 256, bge-large (1024) |
| D18 | 2026-11-04 | Cleaned text in SQLite; originals stay in `data/raw/`, referenced by `source_ref` | Atomic with the row, purgeable, fast for small values; originals needed for citations/audit (E8) | Reference-only to raw files; one cleaned-text file per doc |
| D19 | 2026-11-04 | Chunk map in SQLite (offsets, no copied text) + keyword search via SQLite FTS5 (contentless); LanceDB holds vectors + copied filter columns only | Single source of truth; no duplicated text; keyword search independent of the vector index (E9) | Chunk text + FTS inside LanceDB |
| D20 | 2026-11-04 | Slim `documents` row; body in `document_body`; bodies > 1 MB as content-addressed files in `data/blobs/` | Long values before ACL columns forced overflow-chain reads; files are faster above ~100 KB (E10) | Text column inside `documents`; all bodies as files |
| D21 | 2026-11-04 | First index milestone = subset scope (Inazuma + Apex + eval-expected + 50k sampled Redwood + feed) | Evals can run on it; ~366k chunks instead of ~2M | Index everything at once |
| D22 | 2026-11-04 | Indexer writes LanceDB first, then one SQLite transaction (chunks, FTS, index_state, jobs done) | A crash in between leaves index_state stale → redone; the reverse order could hide missing vectors from reconcile | SQLite first |
| D23 | 2026-11-04 | Embedding reuse from the doc's existing LanceDB rows by `chunk_hash` (no separate cache table) | No duplicate ~6 GB vector store; per-model tables imply the model (E11) | `embed_cache` table |
| D24 | 2026-11-04 | Overlap: whole messages for conversations, word-boundary tail for documents | Long paragraphs otherwise got no overlap (E12) | Whole pieces only; fixed character overlap |
| D25 | 2026-11-04 | Brute-force vector search until the full corpus is indexed; FTS5 indexes header + chunk text | Exact results; simple at ~366k rows; titles become keyword-searchable | Build IVF-PQ now |
| D26 | 2026-11-07 | Retrieval re-locates stale chunks by `chunk_hash` in the current body (K12) | Correct snippet during the edit → re-index window; no body history needed | Skip stale chunks (loses recall); keep old body versions |
| D27 | 2026-11-07 | `VectorIndex.replace` = one `merge_insert` per ≤500 docs with `when_not_matched_by_source_delete` (E15) | One commit: no moment without vectors, no orphans | Delete then add (2 commits) |
| D28 | 2026-11-07 | Inazuma ids from record keys (normalizer v4); migrated through the store (upsert new id + delete old id) | Positional ids shift on upstream insert/reorder; store path keeps outbox, tombstones and index consistent (E14) | Leave positional ids; fresh re-seed (would drop index state) |
| D29 | 2026-11-08 | One id function: `doc_id_of(division, source, payload)` in `company_ai.ingest.normalize`, backed by `inazuma.doc_id` / `apex.doc_id` / `redwood.doc_id`; every normalizer and `scripts/ingest/make_feed.py` call it (no inline id f-strings left) | User: id generator and normalizer must be common code for seed and feed. Before: seed and feed already shared `normalize()`, but the id rules were inlined in 13 `make_doc` calls and `make_feed.py` re-implemented the Apex rule | Leave ids inline; a separate id module outside the normalizers |
| D30 | 2026-11-10 | Vector search stays **exact** (brute force, no ANN index) in the active path; the ANN index (IVF-PQ) is deferred | User: ANN was proposed on performance grounds alone; the user wants to assess exact-search query time first, in the playground (N34). No ANN code exists yet, so nothing was removed | Build IVF-PQ now and compare recall (proposed after E18) |
| D31 | 2026-11-10 | Answer step with the local `llama3.2:3b` (Ollama), built so that guarantees sit in code, not the prompt: question split into search terms / main question / yes-no parts / time-window keyword (dates computed in code); the main answer never sees the yes/no parts; each verdict must quote a sentence that is found in the cited passage and pass a narrow second judgement, else "Not stated in the documents"; no rewrite pass | User asked for 1-line + "was it sev1" answers and chose llama. Prompt-only ("never guess") failed: the model said Sev1 = yes with no evidence. A rewrite pass (tried) wiped correct answers; a word-overlap rule (tried) rejected real evidence | Prompt-only grounding; a bigger model (4 GB GPU shared with the embedder); answer rewrite pass |
| D32 | 2026-11-10 | Playground restyled after Glean's layout (user's screenshots): icon rail, greeting, large composer with model label, Suggested/Recent/Mentions tabs, Today + activity cards, chat thread with collapsible steps, citation chips, document side panel. Own name ("Company AI"), no Glean logo, wording or assets. "Trending" became "This week · activity by source" | User asked for a Glean-like UI. We have no usage data, so a real trending list would be invented | Copying Glean branding; a separate frontend build (React) — the stdlib server + one HTML file keeps it local and dependency-free |
| D33 | 2026-11-10 | Yes/no verdicts: CODE finds evidence (title + body sentences containing a key word of the question; generic words like issue/incident and time words are not key words; `sev-1` == `sev1`), the model only judges one sentence at a time; a "no" needs a negation word in the sentence; the model's own quote is tried first only if it is in the passage and has a key word | K17: with model-chosen quotes a wrong "Sev1: No" passed both checks, and the decisive "[SEV1]" title was never quoted (titles were not quotable) | Model-only evidence (D31 version); trusting the judge's "no" |
| D34 | 2026-11-10 | The people directory (`t_people`: name, email, firm, department, title, level, manager, skills, active) is readable by everyone in the group; HR fields (salary, rating, leave, age, gender) are **not** in it and stay out of every lookup | A directory is normally visible company-wide and "who reports to X / what are the roles" needs it. HR access rule is still the user's call (open question: own record only, HR sees all) | Per-row ACL on the directory; exposing `hr_records` through the catalog now |
| D35 | 2026-11-10 | Table routing: the **model never writes SQL**. It fills a lookup spec (table, filters, group, aggregate) from a catalog; code repairs predictable slips (unknown columns dropped, alternatives → IN, bare year/month → range, placeholder values dropped, unknown category value → text search, grouped column not also filtered) and applies question cues (per/by X → group, firm named → division filter, open/unresolved → `is_open`, which/who → rows, superlative → sorted rows); a lookup runs only if the question has a table cue; ticket keys are looked up directly; access is applied by code; empty lists are dropped. Search always runs too, and the result reaches the answer model as passage [T] | User: "llama should get a catalog and tell which tables to look into". E23: prompt-only routing got 25/36 fully right; code rules → 33/36. Letting the model write SQL would let it reach any table/column and skip access | Model-written SQL; one combined understand+plan call (harder for a 3B model); model-only routing without the cue gate |
| D36 | 2026-11-10 | Table results are stated by **code**, not the model: a "From the records" line (scalar: "Number of tickets where division is redwood, severity is sev1, still open: 3,846"; grouped/list: row count, "first N" when capped) shown above the model's answer, with the full table T below; the model's "Not stated in the documents." is dropped when the records answer it. Grouped counts return up to 300 groups (NULL → "(none)"); "different / kinds of / types of X" groups by X | Live test: with the [T] passage in its prompt the 3B model still answered "Not stated in the documents" for the sev1 count, and earlier copied the raw table header into its answer; the roles question returned one total instead of titles | Trusting the model to restate table numbers |
| D37 | 2026-11-11 | **Decided 2026-11-12 → D49 (v2-m3 int8 @10).** Was pending user: which reranker and depth to put after hybrid fusion. Options: bge-reranker-v2-m3 int8 on the top 10 (~5.5 s CPU, hit@1 0.735, semantic hit@1 0.400); MiniLM-L12 on the top 20 (~2.4 s, 0.698 / 0.296); v2-m3 on the top 20 (~11 s, 0.742 / 0.456). Recommendation: v2-m3 @10 | E22 (all methods on the same top-40 pools) | bge-m3 embedding swap (better dense-only, but below hybrid and a full re-embed on a heat-limited GPU) |
| D40 | **Planner prompt frozen; judge models against it** (2026-11-11, user: "I wouldn't like to change the prompt if llm itself is the issue. Since there could be innumerable queries how far will u optimize individual prompts"). The same prompt gave an external LLM 5/5 correct plans (E27), so context and instructions suffice; small-model failures (E26, E28, E29) are model capability. Prompt changes only for a real context gap (e.g. a column the planner was never told about, K24), never to fix one question's behaviour. Next: measure qwen2.5:14b on the frozen prompt; possible code-side safeguard: show the plan in plain words before running it |
| D41 | **Filter values constrained by the JSON schema** (2026-11-11). The filter call's schema is built per table from live values: each category column may only take its stored values ("in" = a comma list of them, at most 6), other columns take free text; at most 6 filters; replies capped at 1,024 tokens (an unbounded pattern let the model loop for 5+ min). Prompt text unchanged (D40). Removes invented values entirely; does not fix route-level errors |
| D42 | **Plan review before running** (2026-11-11). Planner model qwen2.5:7b (`COMPANY_AI_PLANNER`, `--planner-model`), answers stay on llama3.2:3b. Playground: the question first returns the plan in plain words ("List tickets where severity is sev1, newest first, up to 1"), the user's conditions and how they were mapped, code notes; nothing is fetched until "Run this plan". "Edit plan" opens the plan as JSON; an edited plan is checked by code exactly like the model's (validate_plan via plan_to_raw) and marked "edited". Toggle "review plan" off for one-shot answers |

| D43 | **Planner model is a setting, behind one chat interface** (2026-11-12, user). `company_ai/query/llm.py`: `chat(system, user, schema)` with three backends picked by `make_chat(spec)` / `COMPANY_AI_PLANNER` / `--planner-model`: an Ollama model (`qwen2.5:7b`, `ollama:llama3.2:3b`); `claude:<sonnet\|opus>` = headless Claude Code (`claude -p`, no tools, no session, no settings/MCP, empty cwd) on the developer's own subscription, for development only (a shipped product needs an API key; the planning prompt goes to Anthropic); `openai:<model>@<url>` = any OpenAI-compatible server (vLLM/SGLang/llama.cpp), the path for a client's own box (e.g. DeepSeek V4-Flash on a DGX Spark). Prompt stays frozen (D40); code validation is the same for every backend. Client hardware note: V4-Pro (1.6T) does not fit a DGX Spark; V4-Flash (284B/13B active) fits one only heavily quantized, so its planning must be measured, not assumed |
| D44 | **OR groups in table filters** (2026-11-12, K25). A filter may carry `or_group` 1-3: filters sharing a number are alternatives (OR), all else ANDed. `build_sql` builds `(a) OR (b)`; `clean_spec` checks each grouped filter alone (unknown category values dropped, never merged into "in"; a group left with one filter becomes a plain filter); `describe` and the playground show "(issue_type is Bug or labels contains bug)". Filter prompt gained rule 7 + a t_people example ("engineers" = department OR title): a missing capability, not tuning for a question (D40) |
| D45 | **Claude is the default planner** (2026-11-12, user). `PLANNER_MODEL` = `claude:sonnet` (headless Claude Code on the user's subscription, D43); answers stay on llama3.2:3b. Local planners remain selectable (`--planner-model qwen2.5:7b`) |
| D46 | **max/min feeding a later step -> the top record** (2026-11-12, user, E32). In `validate_plan`, when a documents step has use_results_of = n and step n is an ungrouped max/min with a metric, step n becomes list, sorted by that metric (desc for max, asc for min), limit 1, with a note. A max/min nobody reads stays a number. Code repair, prompt unchanged (D40) |
| D47 | **"Recently" = the newest records, no age limit** (2026-11-12, user). The dataset is a fixed snapshot whose newest records can be months before the reference date, so "recent / latest" means the most recent ones by date, not "within N days". The planner's current behaviour (sort newest, no date filter for tables) stays; the yes/no check answering "yes, recent" for the newest incident (2026-08-28) is accepted. "Was it sev2?" -> "not stated" (not "no") is also kept as is |
| D48 | **Code grouped by stage** (2026-11-12, user: one flat folder was hard to review). `company_ai/` -> core / ingest / storage / index / retrieval / query / playground subpackages; `scripts/` -> ingest / index / eval / playground / explore; all imports absolute (`company_ai.query.planner`); moves done with `git mv` so history follows each file; `scripts/eval_planner.py` deleted (it called the removed `plan_lookup`; `scripts/eval/eval_plans.py` replaces it); README.md added with the annotated tree |
| D49 | **Reranker in the live search path; relevance over speed** (2026-11-12, user: "relevancy of answer matters more"; real users paraphrase, so semantic questions are the common case). bge-reranker-v2-m3 int8 (CPU) re-scores the top 10 fused hits (header + chunk text, as embedded); the rest keep hybrid order. Optional, **off by default** (2026-11-13, user: ~14 s searches on the throttled CPU are bad UX): `--reranker BAAI/bge-reranker-v2-m3-int8` / `$COMPANY_AI_RERANKER` in the playground and `search.py`, timing row `rerank_ms`; results are reported with and without it. Resolves D37 with its recommended option. ANN stays deferred (D30) until the full corpus: it trades relevance for speed. Gate retrieval on the paraphrased set too (E33) |
| D50 | 2026-11-13 | **IVF-PQ implemented and measured; defaults search_effort 1.0 + refine 50** (user: "implement the IVF-PQ and lets compare"). Built and evaluated on a copy (`data/index_ann`); **Built on the live `data/index` 2026-11-14 (user: "build it"): 32 s, 39 MB; D30 superseded.** Live check, first 40 golden questions: hit@1 0.75, hit@10 0.975, MRR 0.833 = exact on the same 40. `VectorIndex` uses the index when one exists, with adaptive probing (min nprobes, max unlimited) so narrow ACL filters still return k results | E34: same hit@k / MRR as exact on both question sets; vector leg 5-7x faster (55-112 ms vs 290-510 ms); nprobes 20 + refine 10 lost most true neighbours for a narrow-ACL user |
---

## 9. Open items / next steps

- [x] Refactor normalizers out of `merge_datasets.py` into reusable per-document functions (fixed K3, K4)
- [x] `company.db` schema + `DocStore` with hash/version/tombstone/ACL logic
- [x] Seed loader: Parquet → SQLite (with the feed held back)
- [x] Feed generator + resumable replayer with edits, deletes, ACL changes, duplicates, stale and poison events; verified
- [x] Embedding model chosen: `nomic-embed-text` v1.5, 768 dims (D17)
- [x] `source_ref`, slim `documents` + `document_body` + blob files, `chunks` + `chunks_fts` schema (D18–D20)
- [x] Chunker + LanceDB `VectorIndex` + indexer (outbox + reconcile backfill) + hybrid retrieval with RRF and ACL re-check; smoke-tested on real data (D21–D25)
- [x] K11 resolved: driver 570, GPU embeddings ~60–70 chunks/s (2026-11-07)
- [x] **Subset indexing run** done 2026-11-08 (365,623 vectors, verified against the chunk map); recall check done (E18). Next: user assesses query time in the playground (N34); ANN index deferred (D30); FTS cost, semantic-question error analysis, agree recall gate
- [x] E14 natural Inazuma ids: normalizer v4 + migration, verified (D28)
- [ ] Delete `data/backup_v3/` (≈ 5 GB) once v4 is trusted
- [ ] Recall check on the eval questions once the subset is indexed (expected doc in top-k)
- [ ] Decide K10 (internal participants missing from the directory)
- [ ] IVF-PQ ANN index when moving to the full corpus; job lease columns if more than one indexer worker
- [ ] Re-verify current Chroma metadata capabilities if the vector-store choice is ever revisited (E4)
- [ ] Dead-letter retry command
- [ ] Index a subset first (all of Inazuma and Apex plus ~50k Redwood), then run the evals
- [x] K12 fixed + E15 atomic replace (D26, D27); 42 tests pass
- [ ] Decide on K6 (Leave Policy placeholders)
- [ ] `git init` the project
- [ ] Cleanup: throwaway scripts (`peek*.py`, `stats.py`, `survey_redwood.py`, `scan_redwood.py`)
- [x] Step 2 of the plan (2026-11-10): query tables (N37), catalog + lookups (N38), planner (N39) wired into answers and the playground; 51 tests pass
- [ ] Step 1 finish (E22): bge-m3 / nomic done (keep nomic; bge-m3 better dense-only but not worth a full re-embed now); all methods done; reranker + depth choice pending the user (D37: v2-m3 @10 ~5.5 s vs MiniLM @20 ~2.4 s vs v2-m3 @20 ~11 s)
- [ ] Step 3: per-query fusion weights (identifiers → keyword weight) + reranker; measure vs hit@1 0.632 / hit@10 0.851; llama-decided weights vs rule-based
- [ ] Step 4: fresh held-out test questions per question kind (tables, docs, mixed, yes/no, dates)
- [ ] Open with user: HR access rule (D34), per-firm "today" date, GPU clock cap (K20)
- [ ] Rebuild `t_*` automatically after ingestion runs (now manual: `scripts/ingest/build_tables.py`)

---

## Changelog

- **2026-11-03**: Datasets downloaded and merged into `data/unified/` (586,602 docs). Redwood rebuilt from the original sources with full metadata and subtypes. Apex actor/tag parsing bug fixed.
- **2026-11-04**: INFO.md created. Storage architecture (D8), seed vs. incremental ingestion (D7) and feed hold-back (D9) decided.
- **2026-11-04**: Ingestion built (D10–D16). Normalizers extracted into `company_ai/` (v2: K3, K4 fixed; exact parity otherwise). Seed loaded into `company.db` (563,426 docs + employees + HR). Simulated feed of 23,716 events replayed, resumed mid-way and verified (0 mismatches). 18 tests passing.
- **2026-11-04**: Design evaluations E1–E10 recorded (section 5b), including corrections (Chroma memory estimate). Storage reworked (D17–D20): normalizer v3 adds `source_ref`; slim `documents` rows with bodies in `document_body` (blob files above 1 MB); `chunks` + FTS5 `chunks_fts` schema created for the indexer. Parquet rebuilt, re-seeded, feed regenerated and replayed: identical outcomes, VERIFY PASS. 26 tests passing.
- **2026-11-04**: Added section 5c, the pipeline entities registry (nodes N1–N30, flows F1–F14, state machines T1–T5), to be kept current and used for the final flow graph. Clarified who queues index jobs: the Ingestor, inside the doc's transaction (outbox); the seed's jobs come from `reconcile()` instead.
- **2026-11-04**: Chunker, LanceDB vector index, indexer (outbox + reconcile backfill), access rule and hybrid retriever built (D21–D25, E11–E13, N20–N32, T6). 40 tests passing. Smoke run on real data: 150 docs → 677 chunks; ACL verified both ways via `search.py`. Found K10 (participants missing from the directory) and K11 (Ollama can't use the GPU with driver 535). Full subset run (~366k chunks) waits on the K11 decision.
- **2026-11-04**: Walked through the update path of an indexed doc (7b "Updating an indexed document"); found K12 (stale snippet window).
- **2026-11-04**: E14 (doc_id scheme, positional-id weakness), E15 (LanceDB updates, `merge_insert` proposal), E16 (LanceDB vs conventional DBs). nvidia-driver-570 installed by the user; session paused for reboot (resume list in section 9).
- **2026-11-07**: After the reboot: driver 570 verified, GPU embeddings ~60–70 chunks/s (K11 resolved). Fixed K12 (D26) and made vector replace atomic with `merge_insert` (D27); 42 tests pass. Started the subset indexing run.
- **2026-11-07**: E14 done: normalizer v4 (Inazuma ids from record keys, key-based `source_ref`), migration N33 for 3,562 changed ids, verified by fresh seed + replay (PASS) and doc-for-doc equality with the live DB. Found the GPU thermal-throttling (90 °C, 210 MHz), which cut indexing to ~10–15 chunks/s.
- **2026-11-07**: Measured query latency (K14, head-of-line blocking) and real sustained throughput from `index_state.indexed_at` (31 chunks/s in minute 1, then median 12.4). `VectorIndex.search` selects `_distance` explicitly (LanceDB deprecation warning). Wrote the student case study as a Claude Doc: "Enterprise Knowledge Assistant Case Study" (https://claude.ai/artifact/JNxAx1YBbKkcVrkQvwDES6).
- **2026-11-07**: Case study edited for a production framing: removed the teaching-scenario note and benchmark/laptop/demo/interview wording; added "Why document bodies live in SQLite, not in files" (from E8, E10, D20) to the ingestion section.
- **2026-11-08**: Thermal shutdown stopped the backfill at 79,168/119,176 docs and left LanceDB version 1738 as empty files (K15). Quarantined them, rolled back to version 1737, verified LanceDB == SQLite chunk map (308,627 chunk_ids). Case study block diagram redrawn top-down with the three firms, connectors, ingestion and the atomic commit.
- **2026-11-08**: D29: one doc-id function (`doc_id_of`) shared by seed (merge), feed pipeline and feed generator; parity-checked against all stored ids; 43 tests pass. E17 extended with the seed-vs-feed write-path audit.
- **2026-11-08**: Indexer restarted 03:03 (GPU 62 °C idle): 40,008 backfill docs left. Added a thermal guard (scratchpad `thermal_guard.sh`, log `data/thermal_guard.log`): SIGSTOP the indexer at >= 87 °C, SIGCONT at <= 75 °C, so overheating pauses the run instead of shutting the laptop down (K13/K15).
- **2026-11-08**: Subset indexing finished (47.9 min, guard paused ~40x at 87 °C, peak 88 °C, no shutdown): 365,623 vectors == 365,623 chunk-map rows. First recall check (E18): hit@10 0.851, MRR 0.709 on 570 Redwood questions; semantic questions weak (hit@10 0.552). Query embedding 6 ms when idle (confirms K14).
- **2026-11-10**: D30: exact vector search kept, ANN deferred (it had only been proposed, never coded). Added the query playground N34 (`scripts/playground/playground.py`: web UI on 127.0.0.1:8790 or `--console`) with query-type hints from the E18 results and per-stage timings (`Retriever.search(timings=)`, results unchanged; 43 tests pass). Port 8765 was taken by another local app. Hint examples checked: typical queries take 0.5–1.2 s as CEO with Ollama idle (embed 6–60 ms, vector 380–550 ms, keyword 60–790 ms, fusion ≤ 10 ms).
- **2026-11-10**: K16: the playground is retrieval only, so instruction-style questions return passages; instruction words also degrade the search, and "recently" is not understood (no date filter; Redwood dates 2001–2035).
- **2026-11-10**: D31: answer step (N35, `llama3.2:3b`) in the playground: question understanding, date window in both search legs (`Retriever.search(window=)`), grounded answer with [n] citations, verified yes/no checks. User's query now: 1-line PolarisPay summary + "Sev1: not stated in the documents" (before: invented "Sev1: Yes"). Answers take ~3–5 s (understand ~0.8 s, search ~0.8 s, answer ~0.9–2.5 s, checks ~0.7 s each). K17 logged (small-model guessing; mitigations). 45 tests pass.
- **2026-11-10**: E19: comparison with Glean (same category and core pattern; gaps: connectors/permission sync, knowledge-graph ranking, model size, product surface).
- **2026-11-10**: D32: Glean-style playground UI (N36 home cards, chat view, document panel; checked by headless-Chrome screenshots). D33: yes/no evidence found by code, judged per sentence by the model; "no" needs a negation; titles are evidence. Sev1 now answered from the "[SEV1] FiskPay …" title; no wrong verdicts in the test set, some conservative "not stated". 47 tests pass. Answers 4–13 s (each yes/no part adds ~1–5 s of single-sentence checks).
- **2026-11-10**: E20: data-gap analysis for a varied question range (11 question classes, gaps G1–G10, capabilities C1–C7, suggested order); triggered by the roles / leaves / latest-policy test questions. No quick fixes applied (user's call).
- **2026-11-10**: E21: vector-only 0.704 hit@10 vs keyword-only 0.837 vs hybrid 0.851 (570 questions): keyword search stays; fusion weights worth tuning; K19 vector leg underperforms (semantic 0.30). Routing via a data catalog discussed (E20 C1/C2): model picks from fixed lookups, code runs them with permissions; needs the tables first.
- **2026-11-10**: E22 (partial): reranker test on fixed top-40 pools; MiniLM-L12 lifts hit@1 0.632 → 0.693 but ~4.7 s/question on CPU; GPU runs stalled on heat (K20: guard deadlock with a parallel CPU job, guard froze itself; replaced by one anchored watchdog, jobs sequential and checkpointed).
- **2026-11-10**: E22: bge-m3 vs nomic dense-only on the same pools (bge-m3 0.589 vs 0.509 hit@1; both below hybrid 0.632); keep nomic for now. Guard relaxed to 90/82 °C for read-only scoring (K20). bge-reranker-base: hit@1 0.688, hit@10 0.884, semantic hit@1 0.384 (MiniLM 0.296), 12.7 s/question CPU.
- **2026-11-11**: GPU temperature waits removed from queries/evals (user: guards only make sense for indexing); `scripts/gpu_cool.py` deleted.
- **2026-11-11**: E22 complete: bge-reranker-v2-m3 int8 best (hit@1 0.744, hit@10 0.904, semantic hit@1 0.496) but ~22 s CPU at depth 40; depth table added (D=10 keeps most of the hit@1 gain). Reranker choice pending (D37).
- **2026-11-10**: Step 2: N37 query tables (tickets 41,874 / deals 15,016 / sales 13,510 / clients 399 / people 1,476, normalized state, priority, severity), N38 catalog + allow-listed parameterized lookups with access, N39 planner (D35; model fills a spec, code repairs + cue rules; E23 25/36 → 33/36), answers get table passage [T], playground shows the lookup, its repairs and the rows. D34 directory group-readable, HR fields excluded. 51 tests pass.
- **2026-11-10**: D36: table results stated by code ("From the records" line + table T); roles question now returns 274 titles across the group (63 people without a title: Apex has none). 51 tests pass.
- **2026-11-11**: E25: planner prompt's translation rule moved ahead of the catalog (fix 1 of 4 from the prompt review); 5-phrasing A/B recorded. 53 tests pass.
- **2026-11-11**: E26: planner examples fixed (no firm bias, real 'platform' mapping, a translation + year example); qwen3:4b pulled (2.5 GB) and compared with llama3.2:3b on 5 phrasings: no clear winner, qwen 4–8x slower. 53 tests pass.
- **2026-11-11**: E27 external-LLM plan comparison started (Q6: plan right, search could not read the found ticket); K23 recorded (table records vs subset search index).
- **2026-11-11**: E27 tally: external LLM #1 5/5, llama3.2:3b 2/5, qwen3:4b 0/5 on the same prompt. K24: Linear tickets have no issue type; their labels are stored in t_tickets but missing from the planner's catalog.
- **2026-11-11**: K24 fixed: `labels` in the catalog (P0 + label bug = 117 tickets). Limit clamps noted; capped lists carry the total ("40,440 rows, showing the first 50"). `in` values checked like `=` values. K23 fixed: a documents step using table results reads those records' documents directly (`Retriever.read_docs`, via record, up to 3 records, 4,000 chars each), so un-indexed records are still read (SUP-112358 now found). D39 two-call planner built (route + filters per table step; one-call kept as make_plan_one_call); E28 first smoke failed. 54 tests pass.
- **2026-11-11**: qwen2.5:7b pulled (4.7 GB); E29: two-call beats one-call on 7B (22-63 s vs 44-120 s per plan); vocabulary now right, remaining errors are count-vs-list and invented filters.
- **2026-11-11**: D40: planner prompt frozen (user); models are compared against it; next candidate qwen2.5:14b.
- **2026-11-11**: 14B ruled out by the user (too heavy for this laptop; 4B already strains the 4 GB GPU). Practical ceiling = 7B. Proposed: qwen2.5:7b two-call planner + schema-constrained filter values + plan confirmation before running.
- **2026-11-11**: D41 constrained filter schema + reply cap; D42 planner = qwen2.5:7b with plan review in the playground (plan -> review/edit -> run); E30: 7B two-call 3/6 right + 1 near, run-to-run variance seen; playground restarted (plans qwen2.5:7b, answers llama3.2:3b). 56 tests pass.
- **2026-11-12**: D43 swappable planner backends (`company_ai/query/llm.py`: ollama / `claude -p` on the subscription / OpenAI-compatible for a client box); E31 Claude Sonnet plans 6/6 on the frozen prompt at 9-11 s; K25 (no OR across filter columns) found. 57 tests pass.
- **2026-11-12**: D44 OR groups in filters (K25 fixed: P0 bugs 1 -> 118); D45 Claude Sonnet default planner, playground restarted and checked (plan, run plan, one-shot). E32 held-out set with Claude: 35/40 and 36/40 strict, 2 real errors (max instead of list in chains). `scripts/eval/eval_plans.py` replaces the stale `eval_planner.py` for plan scoring. 58 tests pass.
- **2026-11-12**: D46 max/min used by a later step -> top record; both E32 chain errors fixed. 59 tests pass. Planner comparison written up for readers (case study).
- **2026-11-12**: K26 fixed: records read by a later step carry their table fields as a code-written first line, so yes/no checks can quote them (sev1 question now verified yes). 60 tests pass.
- **2026-11-12**: D47 "recently" = newest records, no age limit (user); no tightening of the yes/no check.
- **2026-11-12**: code put under git: private repo `sachin80d/enterprise-knowledge-assistant-ai` (main); `data/` (26 GB), `.venv`, caches and logs are gitignored.
- **2026-11-12**: D48 code restructured by stage (subpackages + script folders), README.md added; 60 tests pass; playground now `scripts/playground/playground.py`.
- **2026-11-12**: GitHub repo renamed `sachin80d/company-ai` -> `sachin80d/enterprise-knowledge-assistant-ai` (user); origin updated. The local folder is still `company-ai`.

- **2026-11-12**: Case-study doc: Phase 1 diagram redrawn with the stores each step writes (raw archive, raw event log, company.db transaction 1 and 2, LanceDB). Review laid as 15 suggestions (jargon tightening, 60 tests, recall E18, measured 6 h 43 min backfill, idle latency, storage footprint, INC-7 = K15, Johnson–Lindenstrauss note, inverted-index vocabulary row). Found K27 (LanceDB version growth).- **2026-11-12**: Case-study doc: new section "The box it runs on" after the headline numbers (CPU i7-11800H 8C/16T, 30 GB RAM, RTX 3050 Ti Laptop 4 GB + what it limits; user asked not to name the laptop model), at the user's request for one-box context.

- **2026-11-12**: E18 label corrected: the 0.827 reported as "all-expected@10" is recall@10 (mean share of expected docs in the top 10); strict all-found@10 is 0.795 (multi-doc questions 0.645). Recomputed from the saved per-question results; no re-run.
- **2026-11-12**: Case-study doc: suggestion card adding the staged-indexing rationale in the Capacity plan (cohort = 365,623 chunks ≈ 18% of ~2.05M, 145,556/590,164 docs = 25%; 6 h 43 min measured; why: recall measurable, all divisions/ACL rules covered, cheap re-embeds, thermal risk; known cost K23) and relabelling the cohort row. Rationale per D21.
- **2026-11-12**: Case-study doc: suggestion card adding recall@10 0.827 next to hit@10 0.851 in the retrieval-recall headline row.
- **2026-11-12**: D49: reranker (bge-reranker-v2-m3 int8, CPU, top 10) added to the live search path (`retrieval/rerank.py`, `Retriever(reranker=, rerank_depth=)`, playground/search.py `--reranker`); model copied from /tmp into `data/models/fastembed/`; 62 tests pass. E33 started: paraphrased set + retrieval eval script (N42–N44).
- **2026-11-13**: E33 done: reranker v2-m3 @10 in the live path, original hit@1 0.632 -> 0.744 (semantic 0.248 -> 0.408), paraphrased 0.609 -> 0.689 (semantic 0.296 -> 0.448); hit@10 unchanged; search p50 9.7-14 s on the throttled CPU.
- **2026-11-13**: Reranker made opt-in (default off) at the user's request; case study to show results with and without it, plus a retrieval-flow diagram.
- **2026-11-13**: Case-study doc: added the query-path diagram under "Query plane" (user question → planner → table step / documents step → vector + keyword legs → fuse + live ACL re-check → optional rerank → answer) and a "Retrieval quality, with and without the reranker" section (E33 four-way table + latency) before the Capacity plan.
- **2026-11-13**: Case-study doc "Query plane": added Planner (context, route + filter calls, step kinds, code checks/repairs + fallback, plan review, model setting + frozen prompt; D38–D47), Table step, a "Documents step: hybrid search" heading over the existing search list, and Answer step (cited passages, yes/no quote check, K17) to match the new query-path diagram.
- **2026-11-13**: Case-study doc: "Documents step" got its own introduction (runs only when the plan has a documents step or on fallback; query, collections + firm, time window, sort newest = 3×k then by date, use_results_of carries keys/titles + reads the records directly; several steps merged without duplicates) ahead of the search list.
- **2026-11-13**: Case-study doc: new tab "Scaling to 100M chunks" (sizing extrapolated from Phase 1 measurements: 307 GB raw vectors / 77 GB int8 / ~10 GB PQ, exact search ~160 s/query, FTS5 ~55 GB, source of truth ~190 GB, ~18 days embedding on one laptop GPU; Path A embedded LanceDB IVF-PQ on object storage vs Path B Qdrant HNSW cluster, figures from user-supplied published comparisons labelled as reported; what stays (CQRS rebuild, live ACL re-check, idempotent writes, RRF); per-firm partitioning; choose by measured concurrency; gate = E33 eval original + paraphrased within tolerance of exact + p95 at peak; order of work). Linked from the main tab under Scale-out plan.
- **2026-11-13**: Scaling tab: added "Moving to Qdrant: re-index time" (copy stored vectors, no re-embed; read ~307 GB <1 h, upload 0.5–3 h at 10k–50k pts/s, HNSW build several h/shard, total ~0.5–1 day; re-embed only on model change ~18 days per laptop GPU) and "Query performance, side by side" (LanceDB exact / IVF-PQ / Qdrant HNSW; estimates labelled reported; measurement plan on Phase 1 vectors). Pointer added at the end of Performance and capacity in the main tab. All estimates, not measured.
- **2026-11-13**: Case-study doc terminology: "vector index" -> "vector store" (LanceDB table with no ANN index; exact scan) in 4 text places + both diagrams (Phase 1 blocks, architecture); "search index" (vector store + FTS5) kept. Query plane paragraph now states explicitly: no ANN index by design; IVF-PQ unnecessary at 366k (exact ~590 ms), build as vectors grow (~3.3 s at 2.05M, ~160 s at 100M); trigger = exact-scan p95 over the latency budget; accepted only if golden-set recall (original + paraphrased) stays within tolerance of exact (D30).
- 2026-11-13: K28 (--watch never optimizes) logged while explaining IVF-PQ upkeep.
- 2026-11-13: K28 fixed: watch-mode indexer optimizes every --optimize-every s (600) after writes; test added (63 pass).
- 2026-11-13: D50/E34: IVF-PQ implemented (VectorIndex.build_ann_index, search_effort/refine settings), N45 build_ann.py, N46 bench_ann.py; built on copy data/index_ann (34 s, 39 MB); identical retrieval metrics to exact, vector leg 5-7x faster; live store unchanged.
- 2026-11-14: D50: IVF-PQ index built on the live vector store (32 s, 39 MB); 40-question live check matches exact. Running playground must be restarted to pick it up.
- 2026-11-14: Case-study doc: new tab "IVF-PQ index" (order a3: what was built, how search uses it, settings per user, before/after, upkeep, limits); main tab updated where it said no ANN index (.16293 rewritten with link to the tab, vector-search table cell, performance paragraph, capacity paragraph).
- 2026-11-14: scripts/playground/README.md: how to start, stop and restart the playground (restart after index changes); linked from README.md; playground docstring no longer says exact search (D50).
- 2026-11-14: Case-study doc (main tab, chunking section): added "Compared with naive chunking" table and "Overlap is a safety margin, not a requirement" paragraph (overlap vs none not measured; user chose not to test).
- 2026-11-14: Case-study doc (chunking section): added "Why chunk at all" (precision, answer-model context, reranker cost; encoder limit 8,192 tokens ≈ 6,000 words ≈ 12 single-spaced pages, not binding).
- 2026-11-14: Book-style doc "Building an Enterprise RAG System: A Field Guide from One Real Build" (https://claude.ai/artifact/12JPwVmvTBfjcJ7Wr5gCHk): preface + 18 chapters, overview -> HLD -> LLD with code, results vs R1-R11, performance, operations, scaling, glossary. New measurement for it: per-stage search timings, 48 golden questions, live store with IVF-PQ: embed 8 ms, vector 67 ms, keyword (FTS5) 994 ms, fuse+ACL+text 2 ms, total p50 1,071 ms / p95 1,540 ms (keyword = 93%). Case-study doc not changed for this.
- 2026-11-14: Book doc restructured into tabs: "Preface" (title + preface) plus one tab per chapter ("1. The problem" … "18. Trade-offs and lessons"), content unchanged; charts, Verdict dropdowns and the relevance-threshold comment carried over.
- 2026-11-14: Book doc Ch3 "3.1 Components": added a component diagram above the table (write path raw log → ingestor → document store → outbox → indexer → vector store; read path playground → planner → retriever → answerer, retriever reading both stores, planner table steps against SQLite) plus one sentence on how they interact. Full-book PDF exported to ~/Downloads/Enterprise-RAG-Field-Guide.pdf (now predates this diagram).
- 2026-11-14: Book doc: added one drawn diagram per chapter where none existed (Ch1 group and corpus; Ch4 path of one event; Ch5 one access rule at three points; Ch6 chunking; Ch7 incremental indexing; Ch8 IVF-PQ search and compression; Ch9 hybrid legs and RRF; Ch10 bi- vs cross-encoder; Ch11 planning pipeline; Ch12 answer checks in code; Ch13 evaluation gate; Ch14 verdict tiles; Ch15 GPU/CPU/shared cooler; Ch16 upkeep jobs and monitoring; Ch17 today vs 100M; Ch18 lessons as three pillars), each with one sentence under it. Ch2 keeps its existing architecture diagram, Ch3 got its components diagram earlier. Diagrams use only facts already in the text.
- 2026-11-14: Book doc Ch4 diagram redrawn with the real SQLite tables written per event: documents (identity, descriptive meta, access columns, hashes, plus a raw `metadata` JSON column), document_body (text; >1 MB as content-addressed blob file), index_outbox, processed_events, sync_cursors; dead_letters outside the transaction. Confirmed from company_ai/storage/store.py: no separate ACL table and no separate per-document metadata table.
- 2026-11-14: Book doc: new tab "19. Team and timeline" (tab b0ad9e30-3340): prototype built by 1 engineer in 3 days vs production realities (unknown scenarios, multiple stakeholders, maintenance); minimum 2 engineers even with AI agents (A data/access, B search/product, cross-review of access code); team size by phase; 16-week plan to launch from the prototype (Gantt + table); scenarios 2.5 months to 5 months, 6-8 without agents, +2.5-3 months to 100M; slip risks. All figures are estimates.
- 2026-11-14: Book doc Preface: added a brief "Realistic resources and timelines" paragraph (1 engineer / 3 days for this build vs ≥2 engineers and ~3.5-4 months to production) with a link chip to Chapter 19, placed before "Conventions".
- 2026-11-14: Book doc: Ch19 new section 19.5 "Where the time goes" (32 engineer-weeks: data engineering ~36%, UAT/pilot ~31%, platform ~17%, requirements + eval set ~8%, security assurance ~8%; requirement clarification/approvals/UAT feedback cost calendar time more than effort; no published RAG time-split survey found, Anaconda State of Data Science 2020-2022 data prep 38-45% cited as closest evidence). Preface paragraph got one matching sentence.
- 2026-11-14: Book doc Ch19 19.5 revised: added "Tuning the system, indexes and data" ~4.5 engineer-weeks (~14%) as its own line (re-tuning chunking, fusion weights, index settings, planner vocabulary on real data at full scale; most open-ended, continues after launch; system tuning, not model fine-tuning); rebalanced data engineering ~10.5 (~33%), UAT ~7 (~22%), platform ~5 (~16%), requirements ~2.5, security ~2.5; Preface sentence updated to match.
- 2026-11-14: Book doc diagrams: one shape vocabulary across all architecture/flow diagrams (Ch2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 16, 17), each with a shape key: cylinder = datastore, rounded box = process/job, hexagon = model, pill = person or external system, folded-corner page = data artifact, diamond = decision. Conceptual/chart figures (Ch1, 6, 8, 14, 15, 18, 19) unchanged. Ch13 release gate is now a diamond (its "ships only if it holds up" line dropped; the subtitle says it).
- 2026-11-14: Book doc diagrams, shape vocabulary refined: stick figure for users (Ch2, 5, 9, 11, 12), plug icon for connectors (Ch2, 4, 17), folder for the raw event log directory (Ch2, 3), folded page for files (Ch17 raw JSON event files); data in flight moved from folded page to parallelogram (Ch5, 10, 11, 12, 13); keys updated.
- 2026-11-14: Book doc Ch4 diagram: the "Land" step is now drawn as the raw event log folder ("Raw event log", "raw_events/, fsync"), matching Ch2/Ch3; key gains "directory". The text in 4.2 still calls the step "Land".
- 2026-11-14: Book doc Ch19: added a tech lead / architect (about half-time during the build, ~1/5 when running, closer to full-time at 100M) owning consistency, fault tolerance, SLAs/capacity, scaling path, eval gates, observability, documentation, design/code reviews and the client technical counterpart; role table row, team-size table now "People", Gantt lead lanes (design weeks 1-3, reviews/evals/observability 4-16), timeline note, ~8 lead-weeks on top of 32 engineer-weeks (plan length unchanged). Preface: suggestion to add "plus a part-time tech lead or architect".
- 2026-11-14: Book doc Ch19 tech lead role extended: consistency = data across stores + conventions across engineers; security and privacy architecture (access model, R2 audit sign-off, R6 deletion, R3 locality); cost with capacity; key decisions and their record (D-numbers); release, rollback, incident escalation; eval gates owned by the lead, sets built/run by engineers. Preface suggestion revised to name the cross-cutting qualities.
- 2026-11-14: Book doc Preface: new "What this book does not cover" paragraph + list (external security incl. TLS/secrets/rate limiting/pen testing/prompt injection; observability stack; HA/backups/DR; CI/CD and release; audit logging and compliance; load testing), noting Ch19 covers sign-on, deployment, monitoring, backups and the rest needs scoping with client security/ops.
- 2026-11-14: Book doc Preface "not covered" list: added answer faithfulness at scale (not scored over a set, Ch12) and data residency for planning (frontier planner sends question text off the machine; clear with client or use local planner, Ch11).
- 2026-11-14: Book doc Ch4 4.4: added "Race conditions and how they are handled" (outbox jobs = thin/trigger-only events) + table problem/solution/ours: stale read->re-read from source of truth; out-of-order->versioning, per-key ordering (one indexer); lost update->optimistic concurrency control (not needed with one indexer; needed with 2+); duplicate delivery->idempotent consumer; lag->reconciliation; stale ACL->read-time authorization.
- 2026-11-14: Answer eval (scripts/eval/eval_answers.py): golden questions through the full answer path, judge claude:sonnet scores faithfulness (claims supported by the passages the answer model saw; judge never sees the golden answer) and correctness vs gold (correct/partial/wrong/abstained); --limit N = fixed stratified sample (seed 7); checkpoint/resume; SIGUSR1 stack dump. Smoke 3/3 ran. First 50-question run stalled -> K29 fixed.
- 2026-11-14: Reconciliation sweep frequency: runs once per one-off indexer run; --watch mode never runs it (drift only caught at next manual run). Production would run it periodically (e.g. nightly) + after restores/model changes. User: not required now.
- 2026-11-14: **E35 answer eval, 50-question stratified sample** (llama3.2:3b answers, claude:sonnet plans + judge, no reranker; data/eval/answers_llama3.2-3b_rr-off_n50.parquet, 17 min, p50 10.6 s/question): faithfulness 0.835 of claims supported, 67% of answers fully faithful; correct 38%, partial 22%, wrong 30%, abstained 10%; right doc retrieved 80%. Doc not found (10) -> never correct (5 abstained, 4 wrong, 1 partial). Doc found (40) -> 19 correct, 10 partial, 11 wrong: answer-model share of the errors. Best: basic (77% correct, 0.98 faithful); worst: semantic and metadata (doc found 46% / 67%).
- 2026-11-14: Book doc: E35 added as Ch14 new 14.3 "Answer quality" (method + results table + retrieval-ceiling analysis; old 14.3/14.4 renumbered 14.4/14.5); Honesty verdict evidence and 14.5 next step updated; Ch12 "Not yet measured at scale" -> "Measured on a sample"; Preface not-covered bullet -> "Answer quality at scale" (sample only, not full set). Explained tombstones to user (out-of-order resurrection guard).
- 2026-11-15: Chunk header date reviewed with user: not useful for semantic search; logged as K30 TODO (drop date, re-index later). Chunker is own code (D16 compared only vs fixed-size, libraries not evaluated).
- 2026-11-15: K31 TODO: swap custom chunker core for LangChain RecursiveCharacterTextSplitter (add_start_index for spans; per-source separators for chat/email), in the same re-index as K30.
- 2026-11-17: Book doc Ch15: new 15.6 "Caching: where it would cut time and cost" (8-stage table: what to cache / saves / stale when / in build; only model keep_alive exists). Plan cache first (only per-query cost, no docs/ACL); access in every key from search on (R2). Corrected chat claim: query embedding is ~6 ms (E-latency), not 50-100 ms; Sonnet plan ~9-11 s.
- 2026-11-17: Book doc Ch16: new 16.5 "Production layout and the monitoring stack": layered container diagram (widget 9e575e4c-8abc; app / query / indexing / model serving / data layers + monitoring column; solid = built, dashed = needed for production; hexagon models, cylinder stores, folder for >1 MB bodies) + table of monitoring parts (Prometheus, Grafana, OpenTelemetry/Jaeger, Loki, Alertmanager = planned; stage timings + quality evals = built). Modelled on a user-supplied reference layout.
- 2026-11-17: Book doc Ch18: new 18.3 "Advanced RAG topics: which this build needs" (13 topics: status / in build / do we need it; query expansion judged probably not needed: paraphrase cost only 85->83% hit@10); glossary renumbered 18.4.
- 2026-11-17: **E36 miss analysis.** (a) Plain hybrid search, original 570: 85 top-10 misses (semantic 56, metadata 16, basic 11); all expected docs indexed. Deep ranks (k=1000): vector leg never had the doc in its top 1000 for 42/85 (32 semantic: questions use different vocabulary, e.g. "low bit math safer" vs doc "kernel stability thresholds and precision annealing"); keyword leg had it in its top 10 for 13 and top 40 for 27 more, yet fusion left it outside the hybrid top 10. Points at the embedding model (D17 never compared) and at fusion weighting. (b) Answer path (E35, 10 doc-not-found): 5 of them plain search finds at rank 1-2; planner lost them: 2 wrong collections (Jira ticket and Slack excluded), 1 sort=newest pushed an older doc out, 2 rewritten query/merging. Script: scratchpad misses.py.
- 2026-11-28: Book doc Ch3: new 3.5 "RAG design patterns used": table mapping 10 common patterns (from a user-supplied explainer video) to the build: used = basic RAG, hybrid search, query rewriting (planner), reranking (optional), metadata filtering (ACL + date window + collections); partly = multi-query (up to 3 plan steps, no paraphrase variants), parent-child (table-step records read whole, search hits chunk only); not used = contextual compression, iterative RAG, GraphRAG. Points to 18.3 for whether to add the missing ones.
- 2026-12-17: Public-launch prep: MIT LICENSE, requirements.txt, README Setup + Data (dataset sources; all three upstream datasets are MIT: EnterpriseBench (ast-fri), EnterpriseRAG-Bench (DanswerAI), OrgForge (Aerie Security)). Git history rewritten to the GitHub no-reply email (backup bundle ../company-ai-backup-before-email-rewrite.bundle); force push pending user OK. Open: book hosting (crawlable, live) and dataset hosting.
- 2026-12-17: Launch: GitHub Pages site in `docs/` (Jekyll + just-the-docs remote theme, one page per chapter, 22 widgets rendered to static SVG with fixed light colours; build steps in scripts/book/README.md). Hugging Face dataset `sachin80d/enterprise-knowledge-assistant-data` (public): unified parquet 1.5 GB, company.db 3.9 GB (sqlite .backup snapshot), index 2.2 GB (current version only via build_ann.py --copy-from: 365,623 vectors + IVF-PQ; the live 8.9 GB store is mostly old versions). README links site, claude.ai doc and dataset.
