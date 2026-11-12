"""Batch build of the seed snapshot: raw downloads -> data/unified/*.parquet

Inazuma Group
  ├── Inazuma.co          (parent / Corporate + HR)  <- EnterpriseBench (GitHub repo)
  ├── Redwood Inference   (AI division)              <- EnterpriseRAG-Bench (GitHub repo, original JSON sources)
  └── Apex Athletics      (Engineering org)          <- OrgForge (Hugging Face)

All per-document rules live in company_ai.ingest.normalize (shared with the live ingestion feed);
this script only walks the raw files and writes Parquet. See INFO.md for the schema.

Outputs (MERGE_OUT, default data/unified/):
  documents.parquet   one row per document, with access-control fields
  employees.parquet   group-wide directory (no sensitive fields)
  hr_records.parquet  salary / leave / performance (sensitive; for the HR tool, not RAG)
  questions.parquet   combined eval questions

Usage: python -I scripts/ingest/merge_datasets.py <data_dir>      (run from the project root)
"""
import collections
import json
import os
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # project root (we run with -I)
from company_ai.core.documents import DOC_COLS, LIST_COLS  # noqa: E402
from company_ai.ingest.normalize import Context, normalize  # noqa: E402
from company_ai.ingest.normalize.apex import DEPT_MAP, INTERNAL_TYPES, apex_email, row_dept  # noqa: E402
from company_ai.ingest.normalize.common import json_list, norm_date  # noqa: E402
from company_ai.ingest.sources import all_records, apex_rows  # noqa: E402

DATA = os.path.abspath(sys.argv[1])
RAW = f"{DATA}/raw"
OUT = os.environ.get("MERGE_OUT") or f"{DATA}/unified"
LIMIT = int(os.environ.get("MERGE_LIMIT", 0))  # >0: only this many files per Redwood source (smoke test)
os.makedirs(OUT, exist_ok=True)

DOC_SCHEMA = pa.schema([(c, pa.list_(pa.string()) if c in LIST_COLS else pa.string()) for c in DOC_COLS])
GROUP_CEO = "emp_0000"


class DocSink(list):
    """Streams documents to parquet in batches so 2.5 GB of text never sits in RAM at once."""

    def __init__(self, path, batch=20000):
        super().__init__()
        self.writer = pq.ParquetWriter(path, DOC_SCHEMA, compression="zstd")
        self.batch, self.seen = batch, set()
        self.stats = collections.Counter()
        self.dropped = collections.Counter()
        self.chars = 0

    def append(self, d):
        if not (d["text"] or "").strip():
            self.dropped[(d["division"], "empty_text")] += 1
            return
        if d["doc_id"] in self.seen:
            self.dropped[(d["division"], "duplicate_id")] += 1
            return
        self.seen.add(d["doc_id"])
        self.stats[(d["division"], d["visibility"])] += 1
        self.chars += len(d["text"])
        super().append(d)
        if len(self) >= self.batch:
            self.flush()

    def flush(self):
        if self:
            self.writer.write_table(pa.Table.from_pylist(list(self), schema=DOC_SCHEMA))
            self.clear()

    def close(self):
        self.flush()
        self.writer.close()


ctx = Context(RAW)
docs = DocSink(f"{OUT}/documents.parquet")
failed, skipped = [], collections.Counter()
for division, source, payload in all_records(ctx, redwood_limit=LIMIT):
    try:
        d = normalize(ctx, division, source, payload)
    except Exception as e:  # noqa: BLE001 - record and keep going; reported below
        failed.append((division, source, payload.get("path") or payload.get("index"), repr(e)))
        continue
    if d is None:
        skipped[(division, source)] += 1
        continue
    docs.append(d)
docs.close()

# ================================================================ people
employees, hr_records = [], []
emps = json.load(open(f"{ctx.eb_root}/Human_Resource_Management/Employees/employees.json"))
for e in emps:
    employees.append({
        "emp_id": e["emp_id"], "name": e["Name"], "email": e["email"], "division": "inazuma",
        "department": e["category"], "title": None, "level": e["Level"],
        "reports_to": e["reports_to"] or GROUP_CEO,  # dept heads report to the synthetic group CEO
        "is_active": e["DOL"] == "Present", "source": "enterprisebench",
    })
    hr_records.append({
        "emp_id": e["emp_id"], "salary": e["Salary"], "date_of_joining": norm_date(e["DOJ"]),
        "date_of_leaving": None if e["DOL"] == "Present" else norm_date(e["DOL"]),
        "performance_rating": e["Performance Rating"], "age": e["Age"], "gender": e["Gender"],
        "marital_status": e["Marital Status"],
        **{k.lower().replace(" ", "_"): e[k] for k in e if "Leave" in k},
    })
employees.append({"emp_id": GROUP_CEO, "name": "Group CEO", "email": "ceo@inazuma.com", "division": "inazuma",
                  "department": "Management", "title": "Group Chief Executive Officer", "level": "CEO",
                  "reports_to": None, "is_active": True, "source": "synthetic"})

rw_people = [(dept, p) for dept, people in ctx.rw_directory.items() for p in people]
rw_id_by_name = {p["name"]: f"rw_{i:04d}" for i, (_, p) in enumerate(rw_people, start=1)}
for dept, p in rw_people:
    employees.append({"emp_id": rw_id_by_name[p["name"]], "name": p["name"], "email": p["email"].lower(),
                      "division": "redwood", "department": dept, "title": p.get("title"), "level": None,
                      "reports_to": rw_id_by_name.get(p.get("manager")) or GROUP_CEO, "is_active": True,
                      "source": "enterpriserag-bench:employee_directory"})

# Apex: `actors` mixes staff with vendors, customers and bots. Staff = anyone in internal-only activities, plus leavers.
person_dept = collections.defaultdict(collections.Counter)
staff = set()
for r in apex_rows(ctx):
    dept, _ = row_dept(r)
    actors = json_list(r.get("actors"))
    for a in actors:
        if dept:
            person_dept[a][dept] += 1
    if r.get("doc_type") in INTERNAL_TYPES:
        staff.update(actors)
snap = json.load(open(f"{ctx.orgforge}/supplemental/simulation_snapshot.json"))
departed = {e["name"]: DEPT_MAP.get(e.get("dept"), e.get("dept")) for e in snap.get("departed_employees", [])}
for name in sorted(staff | set(departed)):
    dept = person_dept[name].most_common(1)[0][0] if person_dept[name] else departed.get(name)
    employees.append({"emp_id": f"apex:{name}", "name": name, "email": apex_email(name), "division": "apex",
                      "department": dept, "title": None, "level": None, "reports_to": GROUP_CEO,
                      "is_active": name not in departed, "source": "orgforge"})
pd.DataFrame(employees).to_parquet(f"{OUT}/employees.parquet", index=False)
pd.DataFrame(hr_records).to_parquet(f"{OUT}/hr_records.parquet", index=False)

# ================================================================ eval questions
q1 = pd.read_parquet(f"{RAW}/enterpriserag-bench/data/questions/test.parquet")
q1 = pd.DataFrame({"question_id": "redwood-" + q1.question_id, "division": "redwood", "dataset": "enterpriserag-bench",
                   "question_type": q1.question_type, "question": q1.question, "gold_answer": q1.gold_answer,
                   "expected_doc_ids": q1.expected_doc_ids.map(list), "raw": q1.to_dict("records")})
qx = pd.read_json(f"{ctx.rw_root}/../extra_questions.jsonl", lines=True)  # 100 'metadata' questions, GitHub repo only
qx = pd.DataFrame({"question_id": "redwood-extra-" + qx.question_id, "division": "redwood",
                   "dataset": "enterpriserag-bench", "question_type": qx.question_type, "question": qx.question,
                   "gold_answer": qx.gold_answer, "expected_doc_ids": qx.expected_doc_ids.map(list),
                   "raw": qx.to_dict("records")})
q1 = pd.concat([q1, qx], ignore_index=True)
q2 = pd.read_json(f"{RAW}/orgforge/questions/eval_questions.jsonl", lines=True)
q2 = pd.DataFrame({"question_id": "apex-" + q2.question_id, "division": "apex", "dataset": "orgforge",
                   "question_type": q2.question_type, "question": q2.question_text,
                   "gold_answer": q2.ground_truth.map(lambda g: json.dumps(g, default=str)),
                   "expected_doc_ids": [[] for _ in range(len(q2))], "raw": q2.to_dict("records")})
q = pd.concat([q1, q2], ignore_index=True)
q["raw"] = q.raw.map(lambda r: json.dumps(r, default=str))
q.to_parquet(f"{OUT}/questions.parquet", index=False)

# ================================================================ summary
missing = {i for ids in q1.expected_doc_ids for i in ids} - docs.seen
print("== documents by division x visibility")
print(pd.Series(docs.stats).unstack(fill_value=0))
print(f"documents: {len(docs.seen):,}  text chars: {docs.chars:,}")
print(f"dropped: {dict(docs.dropped)}")
print(f"not documents (skipped): {sum(skipped.values()):,}  {dict(skipped) if len(skipped) < 8 else ''}")
print(f"failed: {len(failed)}")
for f in failed[:10]:
    print(f"   ! {f}")
print(f"employees: {len(employees):,}  hr_records: {len(hr_records):,}  questions: {len(q)}")
print(f"eval expected_doc_ids missing from corpus: {len(missing)}")
