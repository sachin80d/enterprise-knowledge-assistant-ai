import sys, json, collections
import pyarrow.parquet as pq, pyarrow.compute as pc
R = sys.argv[1]
erb = pq.read_table(f"{R}/enterpriserag-bench/data/documents/test.parquet", columns=["source_type", "content"])
print("ERB columns:", pq.ParquetFile(f"{R}/enterpriserag-bench/data/documents/test.parquet").schema_arrow.names)
print("ERB source_type:", pc.value_counts(erb["source_type"]).to_pylist())
lens = pc.utf8_length(erb["content"])
print("ERB content chars: total", pc.sum(lens).as_py(), "mean", round(pc.mean(lens).as_py()))
for st in ["slack", "gmail", "google_drive"]:
    m = pc.equal(erb["source_type"], st)
    print(f"--- {st} sample:\n", pc.filter(erb["content"], m)[0].as_py()[:500])
og = pq.read_table(f"{R}/orgforge/corpus/corpus-00000.parquet")
print("OrgForge columns:", og.schema.names)
for c in ["category", "doc_type", "dept"]:
    print(f"OrgForge {c}:", sorted(pc.value_counts(og[c]).to_pylist(), key=lambda x: -x["counts"])[:25])
emps = json.load(open(f"{R}/enterprisebench/repo/Human_Resource_Management/Employees/employees.json"))
print("EB departments:", collections.Counter(e["category"] for e in emps).most_common())
print("EB no-manager:", [(e["emp_id"], e["Name"], e["Level"], e["category"]) for e in emps if not e["reports_to"]][:15])
