import sys, json, re, collections
import pyarrow.parquet as pq, pyarrow.compute as pc
from pypdf import PdfReader
R = sys.argv[1]
cfg = json.load(open(f"{R}/orgforge/supplemental/sim_config.json"))
print("sim_config keys:", list(cfg)[:30])
for k in ("company_name", "company", "industry", "org_chart", "departments", "leads"):
    if k in cfg: print(k, "=>", json.dumps(cfg[k])[:600])
og = pq.read_table(f"{R}/orgforge/corpus/corpus-00000.parquet", columns=["category", "doc_type", "body", "actors", "dept"]).to_pandas()
print("category None doc_types:", og[og.category.isna()].doc_type.value_counts().head(15).to_dict())
print("artifact doc_types:", og[og.category == "artifact"].doc_type.value_counts().to_dict())
print("--- orgforge slack sample:", og[og.doc_type == "slack"].body.iloc[3][:400])
r = PdfReader(f"{R}/enterprisebench/repo/Policy_Documents/Inazuma.co Leave Policy.pdf")
t = "\n".join(p.extract_text() for p in r.pages)
print(f"--- Leave policy: {len(r.pages)} pages, {len(t)} chars\n", t[:900])
erb = pq.read_table(f"{R}/enterpriserag-bench/data/documents/test.parquet", columns=["source_type", "content"])
g = pc.filter(erb["content"], pc.equal(erb["source_type"], "gmail")).to_pylist()
dom = collections.Counter(); people = collections.Counter()
for c in g[:20000]:
    for m in re.findall(r"([\w .'-]+?)\s*<([\w.+-]+@([\w.-]+))>", c[:600]):
        dom[m[2]] += 1
        if m[2] == "redwoodinference.com": people[m[1]] += 1
print("gmail domains:", dom.most_common(8))
print("redwood people (from 20k emails):", len(people), people.most_common(8))
