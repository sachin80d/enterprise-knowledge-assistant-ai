import sys, json, os
import pyarrow.parquet as pq
R = sys.argv[1]
def trunc(v, n=160):
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s[:n] + ('…' if len(s) > n else '')
def show_json(path):
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict):
        print(f"== {path}: dict keys={list(d)[:10]}")
        k = next(iter(d)); d = d[k] if isinstance(d[k], list) else [d]
    print(f"== {os.path.relpath(path, R)}: {len(d)} records")
    if d and isinstance(d[0], dict):
        for k, v in d[0].items(): print(f"   {k}: {trunc(v)}")
eb = f"{R}/enterprisebench/repo"
for p in ["Human_Resource_Management/Employees/employees.json", "IT_Service_Management", "Enterprise_mail_system/emails.json",
          "Collaboration_tools/conversations.json", "Enterprise Social Platform/posts.json", "Inazuma_Overflow/overflow.json",
          "Workspace/GitHub/GitHub.json", "Business_and_Management/clients.json"]:
    full = f"{eb}/{p}"
    if os.path.isdir(full):
        full = os.path.join(full, os.listdir(full)[0])
    try: show_json(full)
    except Exception as e: print("ERR", p, e)
print("== employees dir:", os.listdir(f"{eb}/Human_Resource_Management/Employees"))
for p in [f"{R}/enterpriserag-bench/data/documents/test.parquet", f"{R}/enterpriserag-bench/data/questions/test.parquet",
          f"{R}/orgforge/corpus/corpus-00000.parquet"]:
    f = pq.ParquetFile(p)
    print(f"== {os.path.relpath(p, R)}: {f.metadata.num_rows} rows")
    t = f.read_row_group(0).slice(0, 1).to_pylist()[0]
    for k, v in t.items(): print(f"   {k}: {trunc(v)}")
