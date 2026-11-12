import sys, os, json, collections
root = sys.argv[1]
FIELDS = {"confluence": ["space", "confidentiality", "owner_team", "status"],
          "google_drive": ["drive_area", "team", "status", "doc_type"],
          "gmail": ["thread_type", "region"], "slack": ["channel"],
          "jira": ["project", "issue_type"], "linear": ["team"], "hubspot": ["stage"],
          "fireflies": ["call_type"], "github": ["repo", "state"]}
C = collections.defaultdict(collections.Counter); errs = collections.Counter(); nofield = collections.Counter()
for src, fields in FIELDS.items():
    for dp, _, fs in os.walk(f"{root}/{src}"):
        for f in fs:
            if not f.endswith(".json"): continue
            try: d = json.load(open(os.path.join(dp, f)))
            except Exception: errs[src] += 1; continue
            if not isinstance(d, dict) or "dataset_doc_uuid" not in d: nofield[src] += 1; continue
            for k in fields: C[(src, k)][str(d.get(k))] += 1
print("parse errors:", dict(errs), "| files without doc uuid:", dict(nofield))
for (src, k), c in C.items():
    items = c.most_common(40)
    print(f"\n{src}.{k} ({len(c)} values):", ", ".join(f"{v}={n}" for v, n in items))
