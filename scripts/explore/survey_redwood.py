import sys, os, json, random, collections
root = sys.argv[1]
random.seed(0)
for src in sorted(os.listdir(root)):
    files = []
    for dp, _, fs in os.walk(f"{root}/{src}"):
        files += [os.path.join(dp, f) for f in fs if f.endswith(".json")]
    keys = collections.Counter(); ex = {}
    for f in random.sample(files, min(300, len(files))):
        try: d = json.load(open(f))
        except Exception as e: keys["<ERR>"] += 1; continue
        for k, v in d.items():
            keys[k] += 1
            if k not in ex and v not in (None, "", [], {}): ex[k] = str(v)[:70].replace("\n", " ")
    print(f"=== {src}: {len(files):,} files")
    for k, c in keys.most_common():
        if k not in ("content", "text", "body", "title_field_name", "content_field_names"):
            print(f"   {k:28} {c:>3}  e.g. {ex.get(k, '')}")
