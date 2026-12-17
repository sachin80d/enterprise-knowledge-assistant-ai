"""Split the exported book into GitHub Pages (Jekyll, just-the-docs) chapter pages and swap the
'*Diagram: ...*' / '*Chart: ...*' placeholders for the rendered SVGs, in document order.
usage: python3 build_site.py book.md figs_dir out_docs_dir"""
import re, sys, os, shutil, json
src, figs, out = sys.argv[1:4]
md = open(src).read().replace("&#32;", " ")
lines = md.split("\n")
# placeholders -> images (document order)
fig_files = sorted(f for f in os.listdir(figs) if f.endswith(".svg"))
ph = re.compile(r"^\*(Diagram|Chart): (.*)\*\s*$")
k = 0
for i, l in enumerate(lines):
    m = ph.match(l)
    if m:
        title = re.sub(r"\s*\([^()]*\)\s*$", "", m.group(2)).strip()
        lines[i] = f"![{title}](assets/{fig_files[k]})" if k < len(fig_files) else l
        k += 1
print("placeholders", k, "figures", len(fig_files))
# split on top-level '# ' headings outside code fences
pages, cur, fence = [], [], False
for l in lines:
    if l.startswith("```"):
        fence = not fence
    if not fence and l.startswith("# ") and cur:
        pages.append(cur); cur = []
    cur.append(l)
pages.append(cur)
os.makedirs(f"{out}/assets", exist_ok=True)
for f in fig_files:
    shutil.copy(f"{figs}/{f}", f"{out}/assets/{f}")
title_page = pages[0]
book_title = title_page[0][2:].strip()
nav = []
for n, p in enumerate(pages):
    h = p[0][2:].strip()
    if n == 0:
        name, fn, body = "Preface", "index.md", p[1:]
        body = [f"# {book_title}", ""] + body
    else:
        m = re.match(r"Chapter (\d+)\. (.*)", h)
        num, name = int(m.group(1)), m.group(2)
        fn, body = f"chapter-{num:02d}.md", p
        name = f"{num}. {name}"
    front = ["---", f"title: \"{name}\"", f"nav_order: {n + 1}", "---", ""]
    open(f"{out}/{fn}", "w").write("\n".join(front + body).rstrip() + "\n")
    nav.append((name, fn))
print(json.dumps(nav))
