# Book site build

The book is written in a claude.ai document; `docs/` is its published copy (GitHub Pages, Jekyll + just-the-docs).

To refresh `docs/` after the document changes:

1. Export the document as Markdown (docs export) and save it as `book.md`; diagrams come out as
   `*Diagram: ...*` / `*Chart: ...*` placeholders.
2. Save each embedded widget's code, in document order, to `widgets.json` (`[{"n", "caption", "code"}]`).
3. `node scripts/book/render_widgets.cjs widgets.json figs` renders each widget to `figs/fig-NN.svg`
   (needs esbuild, react and react-dom; set their paths at the top of the script). Colours are CSS variables in the
   widgets; replace each `var(--cds-...)` with a fixed colour before publishing.
4. `python3 scripts/book/build_site.py book.md figs docs` splits the book into one page per chapter and swaps the
   placeholders for the figures.
