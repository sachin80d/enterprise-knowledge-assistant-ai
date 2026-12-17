# Enterprise Knowledge Assistant AI

A local knowledge assistant over three firms' documents and records (Redwood Inference, Apex Athletics, Inazuma.co).
It answers a question in four stages: **plan** (a model decides which tables and documents to use), **look up**
(SQL over query tables), **search** (hybrid vector + keyword search, access-checked) and **answer** (a grounded
answer with citations and verified yes/no checks). `INFO.md` is the design log: every decision (D#), evaluation
(E#) and known issue (K#).

**Read the book:** [Building an Enterprise RAG System: A Field Guide from One Real Build](https://sachin80d.github.io/enterprise-knowledge-assistant-ai/)
(19 chapters on the design, measurements and trade-offs of this build; also on
[claude.ai](https://claude.ai/artifact/12JPwVmvTBfjcJ7Wr5gCHk)).
**Ready-built data:** [sachin80d/enterprise-knowledge-assistant-data](https://huggingface.co/datasets/sachin80d/enterprise-knowledge-assistant-data)
on Hugging Face (merged corpus, SQLite store, vector index; about 7.6 GB).

## Code layout

The library follows a document's path through the system: ingest -> store -> index -> retrieve -> query.

```
company_ai/
├── core/          shared by every stage
│   ├── documents.py     the Document shape, make_doc(), content and ACL hashes
│   └── access.py        the access rule, as a LanceDB filter, an SQL filter and a Python re-check
├── ingest/        raw downloads -> Documents -> the store
│   ├── sources.py       walks the raw downloads, one record at a time
│   ├── normalize/       one normalizer per firm (apex, inazuma, redwood) + shared helpers
│   ├── seedplan.py      which documents go in the bulk seed vs the live feed
│   └── pipeline.py      Ingestor: one live event at a time (validate, land, normalize, apply)
├── storage/       the source of truth
│   ├── store.py         DocStore (SQLite): documents, bodies, chunk map, outbox, cursors
│   └── tables.py        t_tickets, t_deals, t_sales, t_clients, t_people, derived from documents
├── index/         documents -> searchable chunks
│   ├── chunking.py      structure-aware chunker (character spans, no copied text)
│   ├── embedding.py     Ollama embedder (+ a fake one for tests)
│   ├── vector_index.py  LanceDB table of vectors with copied ACL/filter columns
│   └── indexer.py       drains the outbox, reconciles, re-embeds only changed chunks
├── retrieval/
│   ├── retrieve.py      vector + FTS5 keyword search -> rank fusion -> ACL re-check -> text -> rerank
│   └── rerank.py        cross-encoder reranker for the top hits (CPU)
├── query/         question -> plan -> answer
│   ├── catalog.py       what the tables hold; allow-listed, parameterised SQL lookups
│   ├── collections.py   the document collections the planner can search
│   ├── llm.py           model backends: Ollama, headless Claude Code, OpenAI-compatible servers
│   ├── planner.py       route call + filter call, then code checks and repairs the plan
│   └── answer.py        runs the plan's steps, writes the answer, verifies yes/no checks
└── playground/    content for the web UI (home cards, query hints)

scripts/
├── ingest/        merge_datasets.py, seed.py, make_feed.py, replay_feed.py, build_tables.py, migrate_ids_v4.py
├── index/         indexer.py (index worker), search.py (search as a given user), build_ann.py (IVF-PQ index)
├── eval/          eval_plans.py (planner plans), eval_retrieval.py (search quality), make_paraphrases.py, bench_ann.py (exact vs IVF-PQ)
├── playground/    playground.py + playground_ui.html (web UI on 127.0.0.1:8790); README.md: start / stop / restart
└── explore/       one-off surveys of the raw data
tests/             pytest suite + the planner's held-out question set
data/              not in git: raw downloads, company.db, the LanceDB index (about 26 GB)
```

## Setup

```
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull llama3.2:3b      # embeddings + answer model
ollama pull qwen2.5:7b                                        # optional: a fully local planner
```

Hardware it was built on: 16 CPU cores, 30 GB RAM, a 4 GB-VRAM laptop GPU. The default planner, `claude:sonnet`,
runs through a locally installed [Claude Code](https://claude.com/claude-code); without it, pass
`--planner-model qwen2.5:7b` (or set `COMPANY_AI_PLANNER`).

## Data

Quickest start: download the built data into `data/`:

```
hf download sachin80d/enterprise-knowledge-assistant-data --repo-type dataset --local-dir data
```

To build it yourself instead: the corpus merges three public synthetic-enterprise datasets, all MIT-licensed. Download them into `data/raw/`:

| Folder | Dataset | Source |
|---|---|---|
| `data/raw/enterprisebench/repo` | EnterpriseBench (Inazuma.co) | `git clone https://github.com/ast-fri/EnterpriseBench data/raw/enterprisebench/repo` |
| `data/raw/enterpriserag-bench` + `data/raw/enterpriserag-bench-repo/repo` | EnterpriseRAG-Bench (Redwood Inference) | [onyx-dot-app/EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) on Hugging Face + `git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench` |
| `data/raw/orgforge` | OrgForge (Apex Athletics) | [aeriesec/orgforge](https://huggingface.co/datasets/aeriesec/orgforge) on Hugging Face |

Copyright for each dataset stays with its authors (ast-fri; DanswerAI, Inc.; Aerie Security) under their MIT licences.
The questions in `tests/` are derived from these datasets.

## Running

All commands run from the project root with the project's virtualenv; Python that reads `data/raw/` runs with `-I`.

```
.venv/bin/python -I -m pytest -q tests                      # tests
.venv/bin/python -I scripts/playground/playground.py data   # web UI, plans with claude:sonnet by default
.venv/bin/python -I scripts/playground/playground.py data --planner-model qwen2.5:7b   # fully local planner
# stop: Ctrl+C in its terminal, or pkill -f scripts/playground/playground.py (details: scripts/playground/README.md)
.venv/bin/python -I scripts/eval/eval_plans.py claude:sonnet --runs 2                    # score the planner
.venv/bin/python -I scripts/eval/eval_retrieval.py data --set paraphrased --reranker BAAI/bge-reranker-v2-m3-int8   # score search
.venv/bin/python -I scripts/index/build_ann.py data --index data/index_ann --copy-from data/index   # IVF-PQ on a copy (E34)
```

Building the data from scratch: `scripts/ingest/merge_datasets.py data` -> `seed.py data` -> `make_feed.py data`
-> `replay_feed.py data` -> `build_tables.py` -> `scripts/index/indexer.py data`.

Models: answers use `llama3.2:3b` and embeddings `nomic-embed-text` in Ollama; an optional reranker
(`--reranker BAAI/bge-reranker-v2-m3-int8`, CPU, files in `data/models/`) re-scores the top 10 search hits; off by default. The planner is a setting
(`COMPANY_AI_PLANNER` or `--planner-model`): an Ollama model, `claude:sonnet` (headless Claude Code on the
developer's own subscription, for development), or `openai:<model>@<url>` for any OpenAI-compatible server.

## License

MIT, see `LICENSE`.
