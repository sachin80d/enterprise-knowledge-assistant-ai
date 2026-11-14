"""Try questions yourself: a written answer from the local LLM (or search only), per-stage timing, hints.
Web UI: home cards (N36: suggested questions, recent, mentions, today, this week), chat view with steps and
citations, side panel that opens a source document (access re-checked). Page: scripts/playground/playground_ui.html.

Web UI (default):  .venv/bin/python -I scripts/playground/playground.py data            -> http://127.0.0.1:8790
Console:           .venv/bin/python -I scripts/playground/playground.py data --console
Start / stop / restart: scripts/playground/README.md

Local only: the web server binds 127.0.0.1. Needs Ollama running (nomic-embed-text + llama3.2:3b).
Vector search uses the IVF-PQ index when one exists (D50), else exact. Optional cross-encoder rerank of the top 10 hits (D49): --reranker BAAI/bge-reranker-v2-m3-int8 (off by default: ~5-14 s on this CPU).
"""
import argparse
import datetime as dt
import html
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from company_ai.query.answer import PLANNER_MODEL, Answerer, OllamaChat, label, make_chat  # noqa: E402
from company_ai.index.chunking import CHUNKER_VERSION  # noqa: E402
from company_ai.index.embedding import OllamaEmbedder  # noqa: E402
from company_ai.playground.home import home, open_doc  # noqa: E402
from company_ai.playground.query_hints import HINTS, LIMITS, PRESET_USERS  # noqa: E402
from company_ai.retrieval.rerank import DEFAULT_DEPTH, DEFAULT_MODEL, make_reranker  # noqa: E402
from company_ai.retrieval.retrieve import Retriever  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402
from company_ai.index.vector_index import VectorIndex  # noqa: E402

STAGES = [("plan_ms", "plan (LLM)"), ("lookup_ms", "table lookups (SQL)"), ("embed_ms", "query embedding"),
          ("vector_ms", "vector search (exact)"), ("keyword_ms", "keyword search (FTS5)"),
          ("fuse_acl_text_ms", "fusion + ACL re-check + text"), ("rerank_ms", "rerank (cross-encoder, CPU)"),
          ("answer_ms", "write answer (LLM)"),
          ("checks_ms", "yes/no checks (LLM)")]


def build(data, reranker="off", rerank_depth=DEFAULT_DEPTH):
    store = DocStore(f"{data}/company.db")
    emb = OllamaEmbedder()
    vi = VectorIndex(f"{data}/index", emb.name, emb.dims, CHUNKER_VERSION)
    return Retriever(store, vi, emb, reranker=make_reranker(reranker), rerank_depth=rerank_depth), vi.count()


def run(rt, answerer, q, user, k, mode="answer", ref_date=None, plan=None):
    t, t0 = {}, time.perf_counter()
    if mode == "plan":  # review step: the plan only, nothing runs
        out = {"plan": answerer.plan(q, ref_date)}
        t["plan_ms"] = (time.perf_counter() - t0) * 1000
    elif mode == "answer":
        out = answerer.ask(q, user, k=k, ref_date=ref_date, timings=t, plan=plan)
    else:
        out = {"hits": rt.search(q, user, k=k, timings=t), "answer": None, "checks": [], "plan": None}
    t["total_ms"] = (time.perf_counter() - t0) * 1000
    out["timings"] = {key: round(v, 1) for key, v in t.items()}
    return out


def warm(rt, llm):
    t0 = time.perf_counter()
    rt.embedder.embed_query("warm up")
    if rt.reranker:
        rt.reranker.score("warm up", ["warm up"])  # loads the cross-encoder
    llm.chat("Reply with OK.", "OK?")  # loads the answer model into memory
    return (time.perf_counter() - t0) * 1000


VERDICT = {"yes": "Yes", "no": "No", "not_stated": "Not stated in the documents"}


def describe_step(st):
    if st["action"] == "table":
        sp = st["spec"]
        f = " and ".join(f"{x['column']} {x['op']} {x['value']}" for x in sp["filters"])
        return (f"TABLE {sp['aggregate']}{'(' + sp['metric'] + ')' if sp.get('metric') and sp['aggregate'] != 'list' else ''} "
                f"{sp['table']}" + (f" where {f}" if f else "") + (f" per {sp['group_by']}" if sp.get("group_by") else "")
                + (f", {sp['order']}, limit {sp['limit']}" if sp["aggregate"] == "list" else ""))
    return (f"DOCUMENTS \"{st['query']}\" in {', '.join(st['collections']) or 'all collections'}"
            f" · firm {st['division']} · window {st['time_window']} · sort {st['sort']}"
            + (f" · + results of step {st['use_results_of']}" if st["use_results_of"] else ""))


# ---------------------------------------------------------------- console

def print_hints():
    print("\nWhat you can ask:")
    for h in HINTS:
        print(f"  * {h['kind']}: {h['why']}")
        for e in h["examples"]:
            print(f"      e.g. {e}")
    print("Limits:")
    for x in LIMITS:
        print(f"  - {x}")
    print("Commands: :hints  :as <email>  :users  :k <n>  :mode answer|search  :date YYYY-MM-DD  :full <n>  :quit\n")


def console(rt, answerer, nvec):
    user, k, mode, ref, last = PRESET_USERS[0][0], 8, "answer", dt.date.today().isoformat(), []
    print(f"Company AI playground: {nvec:,} vectors. As {user}, k={k}, mode={mode}, reference date {ref}.")
    print_hints()
    while True:
        try:
            line = input(f"[{user.split('@')[0]} {mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        if cmd in (":q", ":quit", ":exit"):
            return
        if cmd == ":hints":
            print_hints()
        elif cmd == ":users":
            for e, d in PRESET_USERS:
                print(f"  {e:40} {d}")
        elif cmd == ":as":
            user = arg.strip()
        elif cmd == ":k":
            k = max(1, int(arg))
        elif cmd == ":mode" and arg.strip() in ("answer", "search"):
            mode = arg.strip()
        elif cmd == ":date":
            ref = dt.date.fromisoformat(arg.strip()).isoformat()
        elif cmd == ":full":
            i = int(arg) - 1
            if 0 <= i < len(last):
                print(last[i]["text"])
        elif cmd.startswith(":"):
            print("  unknown command; :hints lists them")
        else:
            try:
                out = run(rt, answerer, line, user, k, mode, ref)
            except LookupError as e:
                print(f"  {e}")
                continue
            last, t, plan = out["hits"], out["timings"], out["plan"]
            if plan:
                print(f"  plan ({plan['by']}): {plan['goal']}")
                for i, (st, r) in enumerate(zip(plan["steps"], plan.get("ran", [])), 1):
                    print(f"   {i}. {describe_step(st)}  -> " + (f"{r['rows']} rows [{r['label']}]" if st["action"] == "table"
                                                                  else f"{r['hits']} passages") + f"   ({st['why']})")
                for n in plan["notes"]:
                    print(f"      code check: {n}")
                for L in out.get("lookups") or []:
                    for r in (L.get("rows") or [])[:10]:
                        print(f"    {L['label']}: " + ", ".join(f"{c}={v}" for c, v in r.items() if c != "doc_id" and v not in (None, ""))[:160])
                for line in out.get("records") or []:
                    print(f"\nFROM THE RECORDS: {line}")
                print(f"\nANSWER: {out['answer'] or ('(see records)' if out.get('records') else '(only yes/no questions)')}")
                for c in out["checks"]:
                    print(f"  {c['question']}  ->  {VERDICT[c['verdict']]}"
                          + (f"   [{c['passage']}] \"{c['quote'][:140]}\"" if c["verdict"] != "not_stated" else "")
                          + (f"   (model said {c['rejected']}; rejected: {c['reason']})" if c.get("rejected") else ""))
                print("\nSources:")
            for i, h in enumerate(last, 1):
                print(f"[{i}] {h['division']}/{h['source_type']} {h['date'] or ''}  {h['title'][:90]}"
                      f"   via {'+'.join(h['via'])}")
                if not plan:
                    print("    " + h["text"][:240].replace("\n", " ") + ("…" if len(h["text"]) > 240 else ""))
            if not last:
                print("  no readable results")
            print("  time: " + "  ".join(f"{label} {t[key]:.0f} ms" for key, label in STAGES if key in t)
                  + f"  | total {t['total_ms']:.0f} ms\n")


# ---------------------------------------------------------------- web UI

UI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "playground_ui.html")


def render_page(nvec, model):
    js = lambda v: json.dumps(v).replace("</", "<\\/")  # noqa: E731  (safe inside <script>)
    page = open(UI_FILE, encoding="utf-8").read()
    return (page.replace("__USERS__", js(PRESET_USERS)).replace("__HINTS__", js(HINTS))
            .replace("__LIMITS__", js(LIMITS)).replace("__STAGES__", js(STAGES))
            .replace("__TODAY__", dt.date.today().isoformat()).replace("__MODEL__", html.escape(model))
            .replace("__NVEC__", f"{nvec:,}"))


def web(rt, answerer, nvec, port):
    warm_ms = warm(rt, answerer.llm)
    store = rt.store

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, body):
            self._send(200, json.dumps(body).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                # re-read per load, so UI edits show on refresh
                return self._send(200, render_page(nvec, f"plans {label(answerer.planner)} · answers {answerer.llm.model}").encode(),
                                  "text/html; charset=utf-8")
            try:
                if url.path == "/api/home":
                    ref = dt.date.fromisoformat(qs.get("ref") or dt.date.today().isoformat()).isoformat()
                    return self._json(home(store, qs.get("user", ""), ref))
                if url.path == "/api/doc":
                    d = open_doc(store, qs.get("user", ""), qs.get("id", ""))
                    return self._json(d or {"error": "This document does not exist or you do not have access to it."})
            except (LookupError, ValueError) as e:
                return self._json({"error": str(e)})
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                ref = dt.date.fromisoformat(req.get("ref_date") or dt.date.today().isoformat()).isoformat()
                mode = req.get("mode") if req.get("mode") in ("search", "plan") else "answer"
                plan = req.get("plan") if isinstance(req.get("plan"), dict) else None
                body = run(rt, answerer, str(req.get("q", ""))[:2000], str(req.get("user", "")),
                           max(1, min(int(req.get("k", 8)), 20)), mode, ref, plan)
                print(f"{body['timings']['total_ms']:7.0f} ms  {mode:6} as {req.get('user')}: {req.get('q')!r}",
                      flush=True)
            except (LookupError, ValueError) as e:
                body = {"error": str(e)}
            except OSError as e:  # Ollama down / timeout
                body = {"error": f"model server unavailable: {e}"}
            self._send(200, json.dumps(body).encode(), "application/json")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", port), H)  # single-threaded: one SQLite connection, one question at a time
    print(f"Playground on http://127.0.0.1:{port}  ({nvec:,} vectors, plans by {label(answerer.planner)}, answers by {answerer.llm.model}; "
          f"warm-up {warm_ms:.0f} ms). Ctrl+C to stop.",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--console", action="store_true")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--model", default=None, help="Ollama model for answers (default llama3.2:3b or $COMPANY_AI_LLM)")
    ap.add_argument("--planner-model", default=None, help="planner backend: an Ollama model, ollama:<m>, claude:<sonnet|opus>, openai:<m>@<url> (default claude:sonnet or $COMPANY_AI_PLANNER)")
    ap.add_argument("--reranker", default=os.environ.get("COMPANY_AI_RERANKER", "off"),
                    help=f"cross-encoder for the top hits, e.g. {DEFAULT_MODEL} (default off, or $COMPANY_AI_RERANKER)")
    ap.add_argument("--rerank-depth", type=int, default=DEFAULT_DEPTH, help="how many fused hits the reranker re-scores")
    a = ap.parse_args()
    rt, nvec = build(os.path.abspath(a.data), a.reranker, a.rerank_depth)
    answerer = Answerer(rt, OllamaChat(model=a.model) if a.model else OllamaChat(),
                        planner=make_chat(a.planner_model or PLANNER_MODEL))
    if a.console:
        print(f"warm-up (models): {warm(rt, answerer.llm):.0f} ms")
        console(rt, answerer, nvec)
    else:
        web(rt, answerer, nvec, a.port)
