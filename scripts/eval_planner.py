"""E23: planner on held-out cases (tests/planner_cases.json). Scores route, table, aggregate, group_by and
that the expected filter columns are present; runs each spec to confirm it executes and returns rows.
    python -I scripts/eval_planner.py <db> [user_email]"""
import json, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
from company_ai.access import user_from_email
from company_ai.answer import OllamaChat
from company_ai.catalog import run_lookup
from company_ai.planner import plan_lookup
from company_ai.store import DocStore

st = DocStore(sys.argv[1]); llm = OllamaChat()
user = user_from_email(st, sys.argv[2] if len(sys.argv) > 2 else "ceo@inazuma.com")
cases = json.load(open("tests/planner_cases.json"))
tot = {"route": 0, "table": 0, "agg": 0, "group": 0, "cols": 0, "rows": 0, "full": 0}
n_tab = 0; lat = []
for c in cases:
    t = time.perf_counter(); p = plan_lookup(llm, st, c["q"]); lat.append((time.perf_counter() - t) * 1000)
    want = c["table"] is not None
    ok = {"route": p["needs_table"] == want}
    msg = ""
    if want:
        n_tab += 1
        s = p["spec"] or {}
        fcols = {f["column"] for f in s.get("filters") or []}
        ok["table"] = s.get("table") == c["table"]
        ok["agg"] = s.get("aggregate") == c["agg"] or (c["agg"] == "list" and s.get("aggregate") == "list")
        ok["group"] = (s.get("group_by") or None) == c.get("group")
        ok["cols"] = set(c.get("cols", [])) <= fcols
        r = run_lookup(st, user, s) if s else {"error": "no spec"}
        ok["rows"] = bool(r.get("rows")) and not r.get("error") and r["rows"] != [{"value": None}] and r["rows"] != [{"value": 0}]
        msg = f"\n      spec={json.dumps(s)}\n      notes={p['notes']} -> {r.get('error') or str(r['rows'][:2])[:160]}"
    full = all(ok.values())
    for k, v in ok.items():
        tot[k] += v
    tot["full"] += full
    print(f"{'OK' if full else 'XX'} {lat[-1]:5.0f}ms {c['q']}  {'' if full else [k for k, v in ok.items() if not v]}{msg if not full else ''}", flush=True)
n = len(cases)
print(f"\nroute {tot['route']}/{n}   on the {n_tab} table questions: table {tot['table']}  aggregate {tot['agg']}  "
      f"group_by {tot['group']}  filter columns {tot['cols']}  returns rows {tot['rows']}   fully right {tot['full']}/{n}"
      f"   median {sorted(lat)[len(lat)//2]:.0f} ms")
