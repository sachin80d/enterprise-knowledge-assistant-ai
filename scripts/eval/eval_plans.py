"""E24 held-out plan test: the full planner (make_plan) on tests/plan_cases.json, scored against the plan a careful
human would make. Plans only; table steps are also executed to confirm they return rows. No answer step.

    python -I scripts/eval/eval_plans.py [planner spec, default $COMPANY_AI_PLANNER / claude:sonnet] [--runs 2] [--workers 4]

Per case: same number of steps, and per step in order
  table      table, aggregate, group_by, every expected filter column present, newest-first when asked, rows > 0
  documents  at least one acceptable collection (or any), division / time window / newest sort / use_results_of
             when the case states them
  plus the number of yes/no sub-questions when the case states it.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
from company_ai.core.access import user_from_email  # noqa: E402
from company_ai.query.answer import PLANNER_MODEL  # noqa: E402
from company_ai.query.catalog import run_lookup  # noqa: E402
from company_ai.query.llm import label, make_chat  # noqa: E402
from company_ai.query.planner import make_plan  # noqa: E402
from company_ai.storage.store import DocStore  # noqa: E402

REF_DATE = "2026-11-11"


def check(case, plan, store, user):
    bad = []
    want, got = case["steps"], plan["steps"]
    if len(got) != len(want):
        bad.append(f"{len(got)} steps, want {len(want)}")
    for i, (w, g) in enumerate(zip(want, got), 1):
        if g["action"] != w["action"]:
            bad.append(f"step {i}: {g['action']}, want {w['action']}")
            continue
        if w["action"] == "table":
            s = g["spec"]
            if s["table"] != w["table"]:
                bad.append(f"step {i}: table {s['table']}, want {w['table']}")
                continue
            if s.get("aggregate") != w["agg"]:
                bad.append(f"step {i}: {s.get('aggregate')}, want {w['agg']}")
            if (s.get("group_by") or None) != w.get("group"):
                bad.append(f"step {i}: group_by {s.get('group_by')}, want {w.get('group')}")
            cols = {f["column"] for f in s.get("filters") or []}
            miss = [c for c in w.get("cols", []) if c not in cols]
            if miss:
                bad.append(f"step {i}: no filter on {miss}")
            if w.get("order_desc") and s.get("order") != "desc":
                bad.append(f"step {i}: not newest/highest first")
            r = run_lookup(store, user, s)
            rows = r.get("rows") or []
            if r.get("error") or not rows or rows in ([{"value": None}], [{"value": 0}]):
                bad.append(f"step {i}: no rows ({r.get('error') or 'empty'})")
        else:
            if w.get("colls") and not set(w["colls"]) & set(g.get("collections") or []):
                bad.append(f"step {i}: collections {g.get('collections')}, want one of {w['colls']}")
            if w.get("division") and g.get("division") != w["division"]:
                bad.append(f"step {i}: division {g.get('division')}, want {w['division']}")
            if g.get("time_window", "none") != w.get("window", "none"):
                bad.append(f"step {i}: window {g.get('time_window')}, want {w.get('window', 'none')}")
            if w.get("newest") and g.get("sort") != "newest":
                bad.append(f"step {i}: sort {g.get('sort')}, want newest")
            if w.get("uses") and g.get("use_results_of") != w["uses"]:
                bad.append(f"step {i}: use_results_of {g.get('use_results_of')}, want {w['uses']}")
    if "yes_no" in case and len(plan.get("yes_no") or []) != case["yes_no"]:
        bad.append(f"{len(plan.get('yes_no') or [])} yes/no, want {case['yes_no']}")
    return bad


def short(plan):
    out = []
    for st in plan["steps"]:
        if st["action"] == "table":
            s = st["spec"]
            f = "; ".join(f"{x['column']} {x['op']} {x['value']}" + (f" |{x['or_group']}" if x.get("or_group") else "")
                          for x in s["filters"])
            out.append(f"TABLE {s['table']} [{f}] {s['aggregate']}{' by ' + s['group_by'] if s.get('group_by') else ''} "
                       f"{s.get('order')} {s.get('limit')}")
        else:
            out.append(f"DOCS {st['collections']} div={st['division']} win={st['time_window']} sort={st['sort']} "
                       f"uses={st['use_results_of']} q={st['query']!r}")
    return " -> ".join(out) + (f"  yes/no={plan['yes_no']}" if plan.get("yes_no") else "") + \
        (f"  notes={plan['notes']}" if plan.get("notes") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("planner", nargs="?", default=PLANNER_MODEL)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--db", default="data/company.db")
    a = ap.parse_args()
    store = DocStore(a.db)
    user = user_from_email(store, "ceo@inazuma.com")
    cases = json.load(open("tests/plan_cases.json"))["cases"]

    local = threading.local()  # SQLite connections are per thread

    def one(case):
        if not hasattr(local, "store"):
            local.store = DocStore(a.db)
        llm = make_chat(a.planner)  # one backend object per call
        t = time.perf_counter()
        plan = make_plan(llm, local.store, case["q"], REF_DATE)
        return plan, time.perf_counter() - t

    results = []
    for run in range(1, a.runs + 1):
        with ThreadPoolExecutor(a.workers) as ex:
            plans = list(ex.map(one, cases))
        ok, secs = 0, []
        print(f"\n##### run {run}: planner {label(make_chat(a.planner))}", flush=True)
        for case, (plan, s) in zip(cases, plans):
            bad = check(case, plan, store, user) if plan["by"] != "fallback" else [f"fallback: {plan['notes']}"]
            ok += not bad
            secs.append(s)
            print(f"{'OK' if not bad else 'XX'} {s:4.0f}s [{case['kind']}] {case['q']}\n      {short(plan)}"
                  + ("" if not bad else "\n      ! " + "; ".join(bad)), flush=True)
            results.append((run, case["q"], not bad))
        print(f"run {run}: fully right {ok}/{len(cases)}, median {sorted(secs)[len(secs) // 2]:.0f} s per plan", flush=True)
    if a.runs > 1:
        by_q = {}
        for run, q, good in results:
            by_q.setdefault(q, []).append(good)
        flips = [q for q, v in by_q.items() if len(set(v)) > 1]
        print(f"\nright in every run: {sum(all(v) for v in by_q.values())}/{len(by_q)}; "
              f"changed between runs: {len(flips)}" + ("".join(f"\n   {q}" for q in flips)))


if __name__ == "__main__":
    main()
