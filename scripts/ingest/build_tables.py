"""Build (or rebuild) the structured t_* tables from documents. Safe to re-run: derived data only.
    python -I scripts/ingest/build_tables.py [db] [raw_dir]"""
import os, sys, time
sys.path.insert(0, os.getcwd())
from company_ai.storage.store import DocStore
from company_ai.storage.tables import TABLE_VERSION, build_tables

db = sys.argv[1] if len(sys.argv) > 1 else "data/company.db"
raw = sys.argv[2] if len(sys.argv) > 2 else "data/raw"
t = time.time()
print(TABLE_VERSION, build_tables(DocStore(db), raw), f"{time.time() - t:.1f}s")
