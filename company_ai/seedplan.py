"""Which documents go into the one-time seed and which are held back to be replayed as a live feed.

Per division, the newest HOLDBACK_FRACTION of *dated* documents are held back. Dates are synthetic and span
different eras per division (Inazuma 2012-2025, Redwood 2024-2035, Apex 2026), so a single global cut-off
date would not work. Undated documents always go into the seed.
"""
HOLDBACK_FRACTION = 0.05
EPOCH_TS = "1970-01-01T00:00:00Z"


def compute_cutoffs(divisions, dates, fraction=HOLDBACK_FRACTION):
    by_div = {}
    for div, date in zip(divisions, dates):
        if date:
            by_div.setdefault(div, []).append(date)
    return {div: sorted(ds)[int(len(ds) * (1 - fraction))] for div, ds in by_div.items()}


def is_held_back(division, date, cutoffs):
    return bool(date) and division in cutoffs and date >= cutoffs[division]


def seed_source_ts(d):
    """Ordering timestamp for a seeded doc: its own date (start of day), or the epoch when undated."""
    return f"{d['date']}T00:00:00Z" if d.get("date") else EPOCH_TS
