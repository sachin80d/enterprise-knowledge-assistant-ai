"""Incremental ingestion: one event at a time.

    event -> validate -> land raw (atomic) -> normalize -> DocStore.apply_event (one transaction)

Event shape (what a connector / webhook handler produces):
    {
      "event_id":  "slack:T123:1710501234.000200",   # unique per change, stable across redeliveries
      "op":        "upsert" | "delete",
      "division":  "redwood", "source": "slack",
      "doc_id":    "dsid_...",                       # required for delete; optional for upsert (checked if given)
      "source_ts": "2030-10-21T09:00:00Z",           # when it changed at the source (ordering key)
      "payload":   {...raw source record...}         # upserts only; same shape the normalizers take
    }
"""
import json
import os
import re

from company_ai.ingest.normalize import NORMALIZER_VERSION, normalize
from company_ai.storage.store import now

EVENT_ID_RX = re.compile(r"^[A-Za-z0-9._:@-]{1,200}$")  # also a safe filename for the raw landing zone
TS_RX = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
OPS = {"upsert", "delete"}


class BadEvent(ValueError):
    pass


def validate(event):
    if not isinstance(event, dict):
        raise BadEvent("event is not an object")
    eid = event.get("event_id")
    if not isinstance(eid, str) or not EVENT_ID_RX.match(eid):
        raise BadEvent(f"bad event_id {eid!r}")
    if event.get("op") not in OPS:
        raise BadEvent(f"bad op {event.get('op')!r}")
    if not isinstance(event.get("source_ts"), str) or not TS_RX.match(event["source_ts"]):
        raise BadEvent(f"bad source_ts {event.get('source_ts')!r} (want YYYY-MM-DDTHH:MM:SSZ)")
    if not event.get("division") or not event.get("source"):
        raise BadEvent("missing division/source")
    if event["op"] == "delete" and not event.get("doc_id"):
        raise BadEvent("delete without doc_id")
    if event["op"] == "upsert" and not isinstance(event.get("payload"), dict):
        raise BadEvent("upsert without payload")


class Ingestor:
    def __init__(self, store, ctx, raw_events_dir):
        self.store, self.ctx, self.raw_dir = store, ctx, raw_events_dir

    def land(self, event):
        """Write the event exactly as received, atomically (temp file + rename). Returns the path."""
        day = now()[:10]
        folder = os.path.join(self.raw_dir, day)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{event['event_id']}.json")
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(event, f, ensure_ascii=False, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    def handle(self, event, *, reprocess=False, cursor=None, land=True):
        """Process one event. Returns the outcome string ('failed' if it went to dead letters)."""
        try:
            validate(event)
        except BadEvent as e:
            self.store.dead_letter(event if isinstance(event, dict) else {}, f"invalid: {e}", cursor=cursor)
            return "failed"
        # Cheap early exit; the authoritative check happens again inside the transaction.
        if not reprocess and self.store.seen(event["event_id"]):
            self.store.apply_event(event, None, reprocess=False, cursor=cursor)
            return "duplicate_event"
        raw_path = self.land(event) if land else None
        doc = None
        if event["op"] == "upsert":
            try:
                doc = normalize(self.ctx, event["division"], event["source"], event["payload"])
                if doc and event.get("doc_id") and doc["doc_id"] != event["doc_id"]:
                    raise ValueError(f"doc_id mismatch: event says {event['doc_id']}, payload gives {doc['doc_id']}")
            except Exception as e:  # noqa: BLE001 - a bad record must not stop the stream
                self.store.dead_letter(event, f"normalize: {e!r}", raw_path=raw_path, cursor=cursor)
                return "failed"
        return self.store.apply_event(event, doc, normalizer_version=NORMALIZER_VERSION, reprocess=reprocess,
                                      cursor=cursor)
