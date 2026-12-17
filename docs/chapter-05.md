---
title: "5. Access control"
nav_order: 6
---

# Chapter 5. Access control

One access rule is written three ways, so every retrieval path enforces the same thing: as a filter inside the vector search, as a SQL filter on keyword search and table lookups, and as a live re-check in Python before any text leaves the retriever. Filtering only after the search is not enough, and filtering only inside the indexes is not enough either.

![One access rule, enforced at three points](assets/fig-05.svg)

The user's identity comes from the employees table, not the question. Both search legs filter before they cut their top results, table lookups carry the same filter, and every document hit is checked again against its current access fields before any text reaches the answer model.

## 5.1 Why filter inside the search

Suppose a search asks the vector store for the 40 nearest chunks and then drops the ones the user may not read. For a user who can see 2% of the corpus, the 40 nearest chunks will often all be unreadable, and the user gets nothing although relevant readable chunks exist further down. The filter must run before the top-k is cut. That is why the four access fields are copied into every vector row and every keyword query joins the documents table.

## 5.2 The rule, three ways

```python
def lance_filter(u):        # applied INSIDE the vector search (prefilter)
    if u.is_group_admin:
        return None
    return (f"(visibility = 'group'"
            f" OR array_has_any(participants, [{quote(u.email)}])"
            f" OR (division = {quote(u.division)} AND (visibility = 'division'"
            f" OR (visibility = 'department' AND array_has_any(departments, [{quote(u.department)}])))))")

def sql_filter(u):          # WHERE fragment for FTS5 search and table lookups
    if u.is_group_admin:
        return "d.deleted = 0", []
    return ("d.deleted = 0 AND (d.visibility = 'group'"
            " OR EXISTS (SELECT 1 FROM json_each(d.participants) WHERE lower(value) = ?)"
            " OR (d.division = ? AND (d.visibility = 'division'"
            " OR (d.visibility = 'department' AND EXISTS (SELECT 1 FROM json_each(d.departments) WHERE value = ?)))))",
            [u.email, u.division, u.department])

def can_read(u, acl):       # live re-check against the CURRENT access fields
    if acl.get("deleted"):
        return False
    if u.is_group_admin:
        return True
    if u.email in [p.lower() for p in acl.get("participants") or []]:
        return True
    v = acl.get("visibility")
    if v == "group":
        return True
    if acl.get("division") != u.division:
        return False
    return v == "division" or (v == "department" and u.department in (acl.get("departments") or []))
```

The identity comes from the employees table (`user_from_email`), never from the question, so a prompt cannot claim to be someone else.

## 5.3 Why a live re-check as well

The vector store's copy of the access fields is updated by the indexer, which runs after the ingestor commits. Between those moments, a revoked participant or a deleted document is still searchable in the copies. The fusion step therefore reads the current access fields for every candidate document from SQLite (`access_of`, one indexed query per batch) and drops anything the user may no longer read:

```python
acl = self.store.access_of(list({m["doc_id"] for m in meta.values()}))
for cid in ranked:
    m = meta.get(cid)
    if m is None or not can_read(user, acl.get(m["doc_id"], {"deleted": True})):
        continue  # chunk map lagging the vector index, doc deleted, or ACL tightened since indexing
```

A document missing from the access map counts as deleted, so every unknown fails closed. Access and delete jobs also run at priority 0, so the window in which the re-check does the work is short.

## 5.4 Sensitive data never enters retrieval

Salaries, leave balances and other HR records are never embedded or put in the keyword index. They live in tables reachable only through permission-checked lookups, so no similarity search can surface them by accident.

## 5.5 Trade-offs and cost

- **Copies of access fields must be kept in step.** An access-only change re-tags vector rows without re-embedding, but it is still index work. The re-check makes the copies an optimisation, not the security boundary.
- **Narrow filters make search harder.** A user who can read few documents has few candidates near any question; the approximate index had to be tuned specifically for them (Chapter 8).
- **The re-check costs one query per search.** It is part of the fuse-and-hydrate stage, which takes about 2 ms in total.

## 5.6 How it is verified

Automated tests cover the paths that matter: an access-only change re-tags vectors without embedding; content and access changes queue the access job first; a delete removes vectors, chunks and keywords; a late older upsert cannot resurrect a deleted document; and a search run after access is tightened but before re-indexing does not return the document. These tests show the mechanism holds; a corpus-wide audit that searches as every user and checks every hit against the source tools is the stronger evidence for R2 and has not been run yet. Note also that the relevance evaluations in Chapters 13 and 14 run as the Group CEO, so access filtering does not mask retrieval quality.
