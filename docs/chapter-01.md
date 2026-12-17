---
title: "1. The problem"
nav_order: 2
---

# Chapter 1. The problem

The client is a group of three firms that wants one assistant to answer employees' questions from everything the group has written, without ever showing anyone a document they could not open in the source tool. That one sentence holds the three hard parts of enterprise RAG: a large heterogeneous corpus, strict per-user access, and answers that must be both relevant and traceable.

## 1.1 The organisation

| Division | Firm | What it does | Main sources |
| --- | --- | --- | --- |
| Inazuma | Inazuma.co | Corporate and HR, 1,260 employees | email, chat, IT tickets, CRM and sales, résumés, invoices, 24 policy PDFs |
| Redwood | Redwood Inference | AI-inference startup, 167 people | Slack, Gmail, Confluence, Drive, Jira, Linear, GitHub, HubSpot, meeting transcripts |
| Apex | Apex Athletics | Engineering organisation | Slack, Jira, Confluence, pull requests, incidents, 1:1s, stand-ups |

A Group CEO sits above the three division heads and may read everything. The three firms are public synthetic-enterprise benchmark datasets merged into one fictional group, which matters for evaluation: they come with question sets whose correct source documents are known.

![One Group CEO, three firms, one corpus of 586,602 documents](assets/fig-01.svg)

The three firms differ by an order of magnitude in size, but they feed one corpus and one assistant; what each person may read inside it is set by the rules in 1.3.

## 1.2 The corpus

| Division | Documents | Largest sources |
| --- | --- | --- |
| Redwood | 511,957 | Slack 285,604 · Gmail 121,390 · Linear 35,308 · Drive 25,107 |
| Inazuma | 57,876 | sales 13,510 · product reviews 13,510 · email 11,928 · Q&A forum 9,999 |
| Apex | 16,769 | 55 event types: Slack 3,303 · knowledge gaps 2,435 · deep-work sessions 2,119 |
| **Group** | **586,602** | 79 source types, about 2.5 billion characters (\~634M tokens) |

At about 3.5 chunks per document the full corpus is about 2.05 million chunks. The data arrived in two shapes: a **bulk seed** of the existing history, then a **live feed** of 23,716 events carrying edits, deletions, access changes and duplicates, the way connectors deliver change in production. Structured records (employees, HR records, deals, tickets, sales) also live in tables that are queried, never embedded.

## 1.3 Who may see what

Every document carries four access fields, and a user U may read document D if any rule holds:

1. `visibility = group`: everyone (for example the 24 policies).
2. `visibility = division` and U is in D's division.
3. `visibility = department` and U is in D's division and U's department is in D's `departments`.
4. U's email is in D's `participants` (sender, recipients, owner, assignee), whatever the visibility.

On top sits an application policy: the Group CEO reads everything. Most of the corpus is not public inside the group: of Redwood's 511,957 documents, 127,583 are participant-only (mostly email) and 54,708 department-only. This is why access cannot be an afterthought bolted onto the answer: it shapes the stores, the search and the evaluation.

## 1.4 Acceptance criteria

The brief was turned into eleven requirements, each with a test it must pass:

| ID | Requirement | Acceptance criterion |
| --- | --- | --- |
| R1 | One assistant across all three divisions | A single query endpoint searches every division's content |
| R2 | Never show a user content they cannot open in the source tool | Zero leaks in access tests, including just after an access change |
| R3 | Data stays on group hardware | No document text or embedding leaves the node |
| R4 | No per-query vendor cost for retrieval | Running cost = hardware and power for ingest, index and search |
| R5 | New and edited content searchable within minutes | Change-to-searchable latency in minutes, not a nightly rebuild |
| R6 | Deletions must really delete | Deleted text is unrecoverable from the assistant |
| R7 | Survive crashes and replays | Re-running any step is safe: no corruption, no duplicates |
| R8 | Answers must cite their source | Every hit carries a pointer to the original record |
| R9 | Exact identifiers must be findable | Searching a ticket number or SKU returns that record |
| R10 | Swap models later without a big-bang migration | A new embedding model can be built beside the old one |
| R11 | Measurable quality before any change goes live | An evaluation set gates releases |

Three further criteria are judged from the user's chair and are measured throughout the book:

- **Relevance:** the right document in the first result as often as possible (hit@1), and among the first ten (hit@10) on paraphrased questions worded the way employees really ask them.
- **Responsiveness:** search in about two seconds on this hardware; anything that costs ten seconds or more must be optional.
- **Honesty:** answers drawn only from what was found, with citations, and "not found" rather than a guess.

Two requirements deserve a note. R3 conflicts with the planner exception in the Preface: with the frontier planner the question text (never document text) leaves the node, so a strict deployment uses the local planner. R4 is met for retrieval; the frontier planner adds a per-query cost, which is why it is a setting rather than a fixed choice (A company can have their own on-premises DGX spark machine with open models such as deepseek v4 installed which are as good as paid fronteir models, thus trading-off per-query cost with 1 time upfront cost provide DGX machine).
