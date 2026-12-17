---
title: "19. Team, effort and timeline"
nav_order: 20
---

# Chapter 19. Team, effort and timeline

This system was built by one engineer in three days, working with AI coding agents, on public benchmark datasets. That figure is real, but it measures a prototype. A production deployment meets what the build never did: unknown production scenarios, several stakeholders who must approve, supply and agree things, and maintenance for years afterwards. Plan people and time for those, not for the prototype. Every figure in this chapter is an estimate for this system at this scale, assuming the team starts from this prototype and uses AI coding agents.

## 19.1 Why the prototype figure does not transfer

- **Unknown production scenarios.** Real connectors need authentication, paging, rate limits and delete handling for each source. Each source models permissions differently (shared links, nested groups, private channels, guest users), and the four access fields of Chapter 1 will need extending, for example with groups. Real data is messier than benchmark data: expect more cases like the 31,582 records without a stable key in Chapter 4, per source.
- **Multiple stakeholders.** IT must grant API access and service accounts, security must review the design and the access audit, data owners must confirm who may see what, and the business must agree a relevance threshold and label real questions (Chapter 14 still has no agreed threshold). Each of these runs on other people's calendars, and coding faster does not shorten it.
- **Maintenance thereafter.** Connectors break when a source changes its API, access changes raise questions ("why can I not see X?"), the indexes need the upkeep of Chapter 16, and every model or prompt change is re-run through the evaluation sets. Someone must also be reachable when it fails.

## 19.2 The team

Plan for at least two engineers, even when both use AI coding agents. One engineer holding the whole system carries too much context, and quality drops, most dangerously in the access code; one engineer is also a single point of failure for holidays, illness or leaving. Two engineers can split ownership, review each other's work (neither reviews their own permission code), and cover for each other.

Add a **tech lead or architect** on top of the two engineers, about half-time during the build. The engineers own features; the tech lead owns the properties that cut across them and that no single feature owner watches: consistency (of data between the stores, and of design and code conventions across the two engineers), security and privacy architecture, fault tolerance and recovery, SLAs, capacity and cost, the path to scale, the key technical decisions and their record, release and rollback, escalation when something breaks, the evaluation gates (the engineers build and run the sets; the tech lead decides what a change must meet), observability, documentation, and review of designs and code. The tech lead is also the client's technical counterpart for security reviews and acceptance, which keeps those conversations from interrupting the engineers' work.

| Role | Owns |
| --- | --- |
| Engineer A: data and access | real connectors, mapping each source's permissions to the access model, ingestion, the source of truth, backups |
| Engineer B: search and product | sign-on and identity, retrieval, indexing, evaluation sets, the UI, deployment and monitoring |
| Tech lead / architect (about half-time) | consistency of data between the stores and of conventions across the team; fault tolerance (outbox, replays, recovery after a crash); security and privacy architecture: the access model, sign-off of the access audit (R2), deletion and data locality (R6, R3); SLAs, capacity, cost and the scaling path (Chapter 17); key technical decisions and their record (as the D-numbers in this book); release, rollback and incident escalation; evaluation gates and thresholds; observability (what is measured and alerted on); documentation and runbooks; design and code reviews, including the access code; technical counterpart for the client's security review and acceptance |

| Phase | People | Notes |
| --- | --- | --- |
| Build to production, this scale | 2 engineers full-time, tech lead about half-time | the plan in 19.3 |
| Run it after launch, business-hours support | 2 engineers, at least part-time each; tech lead about a fifth of their time | rotate through each other's area every few weeks so either can cover |
| Run it with a 24/7 response promise | 3 or more engineers, plus the tech lead | a sustainable on-call rotation needs a third person |
| Scale to 100M chunks (Chapter 17) | 2 to 4 engineers, tech lead closer to full-time | set mostly by how many services must be run and kept on call |

AI coding agents compress writing code, moving across specialties and building test and benchmark harnesses. They do little for judgement about which results to doubt, for long-running indexing and evaluation jobs, for approvals and labelling that wait on the client, or for accountability when access control fails.

## 19.3 Timeline

![Two engineers and a tech lead reach a production launch in about 16 weeks](assets/fig-22.svg)

| Weeks | Engineer A: data and access | Engineer B: search and product |
| --- | --- | --- |
| 1–8 | real connectors (about 10–15 systems) and each source's permissions mapped to the access model | sign-on and identity; core pipeline adapted (Postgres, a GPU lane for live queries); proper UI, deployment, monitoring, backups |
| 4–8 |  | collect and label about 200–300 real employee questions with the client |
| 9–10 | remaining connectors | full-corpus indexing; re-run every evaluation at full size |
| 10–11 | review B's retrieval-side access checks | access audit of A's permission mapping (search as many users, check every hit against the source tool) |
| 12–16 | pilot with a small group of real users; fixes in A's areas | pilot; fixes in B's areas |

The tech lead's time is front-loaded and then steady. In weeks 1–3 it goes to the design review of the production system: how the stores stay consistent, what happens on each kind of failure, the SLA and capacity targets, and what will be measured and alerted on. From week 4 it goes to reviewing both engineers' work, owning the evaluation gates, keeping the documentation and runbooks current, and signing off the access audit and the launch.

Client-side access and approvals take two to four weeks of elapsed time at the start and run alongside the coding. The pilot and the client's own time do not shrink with more engineers, so adding people shortens the total less than it shortens the coding.

| Scenario (two engineers and a tech lead) | Time to production |
| --- | --- |
| From this prototype, with AI coding agents | about 3.5–4 months |
| From scratch, with AI coding agents | about 5 months |
| From this prototype, without AI coding agents | about 6–8 months |
| Fewer sources (5–6 core systems), with agents | about 2.5 months |
| Later move to 100M chunks, with agents | a further 2.5–3 months |

## 19.4 What makes it slip

- **Permission mapping.** Getting a source's sharing model wrong is a leak, so this time cannot be cut.
- **Access to the client's systems.** Waiting for credentials or a security approval can take longer than writing the connector.
- **Messy real data.** Missing keys, duplicates and odd formats appear per source and need normaliser changes and replays.
- **No agreed relevance threshold.** Until the client agrees what good enough means, the pilot has no clear end.

## 19.5 Where the time goes

The 16-week plan in 19.3 is 32 engineer-weeks. Grouped by kind of work, the estimate splits like this:

| Kind of work | Engineer-weeks | Share | What it holds |
| --- | --- | --- | --- |
| Data engineering | \~10.5 | \~33% | real connectors, mapping each source's permissions, data quality fixes and replays, full-corpus indexing |
| User acceptance testing (pilot) and fixes | \~7 | \~22% | real users on real questions, fixes for what they expose, sign-off |
| Tuning the system, indexes and data | \~4.5 | \~14% | re-tuning chunking per source, fusion weights, index settings and planner vocabulary on real data at full scale, each change re-run through the evaluation sets |
| Platform and product | \~5 | \~16% | sign-on, pipeline changes, UI, deployment, monitoring, backups |
| Requirements and evaluation set | \~2.5 | \~8% | agreeing the relevance threshold, collecting and labelling real questions |
| Security assurance | \~2.5 | \~8% | the access audit and the cross-review of access code |

Three observations follow. **Effort** goes mostly to data engineering and user acceptance testing. **Tuning** is the most open-ended line: the prototype's settings were tuned on benchmark data and a 25% cohort (Chapters 6, 8, 9 and 10), and real sources, real questions and the full corpus change the answers, so chunking, fusion, index settings and planner vocabulary are tuned again, one measured change at a time. It is where an estimate most often overruns, it continues after launch as data and questions drift, and it is tuning of the system around the models, not fine-tuning of the models themselves, which this design avoids. **Calendar time** is set as much by others as by the team: approvals, requirement clarification and UAT feedback wait on the client and run alongside the work, which is why they show little in engineer-weeks but are where schedules most often slip.

The tech lead's time, about 8 weeks at half-time over the 16, comes on top of the 32 engineer-weeks. It does not shorten the plan; it is what keeps consistency, fault tolerance, SLAs, observability and documentation from being left until the pilot exposes them.

There is no published survey of how enterprise RAG projects split their time, so these shares are this plan's estimate, not an industry figure. The closest outside evidence points the same way: in [Anaconda's State of Data Science surveys](https://know.anaconda.com/rs/387-XNW-688/images/ANA_2022SODSReport.pdf), data professionals reported spending roughly 38–45% of their time preparing and cleaning data (2020–2022 editions).
