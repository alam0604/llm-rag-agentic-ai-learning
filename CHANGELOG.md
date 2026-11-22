# 📰 Changelog

Newest first. Weekly automated updates follow [EVOLUTION.md](EVOLUTION.md).

## 2026-11-22 — Weekly update: multi-agent supervisor · refresh 01 · November digest

**Added**
- [Deep Dive 8 · Multi-agent supervisor in LangGraph](docs/deep-dives/08-multi-agent-supervisor.md): when to go multi-agent, the pattern landscape (supervisor, subagents-as-tools, handoffs, router, custom workflow), the anatomy of a `Command`-based supervisor, traced worked examples, guard rails, offline testing, the prebuilt route, and a Databricks / Foundry / Fabric mapping. 7 quiz questions, 5 exercises.
- [`src/ailearn/supervisor.py`](src/ailearn/supervisor.py): supervisor + `sql_agent` / `docs_agent` / `ops_agent`, with parallel fan-out (`goto=[...]`), a docs→SQL peer handoff, human approval via `interrupt()` in its own node, a hop limit, unknown-worker recovery and per-worker LLMs. Targets LangGraph 1.x (tested on 1.2.24).
- [`tests/test_supervisor.py`](tests/test_supervisor.py): 12 offline tests (`ScriptedLLM`). **124 tests total.**
- [What's new · November 2026](docs/whats-new/2026-11.md): first monthly digest.

**Refreshed**
- Freshness pass: [docs/01-foundations.md](docs/01-foundations.md). Updated the context-window ranges for 2026 models and added nanochat (nanoGPT's README now marks it deprecated). Everything else was re-checked and is still current. **Last freshness-checked lesson: `docs/01`** (next: `docs/02`).
- Deep Dive 1 §9: notes that `langgraph-supervisor` is no longer actively maintained and links to Deep Dive 8.

**Decisions made unattended**
- Built the topic as a deep dive (docs/deep-dives/08) rather than a numbered lesson, because it extends Deep Dive 1 and Lesson 10.
- Hand-built the supervisor with `Command` instead of using `langgraph-supervisor`, since LangChain's migration guide says that package is no longer actively maintained. The subagents-as-tools (`create_agent`) shape is shown as an untested snippet, because `langchain` isn't a project dependency.
- Databricks: the Agent Bricks Supervisor Agent page (updated 18 Nov 2026) labels it *legacy*. The deep dive says so and points to Genie Agents / code-first instead.
- Digest: left out model launches reported only by third-party trackers. The Anthropic item cites SD Times because Anthropic's own page couldn't be fetched during research. Vendor numbers are flagged as vendor-reported.

**Skipped / needs attention**
- The link checker can't reach most external hosts from the cloud sandbox (reported as warnings, 0 errors). External links in the new pages were taken from this week's search results but weren't HEAD-checked.

## 2026-11-18 — README redesign
- New animated banner (`assets/banner.svg`), badges, stats strip, "Pick your path" table, code-module overview, collapsible sections.

## 2026-11-18 — Repo becomes self-evolving
- Added [BACKLOG.md](BACKLOG.md) (topic queue you control), [EVOLUTION.md](EVOLUTION.md) (quality contract), this changelog, `docs/whats-new/` for monthly digests, and `tools/` (Mermaid + link checkers).
- Weekly scheduled update starts. Freshness rotation starts at `docs/01-foundations.md`.
- Last freshness-checked lesson: _none yet_

## 2026-11-18 — Deep dives
- 7 deep-dive guides (LangGraph, real models & resilience, shipping apps, Azure AI Foundry & AI Search, evaluation & observability, MCP, prerequisites), plus resilience / structured-output / MCP server / LLM-judge code, Streamlit UI, Docker. 112 tests.

## 2026-11-18 — Lesson 10
- LangGraph data-platform agent, FastAPI service with human approval, Databricks Mosaic AI notebooks. 72 tests.

## 2026-11-17 — Initial release
- Lessons 01–09, from-scratch `ailearn` library, 12 projects, quizzes, resources. 55 tests.
