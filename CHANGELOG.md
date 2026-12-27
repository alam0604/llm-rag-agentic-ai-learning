# 📰 Changelog

Newest first. Weekly automated updates follow [EVOLUTION.md](EVOLUTION.md).

## 2026-12-27 — Weekly update: text-to-SQL · refresh 02 · December digest

**Added**
- [Deep Dive 9 · Text-to-SQL you can trust](docs/deep-dives/09-text-to-sql.md): why text-to-SQL fails in production, a semantic layer (prompt context and a deterministic compiler), schema retrieval over hundreds of tables (table cards, sample values, synonyms, FK expansion, schema recall), a three-layer read-only guard, a generate → execute → repair loop, execution-accuracy evaluation on Spider/BIRD-format data, a worked example, and a Databricks (metric views, Genie knowledge store, trusted assets, benchmarks) / Fabric (data agents) mapping. 8 quiz questions, 5 exercises.
- [`src/ailearn/text_to_sql.py`](src/ailearn/text_to_sql.py): `introspect_sqlite`, `SchemaRetriever`, `SemanticLayer` (`find` / `prompt_block` / `compile` with BFS join paths), `execute_readonly` (shape check + `sqlite3` authorizer + progress-handler budget + row cap), `TextToSQL`, `load_examples` (Spider `query` and BIRD `SQL`/`evidence`/`difficulty`), `results_match`, `execution_accuracy`, `schema_recall`, plus a demo star schema with decoy tables and a 6-question BIRD-format dev set. Standard library only.
- [`tests/test_text_to_sql.py`](tests/test_text_to_sql.py): 23 offline tests (`ScriptedLLM`). **147 tests total.**
- [`examples/05_text_to_sql_eval.py`](examples/05_text_to_sql_eval.py): offline demo over 203 tables; `--dataset/--db-root` scores a downloaded BIRD mini-dev or Spider dev set with a real model (not run in CI).
- [What's new · December 2026](docs/whats-new/2026-12.md).
- Pointers to Deep Dive 9 from Lesson 08 §3, the README (curriculum table, data-engineer path, code grid) and the deep-dives index.

**Refreshed**
- Freshness pass: [docs/02-working-with-llms.md](docs/02-working-with-llms.md). `claude-sonnet-4-5` (retired 30 Nov 2026) → `claude-sonnet-5-6`; `gpt-4o-mini` (shutdown 14 Jan 2027) → `gpt-6-luna`, OpenAI's named replacement. OpenAI examples now use the Responses API (`responses.create`, `responses.parse(text_format=...)` → `output_parsed`) instead of `client.beta.chat.completions.parse`. Added Claude's GA structured outputs (`messages.parse(output_format=...)` → `parsed_output`; `output_config.format`), a note that Claude 5.6 models always think (read text blocks, budget `max_tokens`), a warning about `temperature` on reasoning models, and structured-output / deprecation links. The Chat Completions example now targets a local Ollama model. The cost example is labelled as illustrative. **Last freshness-checked lesson: `docs/02`** (next: `docs/03`).
- Code defaults, so nothing breaks on 14 Jan 2027: `OpenAICompatibleLLM` defaults to `gpt-6-luna` and accepts `temperature=None` to omit the parameter. `AnthropicLLM` defaults to `claude-sonnet-5-6`, `max_tokens=4096`, and joins the text blocks (the first block can now be thinking). `api.py`, `examples/03` and `examples/04` now default to `gpt-6-luna`, and `examples/03` no longer sends `temperature`.

**Decisions made unattended**
- Built the topic as a deep dive (docs/deep-dives/09) because it extends Lesson 08 §3.
- "Public dataset" requirement: CI can't download data, so the harness reads the real Spider/BIRD JSON formats and the tests use a small dev set written for this repo in BIRD format. Scoring the real BIRD mini-dev / Spider dev is documented and scripted, but not run.
- Used `sqlite3.set_authorizer` as the engine-level guard instead of adding `sqlglot` as a dependency. sqlglot is mentioned for dialect work only, with no API usage.
- BIRD's mini-dev README lists only `db_id`/`question`/`evidence`/`SQL`, so the loader treats `difficulty` and `question_id` as optional.
- Digest window is 23 Nov – 27 Dec (no run happened between 22 Nov and today). Gemini was left out: Google's changelog had no December entries, and the only mention found was Databricks listing "Gemini Helium".

- Follow-up fix in the same run: the first push failed CI on Python 3.10, where `set_authorizer(None)` leaves a deny-all callback instead of clearing it. Hooks are now cleared with a version check, and the suite was re-run locally on 3.10 and 3.13 (147 passed on both) before pushing again. A statement cached before guarding is still refused (SQLite re-prepares statements when the authorizer changes).

**Skipped / needs attention**
- `gpt-4o-mini` still appears in prose and snippets in docs/10, Deep Dives 01, 02, 03 and 05. Those are outside this week's rotation and will need updating before the **14 Jan 2027** shutdown, either in their rotation turn or by hand (search the repo for `gpt-4o-mini`).
- The link checker can't reach most external hosts from the cloud sandbox (reported as warnings). New external links came from this week's research, not from HEAD checks.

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
