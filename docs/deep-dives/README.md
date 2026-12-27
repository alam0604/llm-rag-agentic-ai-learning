# 🔬 Deep Dives: the skills that turn learning into shipping

Lessons 01–10 teach how LLMs, RAG and agents work. These nine deep dives cover what you still need in order to **build and ship real agentic AI projects**. Each guide has diagrams, worked examples, runnable code with tests, a quiz, exercises and curated links.

| # | Deep dive | Why it matters | Runnable code & tests |
|---|---|---|---|
| 1 | [LangGraph in depth](01-langgraph-in-depth.md) | the most in-demand agent framework: state, reducers, routing, parallelism, interrupts, streaming, memory, subgraphs | [`test_langgraph_concepts.py`](../../tests/test_langgraph_concepts.py) (7 learning tests), [`graph_agent.py`](../../src/ailearn/graph_agent.py) |
| 2 | [Real models & embeddings in production](02-real-models-and-embeddings.md) | Azure OpenAI / Ollama / sentence-transformers, rate limits, retries, timeouts, fallbacks, messy PDFs, structured output | [`resilience.py`](../../src/ailearn/resilience.py), [`structured.py`](../../src/ailearn/structured.py) · [`test_resilience_structured.py`](../../tests/test_resilience_structured.py) (20 tests) |
| 3 | [Shipping it as an app](03-shipping-apps.md) | async Python, FastAPI, streaming (SSE), Streamlit/Chainlit UIs, Docker, config & secrets | [`api.py`](../../src/ailearn/api.py) `/ask/stream`, [`apps/streamlit_app.py`](../../apps/streamlit_app.py), [`Dockerfile`](../../Dockerfile), [`docker-compose.yml`](../../docker-compose.yml) |
| 4 | [Your cloud stack: Azure AI Foundry & Azure AI Search (+ Databricks recap)](04-azure-ai-foundry-and-ai-search.md) | enterprise RAG and agents on the platforms you use at work | code walkthroughs (needs an Azure subscription) |
| 5 | [Evaluation & observability in practice](05-evaluation-and-observability.md) | LLM-as-judge, RAGAS, DeepEval, Langfuse, eval gates in CI | [`llm_judge.py`](../../src/ailearn/llm_judge.py) · [`test_mcp_judge_stream.py`](../../tests/test_mcp_judge_stream.py) |
| 6 | [MCP hands-on](06-mcp-hands-on.md) | build a real MCP server (tools, resources, prompts), test it, connect it to clients and agents | [`mcp_server.py`](../../src/ailearn/mcp_server.py) · in-memory client tests |
| 7 | [Prerequisites: the math & Python you actually need](07-prerequisites-math-and-python.md) | vectors, dot products, matrices, softmax, probability; Pydantic, typing, async, pytest | [`test_math_prereqs.py`](../../tests/test_math_prereqs.py) |
| 8 | [Multi-agent supervisor in LangGraph](08-multi-agent-supervisor.md) | when to go multi-agent; supervisor, subagents, handoffs; parallel fan-out, human approval, hop limits; Databricks / Foundry mapping | [`supervisor.py`](../../src/ailearn/supervisor.py) · [`test_supervisor.py`](../../tests/test_supervisor.py) (12 tests) |
| 9 | [Text-to-SQL you can trust](09-text-to-sql.md) 🆕 | "talk to your warehouse", done safely: semantic layer, schema retrieval for 100s of tables, read-only guard, repair loop, execution-accuracy eval on Spider/BIRD-format data; Genie & Fabric data agents | [`text_to_sql.py`](../../src/ailearn/text_to_sql.py) · [`test_text_to_sql.py`](../../tests/test_text_to_sql.py) (23 tests) · [`examples/05_text_to_sql_eval.py`](../../examples/05_text_to_sql_eval.py) |

**Suggested order:** 7 (if rusty) → 2 → 1 → 8 → 9 → 3 → 6 → 5 → 4. Interleave them with projects P3/P4/P5 from [`projects/`](../../projects/README.md).

```mermaid
flowchart LR
    P7["7 · Prereqs"] --> P2["2 · Real models<br/>& resilience"] --> P1["1 · LangGraph"] --> P8["8 · Multi-agent<br/>supervisor"] --> P9["9 · Text-to-SQL"] --> P3["3 · Ship as an app"]
    P3 --> P6["6 · MCP"] --> P5["5 · Eval &<br/>observability"] --> P4["4 · Azure / Databricks<br/>deployment"]
```
