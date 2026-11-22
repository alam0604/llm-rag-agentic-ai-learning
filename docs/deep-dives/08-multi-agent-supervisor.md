# Deep Dive 8 · Multi-Agent Supervisor in LangGraph

> **Code:** [`src/ailearn/supervisor.py`](../../src/ailearn/supervisor.py) (supervisor + SQL / docs / ops sub-agents) · **Tests:** [`tests/test_supervisor.py`](../../tests/test_supervisor.py) (12 offline tests with `ScriptedLLM`)
> **Prereq:** [Deep Dive 1 · LangGraph in depth](01-langgraph-in-depth.md) §3 (`Command`), §4 (parallelism), §6 (interrupts), §9 (subgraphs), and [Lesson 10](../10-hands-on-langgraph-databricks.md).
> Targets **LangGraph 1.x** (tested on `langgraph 1.2.24`, Nov 2026). APIs used: `StateGraph`, `Command(goto=..., update=...)`, `interrupt()`, `add_node(..., destinations=...)`, `MemorySaver`.

## 🎯 Learning goals
By the end you can:
1. Say **when a multi-agent design beats a single agent**, and when it is just extra cost.
2. Name the main patterns (supervisor, subagents-as-tools, handoffs, router, custom workflow) and pick one.
3. Build a supervisor graph where each node returns a `Command`, including **parallel fan-out** and a **peer handoff**.
4. Add the guard rails that production needs: hop limits, unknown-route handling, read-only tools, **human approval** with `interrupt()`.
5. Test the whole team **offline** by scripting every LLM response.
6. Map the pattern onto **Databricks Agent Bricks / Genie** and **Microsoft Foundry** offerings.

## Contents
1. [Do you need more than one agent?](#1-do-you-need-more-than-one-agent)
2. [The patterns](#2-the-patterns)
3. [Anatomy of our supervisor](#3-anatomy-of-our-supervisor)
4. [Worked example: four runs, traced](#4-worked-example-four-runs-traced)
5. [Guard rails](#5-guard-rails)
6. [Testing a team offline](#6-testing-a-team-offline)
7. [The prebuilt route (and why it changed)](#7-the-prebuilt-route)
8. [Data-engineer angle: Databricks & Fabric / Foundry](#8-data-engineer-angle)
9. [Developer angle](#9-developer-angle)

---

## 1. Do you need more than one agent?

The LangChain docs make a point worth repeating: **one agent with good tools and a good prompt often does as well as a team**. A team pays off when you hit one of three walls:

| Wall | Symptom | Multi-agent fix |
|---|---|---|
| **Context** | one prompt holds 40 tool descriptions, 3 schemas and a runbook; the model picks the wrong tool | each specialist sees only its own tools and instructions |
| **Ownership** | the SQL team and the platform team both edit one giant prompt | each team owns and tests its own sub-agent |
| **Parallelism** | independent look-ups run one after another | the coordinator fans out and merges |

The cost: **more LLM calls and more tokens**, plus more places for errors. Count calls before and after; that is the metric the LangChain docs use to compare patterns.

```mermaid
flowchart TD
    Q{"Does one agent with<br/>good tools fail?"} -->|no| S["Stay single-agent ✅"]
    Q -->|"yes: too many tools /<br/>mixed domains"| C{"Must the user talk<br/>to each specialist?"}
    C -->|no| SUP["Supervisor / subagents-as-tools"]
    C -->|"yes, step by step"| H["Handoffs<br/>(active agent changes)"]
    Q -->|"yes: fixed steps are known"| W["Custom workflow<br/>(deterministic graph)"]
```

---

## 2. The patterns

| Pattern | Who decides what runs next? | Good for | Watch out for |
|---|---|---|---|
| **Supervisor** (this deep dive) | one coordinator LLM, every worker reports back to it | mixed requests, clear audit trail, central guard rails | the supervisor is a bottleneck and adds a call per hop |
| **Subagents as tools** | a main agent calls workers as ordinary tools | same as supervisor, less graph code; now LangChain's recommended route | workers are stateless per call and the user never talks to them directly |
| **Handoffs / swarm** | the *current* agent passes control to a peer | conversations that move through stages (triage → billing) | no central view; easy to ping-pong |
| **Router** | a one-shot classifier, then fan-out and synthesis | parallel look-ups with a fixed final step | can't iterate based on results |
| **Custom workflow** | your graph code | known business processes with a few LLM steps | less flexible, but most reliable |

Our code combines three of them: a **supervisor** that can **fan out in parallel**, plus one **peer handoff** (docs → SQL), so you can compare them side by side.

---

## 3. Anatomy of our supervisor

```mermaid
flowchart TB
    S((START)) --> SUP{"supervisor<br/>LLM → JSON<br/>{next, task, answer}"}
    SUP -->|"next = sql_agent"| SQL["sql_agent<br/>generate → validate → run<br/>(1 self-fix)"]
    SUP -->|"next = docs_agent"| DOC["docs_agent<br/>RAG retrieve → answer"]
    SUP -->|"next = ops_agent"| OPS["ops_agent<br/>plan action"]
    SUP -->|"next = [sql, docs]"| PAR["both in parallel"]
    DOC -.->|"HANDOFF sql_agent"| SQL
    OPS --> APP["ops_approval<br/>interrupt() ✋"]
    SQL -->|report| SUP
    DOC -->|report| SUP
    APP -->|report| SUP
    SUP -->|"FINISH / hop limit"| E((END))
```

### 3.1 State: what the team shares

```python
class SupervisorState(TypedDict, total=False):
    question: str
    tasks: dict[str, str]                           # worker -> instruction from the supervisor
    reports: Annotated[list[Report], operator.add]  # reducer: parallel workers append safely
    hops: int
    pending_action: str
    answer: str
    trace: Annotated[list[str], operator.add]
```

Two design choices matter here:
- **`reports` has an `operator.add` reducer.** When two workers run in the same super-step, both updates are merged. Without a reducer LangGraph raises `InvalidUpdateError` because two nodes wrote the same key in one step.
- **Workers get a `task`, not the whole conversation.** This is *context engineering*: the SQL agent sees the schema and its instruction, and the supervisor sees one-line reports, not 50 raw rows.

### 3.2 The supervisor node returns a `Command`

```python
nxt, task, answer = parse_decision(llm.complete(SUPERVISOR_PROMPT.format(...)))
if FINISH in nxt:
    return Command(goto=END, update={"answer": answer, ...})
return Command(goto=nxt if len(nxt) > 1 else nxt[0],      # a list = parallel fan-out
               update={"tasks": {n: task for n in nxt}, "hops": hops + 1})
```

`Command` does two things in one return: it **updates state** and **chooses the next node(s)**. You don't need `add_conditional_edges` at all. Because the edges are no longer static, tell LangGraph where a node *can* go with `add_node(..., destinations=(...))`. That only affects the drawn graph (`get_graph().draw_mermaid()`); routing still comes from the `Command`.

### 3.3 Workers always report back

```python
def report(agent, content):
    return Command(goto="supervisor",
                   update={"reports": [{"agent": agent, "content": content}]})
```

### 3.4 A peer handoff

The docs agent's prompt allows one escape hatch: if the question needs numbers, reply `HANDOFF sql_agent: <instruction>`. The node then jumps **directly** to the SQL agent:

```python
return Command(goto="sql_agent", update={"tasks": {..., "sql_agent": new_task}})
```

This saves one supervisor call. The catch is that the supervisor didn't approve the hop, so only allow handoffs that are safe by construction (here: to a read-only agent).

> In tool-calling agents built from messages (LangChain `create_agent`), a handoff is a **tool** that returns `Command(goto="other_agent", graph=Command.PARENT, update={"messages": [...]})`. `graph=Command.PARENT` means "jump in the *parent* graph", because the agent is itself a subgraph. The docs stress that the update must include the AI message with the tool call **and** a matching `ToolMessage`, or the message history becomes invalid. Our graph uses plain strings instead of messages, so this rule doesn't apply here, but you will hit it with real chat models.

### 3.5 Human approval for side effects

```python
def ops_agent(state):                     # plans only (one LLM call)
    return Command(goto="ops_approval", update={"pending_action": action})

def ops_approval(state):                  # pauses only
    approved = interrupt({"action": state["pending_action"], "question": "Approve this action?"})
    ...
```

Why two nodes? **When a graph resumes, the interrupted node runs again from its first line.** If planning and `interrupt()` lived in one node, the LLM would be called a second time on resume, costing tokens and possibly producing a *different* plan from the one the human approved. `test_ops_agent_waits_for_approval_then_executes` checks that the plan is generated exactly once.

---

## 4. Worked example: four runs, traced

All four come straight from the tests. The `trace` list is the audit log.

**A. Simple numeric question**, "Which region sells most?"
```
supervisor -> sql_agent
sql_agent: select region, sum(revenue) ... -> [('north', 150.0), ('south', 100.0)]
supervisor -> FINISH                                   (3 LLM calls, 2 hops)
```

**B. Docs agent hands off**, "north revenue?"
```
supervisor -> docs_agent
docs_agent -> handoff sql_agent: sum revenue for region north
sql_agent: select sum(revenue) ... where region='north' -> [(150.0,)]
supervisor -> FINISH                                   (4 calls, still 2 hops)
```

**C. Parallel fan-out**, "How many sales rows, and what is bronze?"
```
supervisor -> sql_agent, docs_agent       # same super-step
sql_agent: select count(*) ... -> [(4,)]
docs_agent: Bronze holds raw ingested data. [1]
supervisor -> FINISH                      # ran ONCE, after both finished
```

**D. Operation with approval**, "please rerun nightly_sales"
```
supervisor -> ops_agent
ops_agent: planned Rerun pipeline nightly_sales
⏸  __interrupt__  {"action": "Rerun pipeline nightly_sales", ...}
   ... human calls app.invoke(Command(resume=True), same thread_id) ...
ops_agent: OK: Rerun pipeline nightly_sales
supervisor -> FINISH
```

```mermaid
sequenceDiagram
    participant U as User / API
    participant G as Supervisor graph
    participant H as Human approver
    U->>G: invoke({"question": "rerun nightly_sales"}, thread_id=ops1)
    G->>G: supervisor → ops_agent → ops_approval
    G-->>U: {"__interrupt__": [{action: "Rerun pipeline nightly_sales"}]}
    U->>H: show action in UI / Teams card
    H-->>U: approve
    U->>G: invoke(Command(resume=True), thread_id=ops1)
    G->>G: execute → report → supervisor → FINISH
    G-->>U: {"answer": "Pipeline rerun started."}
```

---

## 5. Guard rails

| Risk | Guard in `supervisor.py` | Test |
|---|---|---|
| agents ping-pong forever | `max_hops`: after N supervisor decisions, stop with partial findings | `test_hop_limit_stops_ping_pong` |
| supervisor invents a worker (`spark_agent`) | report the error back and let it choose again (counts as a hop) | `test_unknown_worker_is_corrected` |
| supervisor returns prose, not JSON | `parse_decision` falls back to FINISH with an honest message | `test_parse_decision_variants` |
| SQL agent writes `DROP TABLE` | `validate_readonly_sql` + one self-correction, then `FAILED:` report | `test_destructive_sql_never_runs` |
| side effects without consent | `interrupt()` in a dedicated approval node | `test_ops_agent_*` |
| one expensive model for everything | `worker_llms={"sql_agent": cheaper_llm}` gives each worker its own model | `test_parallel_fan_out_merges_reports` |

LangGraph also has a global `recursion_limit` (pass it in `config`) that raises `GraphRecursionError` when too many super-steps run. Keep it as a backstop, but prefer your own hop counter: it ends with a useful answer instead of an exception.

---

## 6. Testing a team offline

The trick is the same as in Lesson 10: **script every LLM response in call order.**

```python
llm = ScriptedLLM([
    decide("docs_agent", task="how much revenue did north make?"),   # supervisor
    "HANDOFF sql_agent: sum revenue for region north",                # docs worker
    "select sum(revenue) from gold_daily_sales where region='north'", # sql worker
    decide("FINISH", answer="North made 150."),                       # supervisor
])
out = build_supervisor(llm, conn, rag=rag).invoke({"question": "north revenue?"}, cfg())
assert out["hops"] == 2                     # the handoff skipped the supervisor
assert "sum revenue for region north" in llm.calls[2]   # the worker got the new task
```

For **parallel** branches the call order between workers isn't something you should rely on, so give each worker its **own** `ScriptedLLM` via `worker_llms`. Assert on what each prompt *contained* (`llm.calls[i]`), not only on the final answer. That is how you catch a worker that never received its context.

Run them:
```bash
pytest -q tests/test_supervisor.py      # 12 passed, < 1 s, no network
```

---

## 7. The prebuilt route

LangChain shipped `langgraph-supervisor` (`create_supervisor`) and `langgraph-swarm` as ready-made packages. As of late 2026 the LangChain migration guide says **`langgraph-supervisor` is no longer actively maintained** and points to the **subagents** pattern: build each worker with `langchain.agents.create_agent`, wrap it in a `@tool` that calls `worker.invoke(...)` and returns the last message, and give those tools to a main `create_agent`. The shape (not run in CI; check the guide for current signatures):

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

sql_worker = create_agent(model="...", tools=[run_readonly_sql], system_prompt="You write read-only SQL...")

@tool("ask_sql_agent", description="Answer questions that need numbers from warehouse tables.")
def ask_sql_agent(query: str) -> str:
    result = sql_worker.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content

supervisor = create_agent(model="...", tools=[ask_sql_agent, ...], checkpointer=InMemorySaver())
```

Note that **only the outer agent gets a checkpointer**; interrupts inside workers bubble up and you resume with `Command(resume=...)` on the outer thread. Our hand-built graph teaches exactly what these helpers hide.

---

## 8. Data-engineer angle

```mermaid
flowchart LR
    subgraph DBX["Databricks"]
      G1["Genie space<br/>(text-to-SQL on UC tables)"]
      KA["Knowledge Assistant<br/>(RAG on docs)"]
      UCF["UC functions / MCP<br/>(actions)"]
    end
    SUP["Supervisor<br/>(Agent Bricks or your LangGraph<br/>on Model Serving / Apps)"] --> G1 & KA & UCF
    subgraph MS["Microsoft"]
      FDA["Fabric data agent"]
      FIQ["Foundry IQ / AI Search"]
    end
    SUP2["Foundry multi-agent workflow<br/>or A2A tool"] --> FDA & FIQ
```

- **Databricks:** Agent Bricks offers a **Supervisor Agent** (URL still `multi-agent-supervisor`) that coordinates Genie spaces, Knowledge Assistant endpoints, Unity Catalog functions, MCP servers and custom agents. Our `sql_agent` ≈ a Genie space, `docs_agent` ≈ a Knowledge Assistant, `ops_agent` ≈ a UC function behind approval. ⚠️ As of the **18 Nov 2026** docs update, that page labels Supervisor Agent a **legacy** offering that isn't recommended for new systems, and points to **Genie Agents / Genie One** and the **Agent Bricks CLI** instead. Check the page before you start a new build. A code-first LangGraph supervisor like ours can be logged with MLflow and served on Model Serving or Databricks Apps; see the [multi-agent with Genie](https://learn.microsoft.com/azure/databricks/generative-ai/agent-framework/multi-agent-genie) guide.
- **Microsoft Foundry / Fabric:** in the new Foundry Agent Service, **multi-agent workflows** (visual or YAML, built on Microsoft Agent Framework; templates include sequential, human-in-the-loop and group chat) are the managed way to orchestrate agents. The classic "connected agents" feature belongs to Foundry (classic). A Fabric **data agent** plays the role of our `sql_agent`, and Foundry IQ / Azure AI Search plays `docs_agent`.
- **Unity Catalog / OneLake permissions are your real guard rail.** Run each worker under an identity with only the grants it needs (the SQL worker: `SELECT` on gold). Prompt rules are a second line of defence, not the first.
- **Lakehouse pattern:** land every run's `trace` and `reports` into a Delta table (`agent_runs`), so you can query "which worker fails most?" and "how many hops per question?" just like pipeline telemetry.

## 9. Developer angle
- Treat each worker as a **module with a contract**: input = task string, output = one report. Unit-test workers alone, then test routing with a scripted supervisor.
- Put `hops`, worker names and token counts on your traces (LangSmith / Langfuse / MLflow Tracing; see [Deep Dive 5](05-evaluation-and-observability.md)).
- Prefer **structured output** for the supervisor decision (native JSON mode / tool schema; see [`structured.py`](../../src/ailearn/structured.py)) over regex parsing.
- Expose the graph through FastAPI the same way as [`api.py`](../../src/ailearn/api.py): return `__interrupt__` to the client and accept a resume call.

---

## ✅ Check your understanding
<details><summary>1. Name two signs that a single agent should be split into several.</summary>Too many tools/instructions in one context, so the model picks the wrong tool; separate teams need to own and test parts independently; independent sub-tasks would benefit from running in parallel. If none apply, stay single-agent, because multi-agent costs more calls and tokens.</details>
<details><summary>2. What does returning <code>Command(goto="sql_agent", update={...})</code> from a node do?</summary>It applies the state update and routes to <code>sql_agent</code> in one step, replacing a conditional edge. <code>goto</code> can also be a list of nodes to run in parallel.</details>
<details><summary>3. Why does <code>reports</code> need an <code>operator.add</code> reducer?</summary>When the supervisor fans out, two workers write <code>reports</code> in the same super-step. With a reducer their lists are concatenated; without one LangGraph raises an <code>InvalidUpdateError</code> for concurrent writes to the same key.</details>
<details><summary>4. Why are <code>ops_agent</code> and <code>ops_approval</code> separate nodes?</summary>On resume after <code>interrupt()</code>, the interrupted node re-executes from the start. Keeping the LLM planning call in a separate, earlier node means the plan isn't regenerated or re-billed, and the human approves exactly the action that runs.</details>
<details><summary>5. What is the trade-off of the docs → SQL peer handoff?</summary>It saves a supervisor call and a hop, but the supervisor no longer controls that transition. Only allow handoffs that are safe by construction (here, to a read-only agent) and still cap the total steps.</details>
<details><summary>6. In a message-based handoff tool, why must the update include a <code>ToolMessage</code>?</summary>Chat APIs require every tool call in an AI message to be followed by a tool result with the matching <code>tool_call_id</code>. Without it the next agent receives an invalid message history.</details>
<details><summary>7. How do you test parallel workers deterministically?</summary>Give each worker its own scripted LLM (<code>worker_llms</code>) instead of one shared queue, since the order of parallel calls is not something to rely on, and assert on the content of each worker's prompts and reports.</details>

## 🏋️ Exercises
1. **Add a `quality_agent`** that runs a row-count / null-check SQL against a table and reports "PASS/FAIL". Register it in `WORKERS`, add a destination, and write two tests.
2. **Swap parsing for structured output:** use `generate_structured` with a Pydantic `Decision` model for the supervisor, and test that invalid JSON is retried once.
3. **Measure cost:** add a `calls` counter to state and compare "supervisor → docs → supervisor → sql" against the handoff path for the same question. Which is cheaper, and by how much?
4. **Subgraph workers:** replace `sql_agent` with the compiled graph from [`graph_agent.py`](../../src/ailearn/graph_agent.py) wrapped in a node that maps state in and out (mind the reducer gotcha from Deep Dive 1 §9).
5. **Databricks:** log the supervisor as an MLflow model, write each run's `trace` to a Delta table, and build a small dashboard: hops per question, failure rate per worker.

## 📚 Go deeper
- 📖 [LangChain docs: multi-agent overview & pattern comparison](https://docs.langchain.com/oss/python/langchain/multi-agent) · [Handoffs](https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs.md) · [Subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents.md)
- 📖 [Migrating from `langgraph-supervisor`](https://docs.langchain.com/oss/python/migrate/langgraph-supervisor) · [langgraph-supervisor on PyPI](https://pypi.org/project/langgraph-supervisor)
- 📰 [LangChain blog: `Command`, a new tool for multi-agent architectures](https://blog.langchain.com/command-a-new-tool-for-multi-agent-architectures-in-langgraph)
- 🧱 [Databricks: Agent Bricks Supervisor Agent](https://docs.databricks.com/aws/en/agents/agent-bricks/multi-agent-supervisor) · [Multi-agent system with Genie (Azure Databricks)](https://learn.microsoft.com/azure/databricks/generative-ai/agent-framework/multi-agent-genie)
- ☁️ [Microsoft Foundry: multi-agent workflows in Foundry Agent Service](https://devblogs.microsoft.com/foundry/introducing-multi-agent-workflows-in-foundry-agent-service/) · [Connected agents (classic)](https://learn.microsoft.com/azure/ai-foundry/agents/how-to/connected-agents) · [Introducing Microsoft Agent Framework](https://azure.microsoft.com/en-us/blog/introducing-microsoft-agent-framework/)
- 🏗️ [Azure Architecture Center: multiple-agent workflow automation](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/idea/multiple-agent-workflow-automation)
