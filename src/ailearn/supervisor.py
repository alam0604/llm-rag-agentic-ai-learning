"""A multi-agent *supervisor* in LangGraph: one coordinator, three specialist sub-agents.

    pip install "langgraph>=1.0"      # tested with langgraph 1.2.x

Graph (every arrow out of a node is a `Command(goto=...)`, not a static edge):

                 +-----------------------------------------------+
                 v                                               |
    START -> supervisor --"sql_agent"--> sql_agent  -------------+   (worker reports back)
                 |      --"docs_agent"-> docs_agent ---HANDOFF---> sql_agent
                 |      --"ops_agent"--> ops_agent -> ops_approval [interrupt()] -+
                 |      --[a, b]------->  a and b in PARALLEL (fan-out), then back
                 +--"FINISH"--> END

Concepts shown
* **Supervisor routing with `Command`**: the supervisor's LLM returns JSON naming the next
  worker(s); the node returns `Command(goto=..., update=...)`, i.e. "update state AND jump".
* **Workers report back**: every worker returns `Command(goto="supervisor", ...)`, so control
  always returns to one place that decides what happens next.
* **Peer handoff**: the docs agent can hand a task straight to the SQL agent without a
  round-trip through the supervisor (the "handoff"/swarm idea in miniature).
* **Parallel fan-out**: `goto=["sql_agent", "docs_agent"]` runs both in the same super-step;
  reducers (`operator.add`) merge their outputs safely.
* **Guard rails**: a hop limit, unknown-agent handling, read-only SQL, and a human-approval
  `interrupt()` before any side effect.
* **Context isolation**: each worker sees only the question and its own task, not the whole
  conversation; the supervisor sees short worker reports, not raw tool output.

Every LLM call goes through `ailearn.llm.LLM`, so the tests run offline with `ScriptedLLM`.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .graph_agent import _clean_sql, validate_readonly_sql
from .llm import LLM
from .rag import RAGPipeline
from .structured import extract_json

FINISH = "FINISH"
DEFAULT_MAX_HOPS = 6

WORKERS: dict[str, str] = {
    "sql_agent": "answers questions that need numbers from warehouse tables (read-only SQL)",
    "docs_agent": "answers how-to / runbook / concept questions from the documentation index",
    "ops_agent": "performs operations (rerun a pipeline, grant access); always needs human approval",
}


class Report(TypedDict):
    agent: str
    content: str


class SupervisorState(TypedDict, total=False):
    question: str
    tasks: dict[str, str]                         # worker name -> instruction from the supervisor
    reports: Annotated[list[Report], operator.add]  # reducer: parallel workers append safely
    hops: int                                     # supervisor decisions so far
    pending_action: str                           # planned by ops_agent, awaiting approval
    answer: str
    trace: Annotated[list[str], operator.add]


SUPERVISOR_PROMPT = """You are the supervisor of a data-platform assistant team.
Workers:
{workers}

User request: {question}

Reports from workers so far:
{reports}

Decide the next step. Reply with ONLY a JSON object:
  {{"next": "<worker>" | ["<worker>", "<worker>"] | "FINISH",
    "task": "<instruction for the worker(s)>",
    "answer": "<final answer for the user, only when next is FINISH>"}}
Use a list only for independent sub-tasks that can run in parallel."""

SQL_PROMPT = """Write one read-only SQLite SELECT query for this task.
<schema>
{schema}
</schema>
{error_hint}Return only the SQL.
Task: {task}"""

DOCS_PROMPT = """Answer the task using only the context. If the task actually needs numbers from
warehouse tables, reply exactly: HANDOFF sql_agent: <instruction for the SQL agent>
<context>
{context}
</context>
<question>{task}</question>"""

OPS_PROMPT = "Describe, in one line, the exact operation to perform for: {task}"


def parse_decision(text: str) -> tuple[list[str], str, str]:
    """Parse the supervisor's JSON. Returns (next_workers, task, answer).

    Bad JSON is treated as FINISH with an honest fallback answer rather than crashing the run.
    """
    try:
        data = json.loads(extract_json(text))
    except (ValueError, TypeError):
        return [FINISH], "", "Sorry, the supervisor produced an unreadable decision."
    nxt = data.get("next", FINISH)
    nxt = [nxt] if isinstance(nxt, str) else list(nxt)
    return nxt or [FINISH], str(data.get("task", "")), str(data.get("answer", ""))


def build_supervisor(llm: LLM, conn, rag: RAGPipeline | None = None,
                     action_executor: Callable[[str], str] | None = None,
                     max_hops: int = DEFAULT_MAX_HOPS, checkpointer=None,
                     worker_llms: Optional[dict[str, LLM]] = None):
    """Build and compile the supervisor graph.

    `llm` drives the supervisor. `worker_llms` lets you give each worker its own (e.g. a cheaper)
    model; by default every worker shares `llm`. `conn` is a sqlite3/DB-API connection.
    """
    worker_llms = worker_llms or {}
    llm_for = {name: worker_llms.get(name, llm) for name in WORKERS}
    schema = "\n".join(r[0] for r in conn.execute(
        "select sql from sqlite_master where type='table'").fetchall())
    action_executor = action_executor or (lambda a: f"Executed: {a}")
    worker_list = "\n".join(f"- {k}: {v}" for k, v in WORKERS.items())

    def report(agent: str, content: str) -> Command:
        """Every worker ends the same way: append a short report and go back to the supervisor."""
        return Command(goto="supervisor",
                       update={"reports": [{"agent": agent, "content": content}],
                               "trace": [f"{agent}: {content}"]})

    # ------------------------------------------------------------------ supervisor
    def supervisor(state: SupervisorState) -> Command:
        hops = state.get("hops", 0)
        if hops >= max_hops:   # hard stop: never let agents ping-pong forever
            return Command(goto=END, update={
                "answer": f"Stopped after {max_hops} steps without finishing. Partial findings: "
                          + "; ".join(r["content"] for r in state.get("reports", [])),
                "trace": ["supervisor: hop limit reached"]})

        reports = "\n".join(f"- {r['agent']}: {r['content']}" for r in state.get("reports", [])) or "(none)"
        raw = llm.complete(SUPERVISOR_PROMPT.format(workers=worker_list, question=state["question"],
                                                    reports=reports))
        nxt, task, answer = parse_decision(raw)

        if FINISH in nxt:
            final = answer or "; ".join(r["content"] for r in state.get("reports", [])) or "No answer."
            return Command(goto=END, update={"answer": final, "hops": hops + 1,
                                             "trace": ["supervisor -> FINISH"]})
        unknown = [n for n in nxt if n not in WORKERS]
        if unknown:   # hallucinated worker name: record it and let the supervisor try again
            return Command(goto="supervisor", update={
                "hops": hops + 1,
                "reports": [{"agent": "system", "content": f"Unknown worker(s) {unknown}. "
                                                           f"Choose from {list(WORKERS)} or FINISH."}],
                "trace": [f"supervisor -> unknown {unknown}"]})
        return Command(goto=nxt if len(nxt) > 1 else nxt[0],
                       update={"tasks": {n: task for n in nxt}, "hops": hops + 1,
                               "trace": [f"supervisor -> {', '.join(nxt)}"]})

    # ------------------------------------------------------------------ workers
    def task_for(state: SupervisorState, agent: str) -> str:
        return state.get("tasks", {}).get(agent) or state["question"]

    def sql_agent(state: SupervisorState) -> Command:
        task, error = task_for(state, "sql_agent"), None
        for _ in range(2):   # one self-correction attempt, feeding the DB error back
            hint = f"The previous query failed with: {error}\nFix it.\n" if error else ""
            sql = _clean_sql(llm_for["sql_agent"].complete(SQL_PROMPT.format(schema=schema, task=task,
                                                                             error_hint=hint)))
            error = validate_readonly_sql(sql)
            if error:
                continue
            try:
                rows = conn.execute(sql).fetchmany(50)
                return report("sql_agent", f"{sql} -> {rows}")
            except Exception as e:  # noqa: BLE001 - errors go back to the model
                error = f"{type(e).__name__}: {e}"
        return report("sql_agent", f"FAILED: {error}")

    def docs_agent(state: SupervisorState) -> Command:
        task = task_for(state, "docs_agent")
        results = rag.retrieve(task) if rag else []
        ctx = "\n".join(f"[{i}] {r.text}" for i, r in enumerate(results, 1)) or "(no documents found)"
        out = llm_for["docs_agent"].complete(DOCS_PROMPT.format(context=ctx, task=task)).strip()
        if out.upper().startswith("HANDOFF SQL_AGENT:"):
            # Peer handoff: jump straight to the SQL agent with a new task (no supervisor hop).
            new_task = out.split(":", 1)[1].strip()
            return Command(goto="sql_agent", update={
                "tasks": {**state.get("tasks", {}), "sql_agent": new_task},
                "trace": [f"docs_agent -> handoff sql_agent: {new_task}"]})
        return report("docs_agent", out)

    def ops_agent(state: SupervisorState) -> Command:
        """Plan the operation, then hand over to the approval step.

        Planning and approval are separate nodes on purpose: when a graph resumes after
        `interrupt()`, the interrupted node re-runs from its first line. Keeping the LLM call
        out of that node means the plan is not regenerated (or re-billed) on resume.
        """
        action = llm_for["ops_agent"].complete(OPS_PROMPT.format(task=task_for(state, "ops_agent"))).strip()
        return Command(goto="ops_approval", update={"pending_action": action,
                                                    "trace": [f"ops_agent: planned {action}"]})

    def ops_approval(state: SupervisorState) -> Command:
        action = state["pending_action"]
        # Pause the whole graph and ask a human. Resume with Command(resume=True/False).
        approved = interrupt({"agent": "ops_agent", "action": action, "question": "Approve this action?"})
        if approved is True or str(approved).strip().lower() in {"yes", "y", "approve", "approved"}:
            return report("ops_agent", action_executor(action))
        return report("ops_agent", f"NOT executed (rejected by human): {action}")

    g = StateGraph(SupervisorState)
    # `destinations` only documents where Command can jump, so draw_mermaid() shows the edges.
    g.add_node("supervisor", supervisor, destinations=(*WORKERS, "supervisor", END))
    g.add_node("sql_agent", sql_agent, destinations=("supervisor",))
    g.add_node("docs_agent", docs_agent, destinations=("supervisor", "sql_agent"))
    g.add_node("ops_agent", ops_agent, destinations=("ops_approval",))
    g.add_node("ops_approval", ops_approval, destinations=("supervisor",))
    g.add_edge(START, "supervisor")
    return g.compile(checkpointer=checkpointer or MemorySaver())
