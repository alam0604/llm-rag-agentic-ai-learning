"""Offline tests for the multi-agent supervisor (src/ailearn/supervisor.py). No network, no keys."""
import json
import sqlite3

import pytest

pytest.importorskip("langgraph")

from langgraph.types import Command  # noqa: E402

from ailearn.llm import ScriptedLLM  # noqa: E402
from ailearn.rag import RAGPipeline  # noqa: E402
from ailearn.supervisor import WORKERS, build_supervisor, parse_decision  # noqa: E402


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.executescript("""
        create table gold_daily_sales(sale_date text, region text, revenue real);
        insert into gold_daily_sales values ('2026-11-01','north',100),('2026-11-01','south',40),
                                            ('2026-11-02','north',50),('2026-11-02','south',60);
    """)
    return c


@pytest.fixture
def rag(docs):
    r = RAGPipeline(top_k=1)
    r.add_documents(docs)
    return r


def cfg(thread="s1"):
    return {"configurable": {"thread_id": thread}}


def decide(next_, task="", answer=""):
    return json.dumps({"next": next_, "task": task, "answer": answer})


def test_parse_decision_variants():
    assert parse_decision('```json\n{"next": "sql_agent", "task": "t"}\n```') == (["sql_agent"], "t", "")
    assert parse_decision('{"next": ["sql_agent", "docs_agent"]}')[0] == ["sql_agent", "docs_agent"]
    nxt, _, answer = parse_decision("I think we should use SQL")          # not JSON at all
    assert nxt == ["FINISH"] and "unreadable" in answer


def test_routes_to_sql_then_finishes(conn):
    llm = ScriptedLLM([
        decide("sql_agent", task="total revenue by region"),
        "select region, sum(revenue) from gold_daily_sales group by region order by 2 desc",
        decide("FINISH", answer="North leads with 150."),
    ])
    out = build_supervisor(llm, conn).invoke({"question": "Which region sells most?"}, cfg())
    assert out["answer"] == "North leads with 150."
    assert out["reports"][0]["agent"] == "sql_agent" and "('north', 150.0)" in out["reports"][0]["content"]
    assert out["hops"] == 2
    assert out["trace"][0] == "supervisor -> sql_agent"
    assert "('north', 150.0)" in llm.calls[2]       # the supervisor saw the worker's report


def test_sql_agent_self_corrects_then_reports(conn):
    llm = ScriptedLLM([
        decide("sql_agent", task="total revenue"),
        "select sum(amount) from gold_daily_sales",       # bad column -> DB error
        "select sum(revenue) from gold_daily_sales",      # fixed
        decide("FINISH", answer="250"),
    ])
    out = build_supervisor(llm, conn).invoke({"question": "total revenue?"}, cfg())
    assert "[(250.0,)]" in out["reports"][0]["content"]
    assert "previous query failed" in llm.calls[2].lower()


def test_destructive_sql_never_runs(conn):
    llm = ScriptedLLM([decide("sql_agent", task="clean up"), "drop table gold_daily_sales",
                       "delete from gold_daily_sales", decide("FINISH", answer="Could not do that.")])
    out = build_supervisor(llm, conn).invoke({"question": "wipe the sales table"}, cfg())
    assert out["reports"][0]["content"].startswith("FAILED")
    assert conn.execute("select count(*) from gold_daily_sales").fetchone()[0] == 4


def test_docs_agent_answers_from_rag(conn, rag):
    llm = ScriptedLLM([decide("docs_agent", task="What does the gold layer hold?"),
                       "Gold holds business-level aggregates. [1]",
                       decide("FINISH", answer="Business-level aggregates.")])
    out = build_supervisor(llm, conn, rag=rag).invoke({"question": "gold layer?"}, cfg())
    assert out["reports"] == [{"agent": "docs_agent", "content": "Gold holds business-level aggregates. [1]"}]
    assert "Gold holds business-level aggregates" in llm.calls[1]   # retrieved context reached the worker


def test_docs_agent_hands_off_directly_to_sql(conn, rag):
    llm = ScriptedLLM([
        decide("docs_agent", task="how much revenue did north make?"),
        "HANDOFF sql_agent: sum revenue for region north",           # peer handoff
        "select sum(revenue) from gold_daily_sales where region='north'",
        decide("FINISH", answer="North made 150."),
    ])
    out = build_supervisor(llm, conn, rag=rag).invoke({"question": "north revenue?"}, cfg())
    assert out["trace"][:2] == ["supervisor -> docs_agent",
                                "docs_agent -> handoff sql_agent: sum revenue for region north"]
    assert out["reports"][0]["agent"] == "sql_agent" and "150.0" in out["reports"][0]["content"]
    assert out["hops"] == 2                      # handoff did NOT cost a supervisor hop
    assert "sum revenue for region north" in llm.calls[2]


def test_parallel_fan_out_merges_reports(conn, rag):
    workers = {"sql_agent": ScriptedLLM(["select count(*) from gold_daily_sales"]),
               "docs_agent": ScriptedLLM(["Bronze holds raw ingested data. [1]"])}
    sup = ScriptedLLM([decide(["sql_agent", "docs_agent"], task="row count; what is bronze"),
                       decide("FINISH", answer="4 rows; bronze is raw data.")])
    out = build_supervisor(sup, conn, rag=rag, worker_llms=workers).invoke(
        {"question": "How many sales rows, and what is bronze?"}, cfg())
    assert sorted(r["agent"] for r in out["reports"]) == ["docs_agent", "sql_agent"]   # reducer kept both
    assert out["hops"] == 2 and len(sup.calls) == 2   # supervisor ran once after both workers finished
    assert "[(4,)]" in sup.calls[1] and "Bronze holds raw" in sup.calls[1]


def test_ops_agent_waits_for_approval_then_executes(conn):
    executed = []
    llm = ScriptedLLM([decide("ops_agent", task="rerun nightly_sales"), "Rerun pipeline nightly_sales",
                       decide("FINISH", answer="Pipeline rerun started.")])
    app = build_supervisor(llm, conn, action_executor=lambda a: executed.append(a) or f"OK: {a}")
    first = app.invoke({"question": "please rerun nightly_sales"}, cfg("ops1"))
    assert first["__interrupt__"][0].value["action"] == "Rerun pipeline nightly_sales"
    assert executed == []                                            # nothing ran before approval
    out = app.invoke(Command(resume=True), cfg("ops1"))
    assert executed == ["Rerun pipeline nightly_sales"]
    assert out["answer"] == "Pipeline rerun started."
    assert len(llm.calls) == 3                                       # plan was NOT regenerated on resume


def test_ops_agent_rejection_is_reported(conn):
    executed = []
    llm = ScriptedLLM([decide("ops_agent", task="grant access"), "Grant SELECT on gold to bob",
                       decide("FINISH", answer="Not done: rejected.")])
    app = build_supervisor(llm, conn, action_executor=executed.append)
    app.invoke({"question": "give bob access"}, cfg("ops2"))
    out = app.invoke(Command(resume="no"), cfg("ops2"))
    assert executed == [] and out["reports"][0]["content"].startswith("NOT executed")


def test_unknown_worker_is_corrected(conn):
    llm = ScriptedLLM([decide("spark_agent", task="x"),           # hallucinated worker
                       decide("FINISH", answer="done")])
    out = build_supervisor(llm, conn).invoke({"question": "q"}, cfg())
    assert out["answer"] == "done"
    assert "Unknown worker" in llm.calls[1] and "sql_agent" in llm.calls[1]


def test_hop_limit_stops_ping_pong(conn):
    llm = ScriptedLLM([decide("sql_agent", task="t"), "select 1"] * 5)
    out = build_supervisor(llm, conn, max_hops=2).invoke({"question": "loop forever"}, cfg())
    assert out["answer"].startswith("Stopped after 2 steps")
    assert out["trace"][-1] == "supervisor: hop limit reached"


def test_graph_shape_declares_all_handoffs(conn):
    g = build_supervisor(ScriptedLLM([]), conn).get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    for w in WORKERS:
        assert ("supervisor", w) in edges
    assert ("docs_agent", "sql_agent") in edges and ("ops_agent", "ops_approval") in edges
