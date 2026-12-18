import sqlite3

import pytest
from helpers import FakeLLM, Sources
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import graph as g

CFG = {"configurable": {"thread_id": "t"}}


def make(llm=None, src=None, **over):
    llm, src = llm or FakeLLM(), src or Sources()
    return g.build_graph(**src.kwargs(llm, **over)), llm, src


def state(app):
    return app.get_state(CFG).values


# ---------- finalize / checks ----------
def test_finalize_rebuilds_sources_and_flags_problems():
    res = [{"title": "Real A", "url": "http://a", "snippet": "ML is used in finance."},
           {"title": "Paper", "url": "https://doi.org/1", "snippet": "x", "kind": "Conference paper", "venue": "Proc", "year": "2024"}]
    body = ('# T\nUsed widely [1]. “ML is moving from experimental prototypes to mission critical use” [1]. Fake [9]. Paper [2].\n\n'
            '---\n\n## Sources\n[9] Invented. http://fake\n')
    out = g.finalize(body, res, claim_flags=["a | b"])
    assert "Invented" not in out and "http://fake" not in out
    assert "[1] Real A. http://a  (web page)" in out
    assert "(Conference paper · Proc · 2024)" in out
    assert "not available sources" in out and "Quoted text not found" in out and "**Claim check**" in out


def test_finalize_blocks_excluded_sources():
    res = [{"title": "W", "url": "http://w", "snippet": "s"}, {"title": "P", "url": "http://p", "snippet": "s", "kind": "Journal article"}]
    out = g.finalize("# T\nA [1]. B [2].", res, allowed={2})
    assert "[1] W" not in out and "[2] P" in out and "[1]" in out.split("Verification warnings")[1]


# ---------- the feedback loop ----------
def test_feedback_adds_sources_and_keeps_numbers_stable():
    app, llm, src = make()
    r = app.invoke({"topic": "FL"}, CFG)
    first = [x["title"] for x in state(app)["results"]]
    assert r["__interrupt__"][0].value["revisions"] == 0 and len(first) >= 4
    r = app.invoke(Command(resume="add more detail"), CFG)
    after = state(app)["results"]
    assert len(after) > len(first) and [x["title"] for x in after[:len(first)]] == first
    assert state(app)["revisions"] == 1 and "KEEP its structure" in llm.last_writer_prompt


def test_approve_saves_a_report(tmp_path):
    app, _, _ = make()
    app.invoke({"topic": "FL"}, CFG)
    r = app.invoke(Command(resume=""), CFG)
    assert (tmp_path / r["saved_to"]).read_text(encoding="utf-8").startswith("# Report on FL")


def test_revision_limit_saves_even_with_feedback():
    app, _, _ = make()
    app.invoke({"topic": "FL"}, CFG)
    for i in range(1, g.MAX_REVISIONS + 1):  # three revisions are allowed...
        r = app.invoke(Command(resume="more"), CFG)
        assert r["__interrupt__"][0].value["revisions"] == i
    r = app.invoke(Command(resume="even more"), CFG)  # ...the next resume saves, whatever it says
    assert "__interrupt__" not in r and r["saved_to"]


def test_scholarly_mode_skips_web_and_hides_web_sources():
    app, llm, src = make()
    app.invoke({"topic": "FL"}, CFG)
    web_before = len(src.web_calls)
    app.invoke(Command(resume="papers only, no web pages"), CFG)
    s = state(app)
    assert s["scholarly_only"] and len(src.web_calls) == web_before
    assert "Web r1" not in llm.last_writer_prompt and "Unavailable sources" in llm.last_writer_prompt
    assert sorted(set(src.scholar_calls[-4:])) == ["journal-article", "proceedings-article"]
    assert all(i not in g.allowed_numbers(s["results"], True, False) for i, r in enumerate(s["results"], 1) if not r.get("kind"))


def test_no_preprints_mode_stops_arxiv_and_hides_preprints():
    app, llm, src = make()
    app.invoke({"topic": "FL"}, CFG)
    papers_before = len(src.paper_calls)
    app.invoke(Command(resume="published only"), CFG)
    assert state(app)["no_preprints"] and len(src.paper_calls) == papers_before
    assert "Preprint r1" not in llm.last_writer_prompt


def test_source_cap(monkeypatch):
    monkeypatch.setattr(g, "MAX_SOURCES", 5)
    app, _, _ = make()
    app.invoke({"topic": "FL"}, CFG)
    app.invoke(Command(resume="more"), CFG)
    assert len(state(app)["results"]) == 5


def test_missing_abstracts_are_filled_from_openalex():
    class S(Sources):
        def scholar(self, q, n=3, work_type=None):
            return [{"title": "T " + q, "url": "https://doi.org/10.1/abc", "snippet": g.NO_ABSTRACT, "kind": "Journal article"}]
    app, _, _ = make(src=S(), abstract_fn=lambda dois: {"10.1/abc": "Filled abstract."})
    app.invoke({"topic": "FL"}, CFG)
    assert any(r["snippet"] == "Filled abstract." for r in state(app)["results"])


# ---------- claim check and repair ----------
@pytest.mark.parametrize("flags_after,kept", [(0, "Repaired"), (4, "Report on FL"), (1, "Report on FL")])
def test_repair_is_kept_only_if_it_helps(flags_after, kept):
    second = "\n".join(f"UNSUPPORTED: s{i} | x" for i in range(flags_after)) or "NONE"
    llm = FakeLLM(verify=["UNSUPPORTED: s | x", second])
    app, _, _ = make(llm)
    r = app.invoke({"topic": "FL"}, CFG)
    assert kept in r["__interrupt__"][0].value["draft"].splitlines()[0]
    assert llm.calls.count("repair") == 1


def test_verify_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("VERIFY_CLAIMS", "0")
    llm = FakeLLM()
    make(llm)[0].invoke({"topic": "FL"}, CFG)
    assert "verify" not in llm.calls


# ---------- resilience ----------
def test_rate_limit_is_retried_but_other_errors_are_not():
    base, boom = FakeLLM(), {"n": 1}

    def flaky(msgs):
        if "careful research writer" in msgs[0].content and boom["n"]:
            boom["n"] -= 1
            raise RuntimeError("Error code: 429 - rate limit reached")
        return base(msgs)
    app = g.build_graph(**Sources().kwargs(base, llm=RunnableLambda(flaky)))
    assert "__interrupt__" in app.invoke({"topic": "FL"}, CFG)

    def broken(msgs):
        raise ConnectionError("network down")
    app2 = g.build_graph(**Sources().kwargs(base, llm=RunnableLambda(broken)))
    with pytest.raises(ConnectionError):
        app2.invoke({"topic": "FL"}, {"configurable": {"thread_id": "u"}})


def test_search_failures_do_not_crash_the_run():
    class Down(Sources):
        def web(self, q):
            return []
    app, _, _ = make(src=Down(), scholar_fn=lambda q, **k: [], paper_fn=lambda q: [])
    r = app.invoke({"topic": "FL"}, CFG)
    assert "__interrupt__" in r and "no retrieved sources" in r["__interrupt__"][0].value["draft"]


def test_report_paths_never_overwrite_and_avoid_windows_names(tmp_path):
    assert g.report_path("con").name == "con-report.md" and g.report_path("???").name == "report.md"
    (tmp_path / "reports" / "my-topic.md").write_text("x")
    assert g.report_path("My Topic!").name == "my-topic-2.md"
    assert len(g.report_path("x" * 200).stem) <= 50


def test_session_survives_closing_and_reopening_the_database(tmp_path):
    db = str(tmp_path / "s.db")
    c1 = sqlite3.connect(db, check_same_thread=False)
    app1 = g.build_graph(checkpointer=SqliteSaver(c1), **Sources().kwargs(FakeLLM()))
    app1.invoke({"topic": "FL"}, CFG)
    c1.close()
    c2 = sqlite3.connect(db, check_same_thread=False)
    app2 = g.build_graph(checkpointer=SqliteSaver(c2), **Sources().kwargs(FakeLLM()))
    assert app2.get_state(CFG).next == ("human_review",)
    app2.invoke(Command(resume=""), CFG)
    assert app2.get_state(CFG).next == () and app2.get_state(CFG).values["saved_to"]
