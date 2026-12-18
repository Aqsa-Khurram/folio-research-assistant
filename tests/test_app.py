"""Drives the real Streamlit app headlessly (no browser) with stand-in LLM and search."""
import pytest
import streamlit as st
from helpers import FakeLLM, Sources
from streamlit.testing.v1 import AppTest

import graph
from conftest import ROOT


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_DB", str(tmp_path / "ui.db"))
    holder = {}
    orig = graph.build_graph

    def patched(**kw):
        return orig(**holder["src"].kwargs(holder["llm"]), **kw)
    monkeypatch.setattr(graph, "build_graph", patched)

    def factory(llm=None):
        holder["llm"], holder["src"] = llm or FakeLLM(verify=["UNSUPPORTED: Claim | not in text", "UNSUPPORTED: Claim | still"]), Sources()
        st.cache_resource.clear()  # as if the app had just been (re)started
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    return factory


def ok(at):
    assert not at.exception, [e.message for e in at.exception]
    return at


def start(at, topic="federated learning"):
    at.sidebar.text_input(key="topic_in").set_value(topic).run()
    return ok(at.sidebar.button(key="start").click().run())


def test_full_session_flow_including_restart(make_app):
    at = ok(make_app())
    assert at.sidebar.button(key="start").disabled
    start(at)
    assert at.selectbox(key="style").options == ["APA 7th", "IEEE", "Chicago"]
    assert [b.label for b in at.button if b.key and b.key.startswith("sec_")] == ["1. Introduction"]
    assert any("Needs checking" in m.value for m in at.markdown)  # claim-check warnings are surfaced
    assert {"q1", "q2", "q3", "send_fb", "approve"} <= {b.key for b in at.button}

    ok(at.selectbox(key="style").select("APA 7th").run())
    ok(at.button(key="sec_0").click().run())
    ok(at.button(key="q1").click().run())
    assert at.text_area(key="fb").value == "add a conference paper"
    ok(at.button(key="send_fb").click().run())
    assert at.text_area(key="fb").value == "" and any("Revision 1/3" in c.value for c in at.caption)

    at2 = ok(make_app())  # restart: new process state, same database file
    [open_btn] = [b for b in at2.sidebar.button if b.key.startswith("open_")]
    assert "federated learning" in open_btn.label
    ok(open_btn.click().run())
    ok(at2.button(key="approve").click().run())
    assert any("Saved to" in s.value for s in at2.success)
    assert "✅" in [b for b in at2.sidebar.button if b.key.startswith("open_")][0].label


def test_failed_step_can_be_continued(make_app):
    base, boom = FakeLLM(verify=["NONE"]), {"n": 1}

    class Flaky:
        calls = base.calls

        def __call__(self, msgs):
            if "careful research writer" in msgs[0].content and boom["n"]:
                boom["n"] -= 1
                raise ConnectionError("network dropped")
            return base(msgs)

        @property
        def runnable(self):
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(self)
    at = ok(make_app(Flaky()))
    start(at, "flaky topic")
    assert any("network dropped" in e.value for e in at.error)
    assert "⏸️" in [b for b in at.sidebar.button if b.key.startswith("open_")][0].label
    ok(at.button(key="continue").click().run())
    assert not at.error and at.button(key="approve")


def test_bad_session_id_is_handled(make_app):
    at = ok(make_app())
    at.session_state["tid"] = "does-not-exist"
    ok(at.run())
    assert any("not found" in w.value for w in at.warning)
