"""Folio: Streamlit front end for the research assistant.

Run:  streamlit run app.py
Three panes like an editorial studio: outline + source library | manuscript sheet | evidence + drafting.
Sessions are saved in SQLite (sessions.db), so you can close the app mid-review and resume later.
"""
import contextlib
import io
import os
import sqlite3
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import folio_view as fv
from graph import MAX_REVISIONS, NO_ABSTRACT, allowed_numbers, build_graph, strip_sources

load_dotenv(override=True)
DB_PATH = os.getenv("RA_DB", "sessions.db")
PANE_H = 780

st.set_page_config(page_title="Folio · Research Assistant", page_icon="📜", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp, [data-testid="stSidebar"] {font-family:'Plus Jakarta Sans',system-ui,sans-serif}
h1,h2,h3,.fo-brand,.fo-st {font-family:Newsreader,Georgia,serif !important;font-weight:500}
[data-testid="stSidebar"] {border-right:1px solid #E4E0D8}
.fo-brand {font-size:30px;font-style:italic;color:#9A3412;margin-bottom:6px}
.fo-badge {font:500 11px 'JetBrains Mono',monospace;color:#52525B;border:1px solid #E4E0D8;padding:6px 9px;border-radius:3px;display:inline-block;margin-top:4px}
.fo-st {font-size:16px;line-height:1.3;margin-bottom:3px}.fo-meta {font-size:11.5px;color:#52525B;margin-bottom:6px}
.fo-tag {font:500 10.5px 'JetBrains Mono',monospace;color:#9A3412;background:#F6E7D8;padding:1px 6px;border-radius:3px}
.fo-quote {font:italic 15px/1.55 Newsreader,Georgia,serif;margin:2px 0 6px}
.fo-warn {background:#FFF7ED;border:1px solid #E4E0D8;border-left:3px solid #9A3412;padding:8px 10px;font-size:12.5px;margin-bottom:8px}
.stButton>button,.stDownloadButton>button,.stLinkButton>a {border-radius:3px;border:1px solid #E4E0D8;font-weight:500}
.stButton>button:hover,.stLinkButton>a:hover {border-color:#9A3412;color:#9A3412}
.stTabs [data-baseweb="tab"] {font-weight:500}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_app():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    saver = SqliteSaver(conn)
    return build_graph(checkpointer=saver), saver


try:
    app, saver = get_app()
except Exception as e:  # usually a missing/invalid API key in .env
    st.error(f"Could not start the assistant: {e}\n\nCheck your .env (API key and MODEL), then reload.")
    st.stop()


# ---------- helpers ----------
def cfg(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}}


def status_of(snap) -> str:
    if not snap.values:
        return "empty"
    if not snap.next:
        return "done"
    if tuple(snap.next) == ("human_review",):
        return "review"
    return "stalled"  # a step failed (e.g. rate limit) or the app was closed mid-run


ICONS = {"review": "📝", "done": "✅", "stalled": "⏸️", "empty": "❔"}


def list_sessions(limit: int = 25):
    latest = {}
    for tup in saver.list(None):  # newest checkpoints first
        latest.setdefault(tup.config["configurable"]["thread_id"], True)
        if len(latest) >= limit:
            break
    rows = []
    for tid in latest:
        snap = app.get_state(cfg(tid))
        rows.append((tid, snap.values.get("topic", "(untitled)"), status_of(snap)))
    return rows


def run_graph(tid: str, payload) -> None:
    """Run the graph until its next pause; keep its console notes as a visible log."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            app.invoke(payload, cfg(tid))
        st.session_state.pop("error", None)
    except Exception as e:
        st.session_state["error"] = f"{type(e).__name__}: {e}"
    logs = st.session_state.setdefault("logs", {})
    logs[tid] = logs.get(tid, "") + buf.getvalue()


def set_feedback(text: str) -> None:
    st.session_state["fb"] = text


def show_html(doc: str, height: int) -> None:
    """Embed the manuscript sheet. st.iframe is the current API; older Streamlit versions use components.html."""
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height, scrolling=True)


def card(html_inner: str, cls: str = "") -> None:
    st.markdown(f'<div class="{cls}">{html_inner}</div>', unsafe_allow_html=True)


# ---------- sidebar: sessions ----------
with st.sidebar:
    card("Folio", "fo-brand")
    topic = st.text_input("New research topic", key="topic_in", placeholder="e.g. federated learning in healthcare")
    if st.button("Start research", key="start", type="primary", disabled=not topic.strip()):
        new_tid = str(uuid.uuid4())
        with st.spinner("Planning, searching and drafting... (about a minute on free tiers)"):
            run_graph(new_tid, {"topic": topic.strip()})
        st.session_state["tid"] = new_tid
        st.rerun()
    st.subheader("Past sessions")
    sessions = list_sessions()
    if not sessions:
        st.caption("None yet.")
    for sid, stopic, sstatus in sessions:
        if st.button(f"{ICONS[sstatus]} {stopic[:36]}", key=f"open_{sid}", help=sstatus):
            st.session_state["tid"] = sid
            st.rerun()

# ---------- main ----------
tid = st.session_state.get("tid")
if not tid:
    st.title("Folio")
    st.write("Enter a topic in the sidebar, or reopen a past session. Folio searches the web, arXiv, Crossref and "
             "OpenAlex, writes a cited manuscript, and waits for your review.")
    st.stop()

snap = app.get_state(cfg(tid))
vals, state = snap.values, status_of(snap)
if state == "empty":
    st.warning("That session was not found.")
    st.stop()

revisions = vals.get("revisions", 0)
results = vals.get("results", [])
draft = vals.get("draft", "")
allowed = allowed_numbers(results, bool(vals.get("scholarly_only")), bool(vals.get("no_preprints")))
title0, secs = fv.prepare(strip_sources(draft)) if draft else ("", [])
flags, warns = fv.notes_of(draft)
order = fv.order_of(secs, results, allowed)

if st.session_state.get("error"):
    st.error(st.session_state["error"] + "\n\nYour progress is saved. Use Continue to retry the failed step.")
if state == "stalled":
    st.warning("This session stopped before reaching review (a step failed or the app was closed). "
               "Nothing is lost: continue from where it stopped.")
    if st.button("Continue", key="continue", type="primary"):
        with st.spinner("Continuing..."):
            run_graph(tid, None)
        st.rerun()
if not secs:
    st.stop()

# header: title, status, citation style, export
h1, h2, h3, h4 = st.columns([5, 2.4, 1.7, 2.1])
title = h1.text_input("Paper title", value=title0 or vals.get("topic", ""), key=f"title_{tid}", label_visibility="collapsed")
h2.markdown(f'<span class="fo-badge">Draft v{revisions + 1} · {fv.word_count(secs):,} words</span>', unsafe_allow_html=True)
style = h3.selectbox("Citation style", fv.STYLES, index=1, key="style", label_visibility="collapsed")
with h4.popover("Export LaTeX / BibTeX"):
    keys = fv.bib_keys(results, order)
    bib_txt = fv.bibtex(results, order, keys)
    st.download_button("BibTeX (.bib)", bib_txt, file_name="references.bib", mime="text/plain", key="dl_bib")
    st.download_button("LaTeX (.tex)", fv.latex(title, secs, results, allowed, style), file_name="paper.tex",
                       mime="text/plain", key="dl_tex")
    st.download_button("Report (.md)", draft, file_name="report.md", mime="text/markdown", key="dl_md")
    st.caption(f"{len(order)} cited source(s). Citation style: {style} → \\bibliographystyle{{{fv.BST[style]}}}")
    st.code(bib_txt[:1400] or "No citations yet.", language="bibtex")
flag_names = [n for n, on in (("web pages excluded", vals.get("scholarly_only")), ("preprints excluded", vals.get("no_preprints"))) if on]
st.caption(f"Status: {state} · Revision {revisions}/{MAX_REVISIONS}" + (f" · {', '.join(flag_names)}" if flag_names else ""))

left, center, right = st.columns([1.15, 2.6, 1.35], gap="medium")

# left rail: outline and source library
with left:
    t_out, t_lib = st.tabs(["Paper Outline", "Source Library"])
    focus_key = f"focus_{tid}"
    with t_out:
        with st.container(height=PANE_H, border=False):
            info = fv.outline(secs, results, allowed)
            if st.button("Show whole manuscript", key="focus_all"):
                st.session_state[focus_key] = None
            for i, o in enumerate(info):
                if st.button(f"{i + 1}. {o['title'][:34]}", key=f"sec_{i}", help=f"{o['words']} words · {o['cites']} sources"):
                    st.session_state[focus_key] = i
                st.caption(f"{o['words']} words · {o['cites']} cited")
    with t_lib:
        with st.container(height=PANE_H, border=False):
            for n, r in enumerate(results, 1):
                if n not in allowed:
                    continue
                with st.container(border=True):
                    meta = " · ".join(x for x in (fv.short_author(r), str(r.get("year") or ""), r.get("venue") or "") if x)
                    tag = f'<span class="fo-tag">{fv.esc(r.get("kind") or "web page")}</span>' + (' <span class="fo-tag">✓ cited</span>' if n in order else "")
                    card(f'<div class="fo-st">{fv.esc(r["title"])}</div><div class="fo-meta">{fv.esc(meta)}</div>{tag}')
                    if r["snippet"] != NO_ABSTRACT:
                        st.caption(r["snippet"][:190] + ("…" if len(r["snippet"]) > 190 else ""))
                    st.link_button("Open source", fv.safe_url(r["url"]))

# center: the manuscript sheet
with center:
    show_html(fv.sheet_html(title, secs, results, allowed, style, st.session_state.get(focus_key)), PANE_H)

# right rail: evidence and drafting assistant
with right:
    t_ev, t_dr = st.tabs(["Evidence & Claims", "Drafting Assistant"])
    with t_ev:
        with st.container(height=PANE_H, border=False):
            if flags or warns:
                st.markdown("**Needs checking**")
                for f in flags + warns:
                    card("⚠ " + fv.esc(f), "fo-warn")
            st.markdown("**Cited evidence**")
            st.caption("Text below is what the assistant actually read: the retrieved abstract or snippet.")
            for n in order:
                r = results[n - 1]
                q = "Title-only record: no abstract was available." if r["snippet"] == NO_ABSTRACT else "“" + r["snippet"][:260] + ("…" if len(r["snippet"]) > 260 else "") + "”"
                with st.container(border=True):
                    card(f'<div class="fo-quote">{fv.esc(q)}</div><div class="fo-meta">[{n}] {fv.esc(fv.short_author(r))}, {fv.esc(r.get("year") or "n.d.")} · {fv.esc(r.get("kind") or "web page")}</div>')
                    st.link_button("Open ↗", fv.safe_url(r["url"]))
            if not order:
                st.caption("No citations in the draft yet.")
    with t_dr:
        with st.container(height=PANE_H, border=False):
            if state == "review":
                if st.session_state.pop("_clear_fb", False):
                    st.session_state["fb"] = ""
                if revisions >= MAX_REVISIONS:
                    st.info("Revision limit reached. Approve to save this version.")
                else:
                    st.markdown("**Quick requests**")
                    st.button("Add a conference paper", key="q1", on_click=set_feedback, args=("add a conference paper",))
                    st.button("Papers only, no web pages", key="q2", on_click=set_feedback, args=("papers only, no web pages",))
                    st.button("Published only, no preprints", key="q3", on_click=set_feedback, args=("published only, no preprints",))
                    fb = st.text_area("Or ask in your own words (this triggers new searches)", key="fb", height=100)
                    if st.button("Send and revise", key="send_fb", type="primary", disabled=not fb.strip()):
                        with st.spinner("Searching again and revising..."):
                            run_graph(tid, Command(resume=fb.strip()))
                        st.session_state["_clear_fb"] = True
                        st.rerun()
                if st.button("Approve and save", key="approve"):
                    with st.spinner("Saving..."):
                        run_graph(tid, Command(resume=""))
                    st.rerun()
            elif state == "done":
                st.success(f"Saved to {vals.get('saved_to', 'report.md')}")
                st.caption("Use Export (top right) for BibTeX, LaTeX and the Markdown report.")
            log = st.session_state.get("logs", {}).get(tid, "").strip()
            if log:
                with st.expander("Run log (search and check notes)"):
                    st.code(log)
