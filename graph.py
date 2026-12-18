"""Research assistant graph.

START -> plan_queries -> search -> write_draft -> human_review -+-> save -> END
              ^                                                 |
              +---------------- feedback ----------------------+

Free sources, no API keys:
  - web search (ddgs, with backend fallback)
  - arXiv API       (preprints)
  - Crossref API    (REAL record type + venue: conference paper vs journal article)
  - OpenAlex API    (fills in missing abstracts for Crossref records, by DOI)
Design rules:
  - Sources ACCUMULATE across revisions; existing citation numbers stay stable.
  - The Sources section is built by code from retrieved records, never by the LLM.
  - A source is only called a "conference paper" etc. if its record says so.
  - Feedback can switch modes: "no web pages / papers only" and "published / peer-reviewed only".
  - After drafting, an automated claim check runs; flagged sentences get one automatic repair pass.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

MAX_REVISIONS = 3
MAX_SOURCES = 30      # total sources kept across all revisions
NEW_WEB = 6           # new web results added per search round
NEW_PAPERS = 3        # new arXiv preprints per round (reserved slots)
NEW_SCHOLAR = 5       # new Crossref records per round (reserved slots)
NEW_PAPERS_SCHOLARLY = 4   # slots when web pages are rejected
NEW_SCHOLAR_SCHOLARLY = 8
TITLE_MAX = 120
SNIPPET_MAX = 350          # web results
SNIPPET_MAX_TYPED = 500    # records with a real type (papers): abstracts matter more
NO_ABSTRACT = "(no abstract in the record)"
APPROVE_WORDS = {"", "y", "yes", "ok", "approve", "approved", "looks good", "lgtm"}


class State(TypedDict, total=False):
    topic: str
    queries: List[str]
    results: List[dict]
    draft: str
    feedback: str
    approved: bool
    revisions: int
    saved_to: str
    scholarly_only: bool   # reviewer rejected web pages; persists for later rounds
    no_preprints: bool     # reviewer wants published / peer-reviewed work only; persists


# ---------- free LLM providers ----------
def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=os.getenv("MODEL", "openai/gpt-oss-120b"), temperature=0.3)
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise RuntimeError("Gemini needs an extra package: pip install -r requirements-gemini.txt") from e
        return ChatGoogleGenerativeAI(model=os.getenv("MODEL", "gemini-2.5-flash"), temperature=0.3)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def _http_get(url: str, timeout: int = 15) -> str:
    ua = "ResearchAssistant/1.0 (learning project)"
    mailto = os.getenv("CROSSREF_MAILTO")
    if mailto:
        ua = f"ResearchAssistant/1.0 (mailto:{mailto})"
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def _strip_operators(query: str) -> List[str]:
    q = re.sub(r"site:\S+|filetype:\S+|\bpdf\b", " ", query, flags=re.I)
    return re.findall(r"[A-Za-z0-9\-]+", q)


# ---------- web search ----------
WEB_BACKENDS = ["duckduckgo", "bing", "yahoo", "mojeek", "brave"]


def ddg_search(query: str, n: int = 4) -> List[dict]:
    """Free web search via ddgs, with backend fallback. No API key."""
    try:
        from ddgs import DDGS
    except ImportError:
        print("  [ddgs not installed: pip install ddgs]")
        return []
    last_err = None
    for backend in WEB_BACKENDS:
        try:
            hits = DDGS().text(query, max_results=n, backend=backend) or []
            if hits:
                return [{"title": h.get("title", ""), "url": h.get("href", ""),
                         "snippet": h.get("body", "")} for h in hits]
        except Exception as e:
            last_err = e
    print(f"  [web search found nothing for '{query}' ({type(last_err).__name__ if last_err else 'no results'})]")
    return []


# ---------- arXiv: preprints ----------
_ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
_last_arxiv_call = [0.0]


def parse_arxiv(xml_text: str) -> List[dict]:
    out = []
    root = ET.fromstring(xml_text)

    def clean(s):
        return " ".join((s or "").split())
    for e in root.findall("a:entry", _ARXIV_NS):
        title = clean(e.findtext("a:title", "", _ARXIV_NS))
        summary = clean(e.findtext("a:summary", "", _ARXIV_NS))
        url = clean(e.findtext("a:id", "", _ARXIV_NS))
        comment = clean(e.findtext("x:comment", "", _ARXIV_NS))  # sometimes "Accepted to ICML 2023"
        year = clean(e.findtext("a:published", "", _ARXIV_NS))[:4]
        authors = []
        for a in e.findall("a:author", _ARXIV_NS):
            nm = clean(a.findtext("a:name", "", _ARXIV_NS)).split()
            if nm:
                authors.append(f"{nm[-1]}, {' '.join(nm[:-1])}".strip(", "))
        note = f"[author comment: {comment}] " if comment else ""
        if title and url:
            out.append({"title": title, "url": url, "snippet": note + summary[:SNIPPET_MAX_TYPED],
                        "kind": "Preprint (arXiv, not peer reviewed)", "venue": "arXiv", "year": year,
                        "authors": authors[:8]})
    return out


def arxiv_search(query: str, n: int = 3) -> List[dict]:
    words = _strip_operators(query)[:6]
    if not words:
        return []
    params = urllib.parse.urlencode({
        "search_query": " AND ".join(f"all:{w}" for w in words),
        "max_results": n, "sortBy": "relevance",
    })
    wait = 3.0 - (time.time() - _last_arxiv_call[0])  # arXiv asks for >=3s between calls
    if wait > 0:
        time.sleep(wait)
    try:
        _last_arxiv_call[0] = time.time()
        return parse_arxiv(_http_get(f"https://export.arxiv.org/api/query?{params}"))
    except Exception as e:
        print(f"  [arXiv search failed: {type(e).__name__}]")
        return []


# ---------- Crossref: records with a real type + venue ----------
CROSSREF_KINDS = {
    "proceedings-article": "Conference paper",
    "journal-article": "Journal article",
    "posted-content": "Preprint",
    "book-chapter": "Book chapter",
    "report": "Report",
    "dissertation": "Thesis",
}


def parse_crossref(json_text: str, n: int = 3) -> List[dict]:
    items = json.loads(json_text).get("message", {}).get("items", [])
    out = []
    for it in items:
        title = " ".join((it.get("title") or [""])[0].split())
        doi = it.get("DOI", "")
        if not title or not doi:
            continue
        kind = CROSSREF_KINDS.get(it.get("type", ""), it.get("type", "unknown"))
        venue = (it.get("container-title") or [""])[0] or (it.get("event") or {}).get("name", "")
        parts = (it.get("issued") or {}).get("date-parts") or [[None]]
        year = str(parts[0][0]) if parts and parts[0] and parts[0][0] else ""
        abstract = " ".join(re.sub(r"<[^>]+>", " ", it.get("abstract", "")).split())
        authors = []
        for a in (it.get("author") or [])[:8]:
            fam, giv = (a.get("family") or "").strip(), (a.get("given") or "").strip()
            if fam:
                authors.append(f"{fam}, {giv}".strip(", "))
            elif a.get("name"):
                authors.append(a["name"].strip())
        out.append({"title": title, "url": f"https://doi.org/{doi}",
                    "snippet": abstract[:SNIPPET_MAX_TYPED] if abstract else NO_ABSTRACT,
                    "kind": kind, "venue": " ".join(venue.split()), "year": year,
                    "authors": authors, "_has_abs": bool(abstract)})
    out.sort(key=lambda r: not r["_has_abs"])  # prefer records with abstracts (stable sort)
    for r in out:
        r.pop("_has_abs")
    return out[:n]


def crossref_search(query: str, n: int = 3, work_type: Optional[str] = None) -> List[dict]:
    """work_type: 'proceedings-article' (conference), 'journal-article', or None (any)."""
    words = _strip_operators(query)[:10]
    if not words:
        return []
    params = {"query": " ".join(words), "rows": n * 3}
    if work_type:
        params["filter"] = f"type:{work_type}"
    try:
        return parse_crossref(_http_get("https://api.crossref.org/works?" + urllib.parse.urlencode(params)), n)
    except Exception as e:
        print(f"  [Crossref search failed: {type(e).__name__}]")
        return []


# ---------- OpenAlex: fill in missing abstracts by DOI ----------
def rebuild_abstract(inverted: Optional[dict]) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put them back in order."""
    if not inverted:
        return ""
    pos = {}
    for word, idxs in inverted.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def parse_openalex(json_text: str) -> Dict[str, str]:
    out = {}
    for w in json.loads(json_text).get("results", []):
        doi = (w.get("doi") or "").lower().replace("https://doi.org/", "")
        text = rebuild_abstract(w.get("abstract_inverted_index"))
        if doi and text:
            out[doi] = text
    return out


def openalex_abstracts(dois: List[str]) -> Dict[str, str]:
    """DOI -> abstract text. Free, no key. Returns {} on any failure (never breaks a run)."""
    dois = [d.strip() for d in dois if d and d.strip()][:50]
    if not dois:
        return {}
    params = {"filter": "doi:" + "|".join("https://doi.org/" + d for d in dois),
              "per-page": 50, "select": "doi,abstract_inverted_index"}
    if os.getenv("CROSSREF_MAILTO"):
        params["mailto"] = os.getenv("CROSSREF_MAILTO")
    try:
        return parse_openalex(_http_get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    except Exception as e:
        print(f"  [OpenAlex abstract lookup failed: {type(e).__name__}]")
        return {}


# ---------- feedback intent ----------
def wanted_type(feedback: str) -> Optional[str]:
    """Reviewer feedback -> Crossref type filter."""
    f = (feedback or "").lower()
    if re.search(r"conference|proceedings|symposium|workshop", f):
        return "proceedings-article"
    if re.search(r"journal|transactions", f):
        return "journal-article"
    return None


def wants_scholarly_only(feedback: str) -> bool:
    """True if the reviewer rejects web pages / asks for papers only."""
    f = (feedback or "").lower()
    neg = r"(?:no|not|without|exclud\w*|avoid\w*|remov\w*|drop\w*|skip\w*|don'?t|never|ignor\w*)"
    pages = r"(?:web ?pages?|web ?sites?|blogs?|web sources?|web results?)"
    if re.search(neg + r"\b.{0,30}" + pages, f):
        return True
    scholar = (r"(?:research ?papers?|conference papers?|journal articles?|papers?|scholarly|academic|"
               r"peer[- ]reviewed|journals?|publications?)")
    only = r"(?:only|just|solely|exclusively)"
    # "only use research papers", "only papers", "just peer-reviewed sources"
    if re.search(r"\b" + only + r"\s+(?:(?:use|using|include|including|cite|citing|have|want|keep|rely on|from|with|get)\s+)?"
                 r"(?:\w+\s+){0,2}" + scholar, f):
        return True
    # "papers only", "journal articles only"
    return bool(re.search(r"\b" + scholar + r"\W{0,3}(?:\w+\s+){0,2}\b" + only + r"\b", f))


def wants_no_preprints(feedback: str) -> bool:
    """True if the reviewer wants published / peer-reviewed work (tolerates the typo 'pulished')."""
    f = (feedback or "").lower()
    return bool(re.search(r"\bpu\w{0,2}lish\w*|peer[- ]?review\w*"
                          r"|(?:no|not|without|exclud\w*|avoid\w*)\b.{0,20}(?:preprints?|arxiv)", f))


# ---------- junk-record filter ----------
BLOCKED_VENUES = ["peer-reviewed academic research journals"]  # generic, unverifiable "journal" names


def is_suspect(r: dict) -> bool:
    """Crossref accepts anyone's metadata, so some records are junk. Drop the obvious ones.

    Extra rules from .env:  BLOCK_VENUES=name1,name2   MIN_YEAR=2016
    """
    venue = (r.get("venue") or "").lower()
    extra = [v.strip().lower() for v in os.getenv("BLOCK_VENUES", "").split(",") if v.strip()]
    if any(b in venue for b in BLOCKED_VENUES + extra):
        return True
    try:
        min_year = int(os.getenv("MIN_YEAR", "0"))
    except ValueError:
        min_year = 0
    year = str(r.get("year") or "")
    return bool(min_year and year.isdigit() and int(year) < min_year)


def strip_label(text: str) -> str:
    """Remove a leading 'Report:' style label the model sometimes echoes back."""
    return re.sub(r"^\s*(?:corrected |revised |fixed |updated )?report\s*:?[ \t]*\n+", "", text, flags=re.I)


# ---------- result cleaning ----------
def clean_result(r: dict) -> dict:
    """Collapse whitespace, cap lengths, and un-glue titles that search engines merged."""
    title = " ".join((r.get("title") or "").split())
    glued = re.split(r"\.{2,}(?=[A-Za-z])", title)  # "...Healthcare federated..." = two titles glued
    if len(glued) > 1:
        title = glued[0].rstrip(" .") + "…"
    if len(title) > TITLE_MAX:
        title = title[:TITLE_MAX - 1].rstrip() + "…"
    cap = SNIPPET_MAX_TYPED if r.get("kind") else SNIPPET_MAX
    out = {"title": title, "url": (r.get("url") or "").strip(),
           "snippet": " ".join((r.get("snippet") or "").split())[:cap]}
    for k in ("kind", "venue", "year"):
        if r.get(k):
            out[k] = str(r[k])[:160 if k == "venue" else 100]
    if isinstance(r.get("authors"), list) and r["authors"]:
        out["authors"] = [str(a)[:70] for a in r["authors"][:8]]
    return out


def url_key(url: str) -> str:
    """Dedup key: ignore case, trailing slash, and arXiv version suffix (v1, v2...)."""
    u = url.strip().lower().rstrip("/")
    if "arxiv.org" in u:
        u = re.sub(r"v\d+$", "", u)
    return u


def type_label(r: dict) -> str:
    bits = [r.get("kind"), r.get("venue"), r.get("year")]
    return " · ".join(b for b in bits if b)


def fmt_source(i: int, r: dict) -> str:
    meta = type_label(r)
    head = f"[{i}] {r['title']} ({r['url']})\n    type: {meta if meta else 'web page (type unknown)'}\n"
    if r["snippet"] == NO_ABSTRACT:
        return head + ("    TITLE-ONLY RECORD (no abstract available): you may mention it as an example of work "
                       "on its title's topic, but make NO claim about its findings, methods or conclusions.")
    return head + f"    {r['snippet']}"


# ---------- anti-hallucination post-processing ----------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def unsupported_quotes(body: str, results: List[dict]) -> List[str]:
    corpus = _norm(" ".join(r["title"] + " " + r["snippet"] for r in results))
    quotes = re.findall(r"[“\"]([^”\"\n]{25,})[”\"]", body)
    return [q for q in quotes if _norm(q) not in corpus]


def tidy(text: str) -> str:
    """Fix small model typos like 'preprintt' and '((preprint)'."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"preprint{2,}", "preprint", line, flags=re.I)
        line = line.replace("((preprint)", "(preprint)")
        if line.count(")") > line.count("("):
            line = line.replace("(preprint))", "(preprint)")
        out.append(line)
    return "\n".join(out)


def strip_sources(body: str) -> str:
    body = re.split(r"\n#{1,6}\s*(?:\*\*)?Sources?(?:\*\*)?\s*:?\s*\n", body, maxsplit=1, flags=re.I)[0]
    return re.sub(r"\n-{3,}\s*$", "", body.rstrip()).rstrip()


def cited_numbers(body: str) -> List[int]:
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", body)
    return sorted({int(n) for g in groups for n in re.split(r"\s*,\s*", g)})


def finalize(body: str, results: List[dict], allowed=None, claim_flags=None) -> str:
    """Drop any LLM-written Sources list; rebuild it from real retrieved records.

    allowed: set of source numbers the writer was allowed to use (others were excluded).
    claim_flags: sentences an automated check could not match to their cited source text.
    """
    body = tidy(strip_sources(body))
    allowed = set(allowed) if allowed is not None else set(range(1, len(results) + 1))
    cited = cited_numbers(body)
    valid = [n for n in cited if n in allowed]
    invalid = [n for n in cited if n not in allowed]

    lines = ["", "", "---", "", "## Sources", ""]
    for n in valid:
        r = results[n - 1]
        label = type_label(r)
        lines.append(f"[{n}] {r['title']}. {r['url']}" + (f"  ({label})" if label else "  (web page)"))
    if not valid:
        lines.append("(no retrieved sources were cited)")

    notes = []
    if invalid:
        notes.append(f"Citation number(s) {invalid} are not available sources (missing or excluded by your feedback); "
                     "treat those claims as unsupported.")
    bad_q = unsupported_quotes(body, results)
    if bad_q:
        notes.append("Quoted text not found in the retrieved source snippets (may not be verbatim): "
                     + "; ".join(f"“{q[:70]}…”" for q in bad_q))
    if notes:
        lines += ["", "> **Verification warnings:** " + " ".join(notes)]
    if claim_flags:
        lines += ["", "> **Claim check** (automated, done by the same free model, so it can be wrong; "
                      "these sentences may still go beyond what the cited source text says):"]
        lines += [f"> - {f}" for f in claim_flags]
    return body + "\n".join(lines) + "\n"


def verify_claims(ask, body: str, results: List[dict], allowed) -> List[str]:
    """Second pass: ask the model which cited sentences the cited source text does NOT support."""
    nums = [n for n in cited_numbers(body) if n in allowed and 1 <= n <= len(results)]
    if not nums:
        return []
    src = "\n".join(
        f"[{n}] {results[n-1]['title']} | {type_label(results[n-1]) or 'web page'} | {results[n-1]['snippet']}"
        for n in nums)
    system = (
        "You are a strict fact-checker. You receive a report and the ONLY source text available for each "
        "citation number. For every sentence that carries a citation, decide whether the cited source text "
        "states or directly implies the claim. A sentence is SUPPORTED if it is a fair paraphrase or direct "
        "implication of the source text, including the source's own stated motivation or background. "
        "Flag ONLY sentences that add specifics the text does not contain (numbers, results, named methods, "
        "settings, comparisons, deployments) or that contradict it. Output one line per UNSUPPORTED "
        "sentence, exactly in the form:\n"
        "UNSUPPORTED: <first 12 words of the sentence> | <short reason>\n"
        "If every claim is supported, output exactly: NONE"
    )
    try:
        text = ask(system, f"Report:\n{body}\n\nSource text:\n{src}")
    except Exception as e:
        print(f"  [claim check skipped: {type(e).__name__}]")
        return []
    flags = [re.sub(r"^unsupported:\s*", "", ln.strip(), flags=re.I)
             for ln in text.splitlines() if ln.strip().lower().startswith("unsupported")]
    return flags[:8]


def repair_report(ask, body: str, flags: List[str], results: List[dict], allowed) -> str:
    """One automatic repair pass: delete or soften the flagged sentences."""
    nums = [n for n in cited_numbers(body) if n in allowed and 1 <= n <= len(results)]
    src = "\n".join(fmt_source(n, results[n - 1]) for n in nums)
    system = (
        "You are a careful editor. Fix a research report so that every cited claim is supported by the "
        "provided source text. For each flagged sentence: delete it, or rewrite it to state only what the "
        "cited source text says. For a title-only record, mention the work by title/venue/year and make no "
        "claim about its findings. Keep all other content and the citation numbers exactly as they are. "
        "Add no new claims, no new sources, and no Sources section. Output the full corrected report only."
    )
    user = (f"Report:\n{body}\n\nSource text:\n{src}\n\nFlagged sentences (not supported by the cited text):\n"
            + "\n".join(f"- {f}" for f in flags))
    return strip_label(ask(system, user))


_WIN_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def report_path(topic: str, folder: str = "reports") -> Path:
    """A fresh, safe file path for a report: never overwrites, and avoids Windows reserved names."""
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:50] or "report"
    if slug in _WIN_RESERVED:
        slug += "-report"
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    path, i = out / f"{slug}.md", 2
    while path.exists():
        path = out / f"{slug}-{i}.md"
        i += 1
    return path


def allowed_numbers(results: List[dict], scholarly: bool, no_pre: bool) -> set:
    """Source numbers the writer may cite, given the reviewer's feedback modes."""
    ok = set()
    for i, r in enumerate(results, 1):
        if scholarly and not r.get("kind"):
            continue
        if no_pre and str(r.get("kind", "")).startswith("Preprint"):
            continue
        ok.add(i)
    return ok


# ---------- graph ----------
def build_graph(llm=None,
                search_fn: Callable[[str], List[dict]] = ddg_search,
                paper_fn: Optional[Callable[[str], List[dict]]] = arxiv_search,
                scholar_fn: Optional[Callable[..., List[dict]]] = crossref_search,
                abstract_fn: Optional[Callable[[List[str]], Dict[str, str]]] = openalex_abstracts,
                checkpointer=None):
    llm = llm or get_llm()

    def ask(system: str, user: str) -> str:
        msgs = [SystemMessage(content=system), HumanMessage(content=user)]
        for attempt in range(4):
            try:
                return llm.invoke(msgs).content
            except Exception as e:
                m = str(e).lower()
                if attempt < 3 and ("429" in m or "rate limit" in m or "rate_limit" in m):
                    wait = 20 * (attempt + 1)
                    print(f"  [free-tier rate limit hit; waiting {wait}s then retrying...]")
                    time.sleep(wait)
                    continue
                raise

    def plan_queries(state: State):
        feedback = state.get("feedback", "")
        system = (
            f"You write web search queries. Today's date is {date.today():%B %d, %Y}. "
            "Prefer queries likely to surface reputable sources (universities, .edu/.gov, "
            "official documentation, major publications, peer-reviewed work). "
            "Output exactly 3 distinct queries, one per line, no numbering, no quotes, no extra text."
        )
        user = f"Topic: {state['topic']}"
        if feedback:
            user += f"\nReviewer feedback the new searches must address: {feedback}"
        text = ask(system, user)
        qs = [re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip() for line in text.splitlines()]
        qs = [q for q in qs if q][:3] or [state["topic"]]
        return {"queries": qs,
                "scholarly_only": bool(state.get("scholarly_only")) or wants_scholarly_only(feedback),
                "no_preprints": bool(state.get("no_preprints")) or wants_no_preprints(feedback)}

    def search(state: State):
        """Add NEW sources to the existing ones. Old sources keep their numbers."""
        existing = list(state.get("results", []))
        seen = {url_key(r["url"]) for r in existing}
        scholarly = bool(state.get("scholarly_only"))
        no_pre = bool(state.get("no_preprints"))

        skipped = []

        def collect(items, bucket, drop=None):
            for raw in items:
                r = clean_result(raw)
                k = url_key(r["url"])
                if r["url"] and k not in seen:
                    seen.add(k)
                    if drop and drop(r):
                        skipped.append(r["title"])
                        continue
                    bucket.append(r)

        web_new, paper_new, scholar_new = [], [], []
        if scholarly:
            print("  [web pages excluded per your feedback: searching arXiv and Crossref only]")
        else:
            for q in state["queries"]:
                collect(search_fn(q), web_new)
        nq = 3 if scholarly else 2
        if no_pre:
            print("  [preprints excluded per your feedback: published work only]")
        elif paper_fn and os.getenv("USE_ARXIV", "1") != "0":
            for q in state["queries"][:nq]:
                collect(paper_fn(q), paper_new)
        if scholar_fn and os.getenv("USE_CROSSREF", "1") != "0":
            wtype = wanted_type(state.get("feedback", ""))
            types = [wtype] if wtype else (["proceedings-article", "journal-article"] if scholarly else [None])
            for q in state["queries"][:nq]:
                for t in types:
                    collect(scholar_fn(q, n=3, work_type=t), scholar_new, drop=is_suspect)

        if skipped:
            print(f"  [skipped {len(skipped)} suspicious record(s): generic/blocked venue or too-old year]")
        np_, ns_ = (NEW_PAPERS_SCHOLARLY, NEW_SCHOLAR_SCHOLARLY) if scholarly else (NEW_PAPERS, NEW_SCHOLAR)
        if no_pre:
            ns_ += np_
        new = web_new[:NEW_WEB] + paper_new[:np_] + scholar_new[:ns_]  # reserved slots for papers
        room = max(MAX_SOURCES - len(existing), 0)
        if room < len(new):
            print(f"  [source limit ({MAX_SOURCES}) reached; {len(new) - room} new result(s) dropped]")
        new = new[:room]

        # Crossref often has no abstract; OpenAlex usually does. Without one the writer can only guess.
        if abstract_fn and os.getenv("USE_OPENALEX", "1") != "0":
            missing = [r for r in new if r["snippet"] == NO_ABSTRACT and r["url"].startswith("https://doi.org/")]
            if missing:
                found = abstract_fn([r["url"][len("https://doi.org/"):] for r in missing])
                filled = 0
                for r in missing:
                    text = found.get(r["url"][len("https://doi.org/"):].lower())
                    if text:
                        r["snippet"] = text[:SNIPPET_MAX_TYPED]
                        filled += 1
                print(f"  [abstracts found for {filled} of {len(missing)} title-only records]")
        return {"results": existing + new}

    def write_draft(state: State):
        results = state.get("results", [])
        scholarly = bool(state.get("scholarly_only"))
        no_pre = bool(state.get("no_preprints"))

        # numbers stay fixed; excluded sources are simply not shown to the writer
        allowed = allowed_numbers(results, scholarly, no_pre)
        removed = [i for i in range(1, len(results) + 1) if i not in allowed]
        sources = "\n".join(fmt_source(i, r) for i, r in enumerate(results, 1) if i in allowed) \
            or "(no sources were retrieved)"
        feedback = state.get("feedback", "")
        system = (
            f"You are a careful research writer. Today's date is {date.today():%B %d, %Y}. "
            "Write a concise markdown report (300-600 words): a title, short sections, and inline "
            "citations like [1], [2] that match the numbered sources. Rules:\n"
            "1. Use ONLY facts stated in the provided sources. Add no outside knowledge or generic advice. "
            "Do not state specifics (encryption, accuracy gains, deployments, numbers) unless the cited "
            "source text says them.\n"
            "2. If the sources do not cover something the reviewer asked for, say so in one short note "
            "instead of inventing it.\n"
            "3. Never invent sources, authors, papers, venues, page numbers or URLs.\n"
            "4. Use a direct quote only if copied word-for-word from the source text; otherwise paraphrase.\n"
            "5. Do NOT write a Sources section; it is added automatically.\n"
            "6. Flag claims that rest on weak sources such as preprints.\n"
            "7. If a source is only a proceedings, index or landing page, say so; do not attribute "
            "specific findings to it unless its text states them. Do not conflate similarly named venues.\n"
            "8. Keep the report focused on the topic; leave out off-topic sources.\n"
            "9. Call a source a conference paper, journal article, preprint, etc. ONLY if its 'type' line "
            "says so. Sources typed 'web page (type unknown)' must not be called papers. A TITLE-ONLY "
            "record may be mentioned (title, venue, year) but you must make no claim about its findings.\n"
            "10. Never move a claim to a different source unless that source's text itself states it."
        )
        if feedback and state.get("draft"):
            gone = ""
            if removed:
                gone = (f"\nUnavailable sources (do NOT cite them): {removed}. Delete every claim that depended "
                        "only on them, unless an available source's text explicitly states the same claim. "
                        "Do not re-attribute such claims to other sources.\n")
            user = (f"Topic: {state['topic']}\n\nSources (earlier numbers are unchanged; new ones were added):\n{sources}\n"
                    f"{gone}\nPrevious draft (its Sources list and warnings were removed):\n{strip_sources(state['draft'])}\n\n"
                    f"Reviewer feedback to apply:\n{feedback}\n\n"
                    "Revise the previous draft. KEEP its structure and every section and claim that is still "
                    "supported; apply the feedback by adding to or editing it, using the new sources where "
                    "they help. Do not remove unrelated content unless the feedback asks you to.")
        else:
            user = f"Topic: {state['topic']}\n\nSources:\n{sources}"
        raw = strip_label(ask(system, user))

        flags = []
        if os.getenv("VERIFY_CLAIMS", "1") != "0":
            flags = verify_claims(ask, strip_sources(raw), results, allowed)
            if flags and os.getenv("AUTO_FIX", "1") != "0":
                print(f"  [claim check flagged {len(flags)} sentence(s); running one repair pass...]")
                try:
                    fixed = repair_report(ask, strip_sources(raw), flags, results, allowed)
                    if fixed and fixed.strip():
                        new_flags = verify_claims(ask, strip_sources(fixed), results, allowed)
                        if len(new_flags) < len(flags):
                            print(f"  [repair helped: {len(flags)} -> {len(new_flags)} flagged]")
                            raw, flags = fixed, new_flags
                        else:
                            print(f"  [repair did not help ({len(flags)} -> {len(new_flags)} flagged); keeping the original draft]")
                except Exception as e:
                    print(f"  [repair pass skipped: {type(e).__name__}]")
        draft = finalize(raw, results, allowed, flags)
        revisions = state.get("revisions", 0) + (1 if feedback else 0)
        return {"draft": draft, "revisions": revisions, "feedback": ""}

    def human_review(state: State):
        # Pauses the graph. Resumes with whatever the caller passes to Command(resume=...).
        reply = interrupt({"draft": state["draft"], "revisions": state.get("revisions", 0)})
        reply = (reply or "").strip()
        if reply.lower() in APPROVE_WORDS:
            return {"approved": True}
        return {"approved": False, "feedback": reply}

    def route_after_review(state: State):
        if state.get("approved") or state.get("revisions", 0) >= MAX_REVISIONS:
            return "save"
        return "plan_queries"  # feedback triggers a fresh search, not just a rewrite

    def save(state: State):
        path = report_path(state["topic"])
        path.write_text(state["draft"], encoding="utf-8")
        return {"saved_to": str(path)}

    g = StateGraph(State)
    g.add_node("plan_queries", plan_queries)
    g.add_node("search", search)
    g.add_node("write_draft", write_draft)
    g.add_node("human_review", human_review)
    g.add_node("save", save)

    g.add_edge(START, "plan_queries")
    g.add_edge("plan_queries", "search")
    g.add_edge("search", "write_draft")
    g.add_edge("write_draft", "human_review")
    g.add_conditional_edges("human_review", route_after_review,
                            {"save": "save", "plan_queries": "plan_queries"})
    g.add_edge("save", END)

    return g.compile(checkpointer=checkpointer or MemorySaver())
