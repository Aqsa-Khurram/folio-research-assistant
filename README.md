# Folio: a LangGraph research assistant

Give it a topic. It searches the web, arXiv, Crossref and OpenAlex, writes a cited report, **checks its own claims against the source text**, and then waits for you. Your feedback ("add a conference paper", "papers only", "no preprints") triggers new searches and a revision. It runs entirely on free tiers.

![alt text](image.png)
## Features
- **Human-in-the-loop review** built with LangGraph `interrupt()`; sessions persist in SQLite and can be resumed after closing the app or after a failed step.
- **References the model cannot invent.** The Sources list is built by code from retrieved records, and every source shows its real type and venue (conference paper, journal article, preprint, web page) from Crossref.
- **Claim check and repair.** A second pass flags sentences the cited text does not support and tries one automatic fix, keeping it only if it helps.
- **Feedback steers the search.** Conference/journal filters, "no web pages", "published only".
- **Folio web app** (Streamlit): outline and source library, a manuscript sheet with clickable citation chips, APA 7th / IEEE / Chicago, and BibTeX / LaTeX / Markdown export.

## How it works
```mermaid
flowchart LR
    A[plan queries] --> B[search: web, arXiv, Crossref, OpenAlex]
    B --> C[write draft]
    C --> D[claim check + one repair]
    D --> E{human review}
    E -- feedback --> A
    E -- approve --> F[save report]
```

## Quick start
Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).
```bash
git clone https://github.com/Aqsa-Khurram/folio-research-assistant && cd <repo>
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env   then paste your key into .env
streamlit run app.py              # web app
python main.py "your topic"       # or the command-line version (sessions are not saved)
```
Put `config.toml` from `.streamlit/` in place (already in the repo) for the paper-style theme. Using Gemini instead of Groq: `pip install -r requirements-gemini.txt`.

## Steering it with feedback
| You write | What changes |
|---|---|
| `add a conference paper` / `add a journal article` | Crossref is searched for that record type |
| `papers only, no web pages` | web search is skipped for the rest of the session |
| `published only` / `no preprints` | arXiv is skipped and preprints are hidden from the writer |
| anything else | goes to the planner and the writer as guidance |

## Configuration
See [`.env.example`](.env.example): provider and model, API keys, source switches (`USE_ARXIV`, `USE_CROSSREF`, `USE_OPENALEX`), checking switches (`VERIFY_CLAIMS`, `AUTO_FIX`), junk filters (`MIN_YEAR`, `BLOCK_VENUES`), and `RA_DB`.

## Project layout
```
graph.py          the LangGraph workflow, search sources, checks
folio_view.py     manuscript sheet, citation styles, BibTeX and LaTeX export
app.py            Streamlit web app (Folio layout)
main.py           command-line version
tests/            offline test suite (no API keys needed)
```

## Development
```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest
```
Tests use stand-in models and search results, so they run offline. CI runs them on Python 3.10, 3.11 and 3.12.

## Limitations (please read)
- The model reads **abstracts and snippets, not full papers**. The claim check is the same free model, so it can miss errors or flag correct sentences. Open the DOI behind any claim you rely on.
- Crossref accepts anyone's metadata, so a few junk records can appear (use `MIN_YEAR` / `BLOCK_VENUES`).
- Free-tier rate limits slow runs; the app waits and retries automatically.
- Single-user, local use. In the LaTeX export, tables are kept as plain text.
- Free model names change; if you see a "model not found" error, set `MODEL` to a current one from your provider.

## Troubleshooting
- **401 Invalid API Key**: check `.env` (no quotes or spaces around `=`; real key, not the placeholder).
- **404 model not found**: the model was retired or needs a paid plan; change `MODEL`.
- **`DNSError ... Query Refused` / search timeouts**: your DNS is refusing some lookups; set DNS to `1.1.1.1` / `8.8.8.8`. Searches that fail are skipped; the run continues.
- **Fonts look plain**: Google Fonts need internet access on first load.

## License
MIT. See [LICENSE](LICENSE).
