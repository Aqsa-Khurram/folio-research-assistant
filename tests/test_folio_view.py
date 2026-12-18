import re

import pytest

import folio_view as fv

R = [
    {"title": "Privacy-Preserving FL & Imaging", "url": "https://doi.org/10.1109/isbi.2024.1", "snippet": "Secure aggregation for imaging.",
     "kind": "Conference paper", "venue": "2024 IEEE ISBI", "year": "2024",
     "authors": ["Okafor, Ngozi", "Lindqvist, Maja", "Park, Jun", "Reyes, Ines"]},
    {"title": "Healthcare FL survey", "url": "https://www.example.edu/survey", "snippet": "A survey page."},
    {"title": "Title only paper", "url": "https://doi.org/10.1/x", "snippet": fv.NO_ABSTRACT, "kind": "Journal article",
     "venue": "J. Test", "year": "2023", "authors": ["Solo, Han"]},
    {"title": "Preprint on DP", "url": "http://arxiv.org/abs/2401.1v1", "snippet": "DP for FL.",
     "kind": "Preprint (arXiv, not peer reviewed)", "venue": "arXiv", "year": "2025", "authors": ["Wu, Li", "Chen, Bo"]}]
BODY = """# Federated Learning: A Test & Overview

**Introduction**
FL keeps data local [1]. Another view [2, 3]. Fake cite [9].

**Key points**
- **Privacy** – secure aggregation [1]
- Preprint evidence [4]

| Domain | Note |
|---|---|
| Imaging | uses 50% less data_x [1] |

## Conclusion
Done & 100% sure [3].
"""
ALLOWED = {1, 2, 3, 4}


@pytest.fixture
def parsed():
    return fv.prepare(BODY)


def test_prepare_turns_bold_lines_into_sections(parsed):
    title, secs = parsed
    assert title == "Federated Learning: A Test & Overview"
    assert [t for t, _ in secs] == ["Introduction", "Key points", "Conclusion"]


def test_order_outline_and_counts(parsed):
    _, secs = parsed
    assert fv.order_of(secs, R, ALLOWED) == [1, 2, 3, 4]  # [9] does not exist, so it is ignored
    assert fv.order_of(secs, R, {1}) == [1]
    assert fv.outline(secs, R, ALLOWED)[0]["cites"] == 3 and fv.word_count(secs) > 20


def test_notes_are_read_back_from_the_draft():
    draft = "# T\nBody\n\n---\n\n## Sources\n\n[1] A\n\n> **Verification warnings:** bad cite\n\n> **Claim check** (x):\n> - one | why\n> - two | why\n"
    flags, warns = fv.notes_of(draft)
    assert flags == ["one | why", "two | why"] and warns == ["Verification warnings: bad cite"]
    assert fv.notes_of("# T\nno sources section") == ([], [])


@pytest.mark.parametrize("style,chip", [("APA 7th", "(Okafor et al., 2024)"), ("IEEE", "[3]"), ("Chicago", "3")])
def test_citation_styles(style, chip):
    assert fv.chip_label(R[0], 3, style) == chip
    ref = fv.ref_text(R[0], style)
    assert "Okafor" in ref and "2024" in ref and "https://doi.org/10.1109/isbi.2024.1" in ref and ".." not in ref
    assert ".." not in fv.ref_text(R[1], style) and "example.edu" in fv.ref_text(R[1], style)  # web page: domain, n.d.


def test_sheet_has_chips_popovers_tables_and_is_sanitised(parsed):
    title, secs = parsed
    page = fv.sheet_html(title, secs, R, ALLOWED, "IEEE")
    assert page.count("class='chip sup'") == 7 and "class='bad'" in page  # [9] is flagged
    assert "<table>" in page and "<li>" in page and page.count("<h2>") == 4  # 3 sections + References
    assert "(Okafor et al., 2024)" in fv.sheet_html(title, secs, R, ALLOWED, "APA 7th")
    assert fv.sheet_html(title, secs, R, ALLOWED, "IEEE", only=2).count("<h2>") == 2  # one section + References
    assert "class='bad'" in fv.sheet_html(title, secs, R, {1}, "IEEE")  # excluded source is not clickable


def test_sheet_blocks_script_links_and_images():
    evil = [{"title": "<img src=x onerror=alert(1)>", "url": "javascript:alert(1)", "snippet": "<b>x</b>\" onmouseover=\"y"}]
    t, secs = fv.prepare("# T\n\n**Intro**\nText [1] [click](javascript:alert(2)) ![i](http://track/x.png) <script>bad()</script>")
    page = fv.sheet_html(t, secs, evil, {1}, "IEEE")
    assert "javascript:alert(2)" not in page and "track/x.png" not in page and "<script>bad()" not in page
    assert "<img src=x" not in page and "href='#'" in page


def test_bibtex_entry_types_and_keys(parsed):
    _, secs = parsed
    order = fv.order_of(secs, R, ALLOWED)
    keys = fv.bib_keys(R, order)
    assert len(set(keys.values())) == 4
    bib = fv.bibtex(R, order, keys)
    assert "@inproceedings{" in bib and "@article{" in bib and bib.count("@misc{") == 2
    assert "Okafor, Ngozi and Lindqvist, Maja" in bib and re.search(r"doi\s+= \{10\.1109/isbi\.2024\.1\}", bib)
    assert "\\&" in bib  # ampersand in a title is escaped


def test_latex_escapes_and_converts(parsed):
    title, secs = parsed
    tex = fv.latex(title, secs, R, ALLOWED, "IEEE")
    assert "\\documentclass" in tex and "\\section{Introduction}" in tex and "\\begin{itemize}" in tex
    assert "Done \\& 100\\% sure" in tex and "Test \\& Overview" in tex  # escaped in running text
    assert "| Imaging | uses 50% less data_x" in tex  # tables are kept verbatim, not escaped
    assert "\\textbf{Privacy}" in tex and "~\\cite{" in tex and "\\bibliographystyle{IEEEtran}" in tex
    assert "\\begin{verbatim}" in tex and "[9]" not in tex  # table kept as text; invalid cite dropped
    assert "\\bibliographystyle{apalike}" in fv.latex(title, secs, R, ALLOWED, "APA 7th")
