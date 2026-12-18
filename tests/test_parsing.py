import json

import pytest

import graph as g

ARXIV = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>
<id>http://arxiv.org/abs/2304.13019v1</id><published>2023-04-25T17:50:45Z</published>
<title>Certifying
  Ensembles</title><summary>We study   ensembles.</summary><arxiv:comment>Accepted to ICML 2023</arxiv:comment>
<author><name>Ada Q. Lovelace</name></author><author><name>Alan Turing</name></author></entry></feed>"""


def test_parse_arxiv_authors_comment_and_whitespace():
    [r] = g.parse_arxiv(ARXIV)
    assert r["title"] == "Certifying Ensembles"
    assert r["authors"] == ["Lovelace, Ada Q.", "Turing, Alan"]
    assert "Accepted to ICML 2023" in r["snippet"] and r["year"] == "2023" and r["kind"].startswith("Preprint")


def test_parse_crossref_types_authors_and_abstracts_first():
    data = {"message": {"items": [
        {"title": ["No abstract"], "DOI": "10.1/a", "type": "journal-article", "container-title": ["IEEE Access"],
         "issued": {"date-parts": [[2023]]}, "author": [{"given": "Ng", "family": "Okafor"}]},
        {"title": ["With   abstract"], "DOI": "10.1/b", "type": "proceedings-article", "container-title": ["Proc. X"],
         "issued": {"date-parts": [[2022]]}, "abstract": "<jats:p>We <jats:i>study</jats:i> it.</jats:p>",
         "author": [{"name": "Some Consortium"}]},
        {"title": [""], "DOI": "10.1/c", "type": "journal-article"}]}}
    out = g.parse_crossref(json.dumps(data), 5)
    assert [r["title"] for r in out] == ["With abstract", "No abstract"]  # abstract first, empty title dropped
    assert out[0]["kind"] == "Conference paper" and out[0]["snippet"] == "We study it."
    assert out[0]["authors"] == ["Some Consortium"] and out[1]["authors"] == ["Okafor, Ng"]
    assert out[1]["snippet"] == g.NO_ABSTRACT and out[0]["url"] == "https://doi.org/10.1/b"


def test_openalex_inverted_index_roundtrip():
    inv = {"We": [0], "study": [1], "privacy": [2, 4], "and": [3], "utility": [5]}
    assert g.rebuild_abstract(inv) == "We study privacy and privacy utility"
    assert g.rebuild_abstract(None) == ""
    text = json.dumps({"results": [{"doi": "https://doi.org/10.1/X", "abstract_inverted_index": inv},
                                   {"doi": "https://doi.org/10.1/none", "abstract_inverted_index": None}]})
    assert list(g.parse_openalex(text)) == ["10.1/x"]


def test_clean_result_caps_deglues_and_keeps_authors():
    r = g.clean_result({"title": "A" * 50 + " ...Healthcare federated: a survey", "url": " http://x ", "snippet": "s \n t",
                        "kind": "Journal article", "venue": "V" * 200, "authors": ["A, B"] * 12})
    assert r["title"].endswith("…") and "Healthcare" not in r["title"]
    assert r["snippet"] == "s t" and r["url"] == "http://x" and len(r["venue"]) == 160 and len(r["authors"]) == 8
    assert len(g.clean_result({"title": "T" * 300, "url": "u"})["title"]) <= g.TITLE_MAX


def test_url_key_ignores_arxiv_versions_and_case():
    assert g.url_key("http://arxiv.org/abs/2304.13019v1") == g.url_key("http://arxiv.org/abs/2304.13019v7/")
    assert g.url_key("HTTP://X.org/A/") == "http://x.org/a"


@pytest.mark.parametrize("text,expected", [
    ("can u only use research papers as resources?", True),
    ("i dont want webpages as sources rather some pulished research papers or conference papers", True),
    ("papers only", True), ("only peer-reviewed sources", True), ("just journal articles please", True),
    ("journal articles only", True), ("no blogs", True), ("exclude websites", True),
    ("add a conference paper", False), ("include a journal article", False), ("add more detail", False),
    ("only add one more conference paper", False), ("make the intro shorter", False), ("", False)])
def test_wants_scholarly_only(text, expected):
    assert g.wants_scholarly_only(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("published only", True), ("is there any ieee pulished paper", True), ("peer-reviewed please", True),
    ("no preprints", True), ("without arxiv", True), ("add a conference paper", False), ("add more detail", False)])
def test_wants_no_preprints(text, expected):
    assert g.wants_no_preprints(text) is expected


def test_wanted_type():
    assert g.wanted_type("add a conference paper") == "proceedings-article"
    assert g.wanted_type("a journal article") == "journal-article"
    assert g.wanted_type("more sources") is None


def test_is_suspect_blocklist_and_min_year(monkeypatch):
    assert g.is_suspect({"venue": "Peer-Reviewed Academic Research Journals", "year": "2013"})
    assert not g.is_suspect({"venue": "IEEE ISBI", "year": "2004"})
    monkeypatch.setenv("MIN_YEAR", "2016")
    monkeypatch.setenv("BLOCK_VENUES", "Bogus Journal, Other")
    assert g.is_suspect({"venue": "X", "year": "2004"}) and g.is_suspect({"venue": "The Bogus Journal of Y", "year": "2024"})
    assert not g.is_suspect({"venue": "X", "year": "2024"})


def test_text_cleanups():
    assert g.tidy("A [7] (preprintt). B ((preprint). C (see (GA))") == "A [7] (preprint). B (preprint). C (see (GA))"
    assert g.strip_label("Report:\n# T") == "# T" and g.strip_label("# T\nReport: x") == "# T\nReport: x"
