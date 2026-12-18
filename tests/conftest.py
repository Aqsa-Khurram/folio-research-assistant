from pathlib import Path

import pytest

import graph

ROOT = Path(__file__).resolve().parent.parent

ENV_KEYS = ["USE_ARXIV", "USE_CROSSREF", "USE_OPENALEX", "VERIFY_CLAIMS", "AUTO_FIX", "MIN_YEAR", "BLOCK_VENUES", "CROSSREF_MAILTO"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Every test starts in an empty temp folder with default settings and no real sleeping."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(graph.time, "sleep", lambda s: None)
