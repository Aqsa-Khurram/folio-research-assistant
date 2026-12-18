"""Guards against the classic GitHub mistakes: committed secrets and missing ignore rules."""
import re

from conftest import ROOT

SECRET = re.compile(r"gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{30,}")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "reports", ".pytest_cache", ".ruff_cache", "node_modules"}


def project_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.name != ".env" and p.suffix not in {".db", ".zip"}:
            yield p


def test_no_api_keys_in_source_files():
    hits = [str(p.relative_to(ROOT)) for p in project_files() if SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert not hits, f"possible secret in: {hits}"


def test_gitignore_covers_secrets_and_local_data():
    rules = (ROOT / ".gitignore").read_text().split()
    for must in (".env", "sessions.db*", "reports/", ".venv/", "__pycache__/"):
        assert must in rules, f"{must} missing from .gitignore"


def test_env_example_has_placeholders_only():
    text = (ROOT / ".env.example").read_text()
    assert "your_key_here" in text and not SECRET.search(text)


def test_license_and_readme_exist():
    assert (ROOT / "LICENSE").exists() and "pip install" in (ROOT / "README.md").read_text()
