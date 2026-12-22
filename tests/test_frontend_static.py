"""Non-browser frontend tests: static MIME types and safe DOM/origin static scan."""

import re
from pathlib import Path

import pytest
from httpx import AsyncClient

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"

FORBIDDEN_TOKENS = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "new Function",
)
URL_RE = re.compile(r"https?://[^\s'\"`)]+")
ALLOWED_URLS = {"http://www.w3.org/2000/svg"}


@pytest.mark.asyncio
async def test_static_assets_served_with_correct_mime_types(client: AsyncClient) -> None:
    """Shell HTML, ES module JS, CSS, and SPA deep links are served with proper MIME types."""
    root = await client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"].lower()
    assert 'type="module"' in root.text

    js = await client.get("/src/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"].lower()

    css = await client.get("/src/styles/main.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"].lower()

    deep = await client.get("/alerts")
    assert deep.status_code == 200
    assert "text/html" in deep.headers["content-type"].lower()
    assert 'src="/src/app.js"' in deep.text


def test_no_forbidden_dom_sinks_in_frontend_sources() -> None:
    """Frontend JS/HTML must contain no XSS DOM sinks or hardcoded http(s) URLs."""
    files = [FRONTEND_DIR / "index.html", *sorted((FRONTEND_DIR / "src").rglob("*.js"))]
    assert len(files) >= 8

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        for token in FORBIDDEN_TOKENS:
            assert token not in text, f"Forbidden token {token!r} found in {file_path}"

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("//", "/*", "*")):
                continue
            for match in URL_RE.findall(stripped):
                assert match in ALLOWED_URLS, f"Unexpected URL literal {match!r} in {file_path}"
