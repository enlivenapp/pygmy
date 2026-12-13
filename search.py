# Copyright 2026 EnlivenApp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Web access: search providers and one page fetcher.

Stdlib only. Each search provider returns the same compact text: one line
per result, "title | url | snippet". fetch_page reads one URL and returns
readable text. The tools layer truncates results, so no length handling
is done here beyond the byte cap on fetched pages.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from typing import Callable

TIMEOUT_SECONDS = 30
MAX_FETCH_BYTES = 500_000
# Links listed at the end of a fetched page.
LINK_LIST_LIMIT = 45
ANCHOR_RE = re.compile(r'<a\b[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)

DDG_LINK_RE = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
DDG_SNIPPET_RE = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)


class SearchError(OSError):
    """Raised for any search failure. tools.execute reports it as ERROR."""


class FetchError(OSError):
    """Raised for any fetch failure. tools.execute reports it as ERROR."""


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


# Page areas that hold no readable text, removed before tag stripping.
NOISE_BLOCK_RE = re.compile(
    r"<(script|style|noscript|template|svg|head)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
# Tags that start a new line, so words from different blocks are not glued.
BLOCK_TAG_RE = re.compile(
    r"</?(?:p|div|br|li|ul|ol|dl|dt|dd|tr|table|thead|tbody|tfoot|h[1-6]|"
    r"blockquote|section|article|aside|header|footer|nav|figure|figcaption|"
    r"pre|hr|form|option|title)\b[^>]*>",
    re.IGNORECASE,
)


def html_to_text(page: str) -> str:
    """Reduce one HTML page to plain text: drop noise blocks and comments,
    turn block tags into line breaks, strip the rest, decode entities."""
    text = NOISE_BLOCK_RE.sub(" ", page)
    text = HTML_COMMENT_RE.sub(" ", text)
    text = BLOCK_TAG_RE.sub("\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_links(page: str, base_url: str) -> list[tuple[str, str]]:
    """Links on a page as (label, absolute URL) pairs, taken from anchor
    tags. Relative URLs are resolved against the page address. Anchors,
    mailto, and javascript links are skipped."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for href, inner in ANCHOR_RE.findall(page):
        href = href.strip()
        if not href or href.startswith("#"):
            continue
        absolute = urllib.parse.urljoin(base_url, href)
        parsed = urllib.parse.urlparse(absolute)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if absolute in seen:
            continue
        label = re.sub(r"\s+", " ", _strip_tags(inner)).strip()[:60]
        seen.add(absolute)
        found.append((label, absolute))
        if len(found) >= LINK_LIST_LIMIT:
            break
    return found


def fetch_page(url: str, headers: dict[str, str] | None = None) -> tuple[str, list[tuple[str, str]]]:
    """Read one http or https URL and return readable text plus the
    page's links. Extra headers ride the request, for API access."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise FetchError("only http and https URLs can be fetched")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "pygmy/0.1", **(headers or {})})
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            data = response.read(MAX_FETCH_BYTES + 1)
            content_type = str(response.headers.get("Content-Type", ""))
            base_url = response.geturl()
    except OSError as exc:
        raise FetchError(f"fetch failed: {exc}") from exc
    cut = len(data) > MAX_FETCH_BYTES
    raw = data[:MAX_FETCH_BYTES].decode("utf-8", "replace")
    links = page_links(raw, base_url)
    head = raw[:2000].lower()
    if "html" in content_type.lower() or "<html" in head or "<!doctype" in head:
        text = html_to_text(raw)
    else:
        text = raw
    if cut:
        text += f"\n\n[page cut at {MAX_FETCH_BYTES} bytes]"
    return (text or "(empty page)", links)


def _get(url: str, headers: dict[str, str] | None = None) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "pygmy/0.1", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def _post_json(url: str, payload: dict[str, object], headers: dict[str, str]) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "pygmy/0.1", **headers},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def _lines(results: list[tuple[str, str, str]]) -> str:
    return "\n".join(f"{title} | {url} | {snippet}" for title, url, snippet in results) or "no results"


def _searxng(base: str, query: str, limit: int) -> str:
    url = f"{base.rstrip('/')}/search?q={urllib.parse.quote(query)}&format=json"
    data = json.loads(_get(url).decode("utf-8", "replace"))
    return _lines(
        [
            (
                _strip_tags(str(item.get("title", ""))),
                str(item.get("url", "")),
                _strip_tags(str(item.get("content", ""))),
            )
            for item in data.get("results", [])[:limit]
        ]
    )


def _duckduckgo(query: str, limit: int) -> str:
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    html = _get(url).decode("utf-8", "replace")
    links = DDG_LINK_RE.findall(html)[:limit]
    snippets = [match for match in DDG_SNIPPET_RE.findall(html)]
    results: list[tuple[str, str, str]] = []
    for index, (href, title) in enumerate(links):
        if href.startswith("//duckduckgo.com/l/") or href.startswith("/l/"):
            target = "https://duckduckgo.com" + href if href.startswith("/") else "https:" + href
            href = urllib.parse.parse_qs(urllib.parse.urlparse(target).query).get("uddg", [""])[0]
        snippet = _strip_tags(snippets[index]) if index < len(snippets) else ""
        entry = (_strip_tags(title), href, snippet)
        if entry[0] and entry[1]:
            results.append(entry)
    return _lines(results)


def _brave(api_key: str, query: str, limit: int) -> str:
    url = "https://api.search.brave.com/res/v1/web/search?q=" + urllib.parse.quote(query) + f"&count={limit}"
    data = json.loads(_get(url, headers={"X-Subscription-Token": api_key}).decode("utf-8", "replace"))
    return _lines(
        [
            (
                _strip_tags(str(item.get("Title", ""))),
                str(item.get("Url", "")),
                _strip_tags(str(item.get("Description", ""))),
            )
            for item in data.get("web", {}).get("results", [])[:limit]
        ]
    )


def _serper(api_key: str, query: str, limit: int) -> str:
    data = json.loads(
        _post_json(
            "https://google.serper.dev/search",
            {"q": query, "num": limit},
            {"X-API-KEY": api_key},
        ).decode("utf-8", "replace")
    )
    return _lines(
        [
            (
                _strip_tags(str(item.get("title", ""))),
                str(item.get("link", "")),
                _strip_tags(str(item.get("snippet", ""))),
            )
            for item in data.get("organic", [])[:limit]
        ]
    )


def _serpapi(api_key: str, query: str, limit: int) -> str:
    url = "https://serpapi.com/search?" + urllib.parse.urlencode(
        {"q": query, "num": limit, "api_key": api_key}
    )
    data = json.loads(_get(url).decode("utf-8", "replace"))
    return _lines(
        [
            (
                _strip_tags(str(item.get("title", ""))),
                str(item.get("link", "")),
                _strip_tags(str(item.get("snippet", ""))),
            )
            for item in data.get("organic", [])[:limit]
        ]
    )


API_SERVICES: dict[str, Callable[[str, str, int], str]] = {
    "brave": _brave,
    "serper": _serper,
    "serpapi": _serpapi,
}


def perform_search(
    provider: str,
    search_url: str,
    api_key: str,
    query: str,
    max_results: int = 3,
) -> str:
    provider = str(provider or "").strip().lower()
    try:
        if provider in {"searxng", "searx"}:
            if not search_url:
                raise SearchError("provider searxng needs search_url")
            return _searxng(search_url, query, max_results)
        if provider in {"duckduckgo", "ddg"}:
            return _duckduckgo(query, max_results)
        if provider == "api":
            service = str(search_url or "").strip().lower()
            if not api_key:
                raise SearchError("provider API needs api_key")
            if service not in API_SERVICES:
                raise SearchError("API search_url must be one of: " + ", ".join(API_SERVICES))
            return API_SERVICES[service](api_key, query, max_results)
        raise SearchError(f"unknown search provider {provider!r}")
    except SearchError:
        raise
    except OSError as exc:
        raise SearchError(f"search request failed: {exc}") from exc
    except (ValueError, KeyError, IndexError) as exc:
        raise SearchError(f"search response unreadable: {exc}") from exc
