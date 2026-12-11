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
"""Web search providers: SearXNG JSON, DuckDuckGo HTML, keyed APIs.

Stdlib only. Each provider returns the same compact text: one line per
result, "title | url | snippet". The tools layer truncates each line, so
no length handling is done here.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Callable

TIMEOUT_SECONDS = 30

DDG_LINK_RE = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
DDG_SNIPPET_RE = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)


class SearchError(OSError):
    """Raised for any search failure. tools.execute reports it as ERROR."""


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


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
