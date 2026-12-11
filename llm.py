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
"""Server clients. Standard library only.

OllamaClient uses Ollama's native /api/chat (context set per request).
OpenAICompatClient uses llama.cpp's /v1/chat/completions (context is fixed at
server startup, so num_ctx here only informs the local budget).

Both stream and return the same shape:
    {content, thinking, tool_calls, prompt_tokens, cached_tokens, eval_tokens}

`emit(kind, text)` receives "think" and "text" chunks as they arrive.
Tool-call fragments are accumulated and parsed once the stream ends.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any


class ServerError(RuntimeError):
    pass


# Servers (llama.cpp, LM Studio) answer 503 "Loading model" while they load.
# Retry these transient codes with backoff before giving up.
_RETRY_CODES = (429, 503)
_RETRY_DEADLINE = 300.0


def _retry_delay(exc: urllib.error.HTTPError, fallback: float) -> float:
    header = exc.headers.get("Retry-After") if exc.headers else None
    try:
        return max(0.0, float(header)) if header else fallback
    except (TypeError, ValueError):
        return fallback


def _open_with_retry(request: urllib.request.Request, url: str, timeout: int):
    """Open a request, retrying transient HTTP codes with backoff."""
    start = time.monotonic()
    delay = 1.0
    while True:
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            if exc.code in _RETRY_CODES and time.monotonic() - start < _RETRY_DEADLINE:
                time.sleep(_retry_delay(exc, delay))
                delay = min(delay * 2, 10.0)
                continue
            raise ServerError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ServerError(f"cannot reach {url}: {exc.reason}") from exc


def _request_json(request: urllib.request.Request, url: str, timeout: int) -> dict[str, Any]:
    with _open_with_retry(request, url, timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_json(url: str, timeout: int) -> dict[str, Any]:
    return _request_json(urllib.request.Request(url, method="GET"), url, timeout)


def _post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return _request_json(request, url, timeout)


def _stream_lines(url: str, payload: dict[str, Any], timeout: int):
    """POST and yield response lines, retrying transient HTTP codes."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with _open_with_retry(request, url, timeout) as response:
        for raw in response:
            yield raw.decode("utf-8", "replace").strip()


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {"_raw": value}
        except json.JSONDecodeError:
            return {"_raw": value}
    return {}


def _tps(count: Any, duration_ns: Any) -> float | None:
    try:
        seconds = float(duration_ns) / 1e9
        return float(count) / seconds if seconds > 0 else None
    except (TypeError, ValueError):
        return None


class OllamaClient:
    backend = "ollama"

    def __init__(
        self,
        host: str,
        model: str,
        num_ctx: int,
        num_predict: int,
        temperature: float,
        keep_alive: str,
        think: bool = False,
        timeout: int = 600,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.keep_alive = keep_alive
        self.think = think
        self.timeout = timeout

    def capabilities(self) -> list[str]:
        data = _post_json(self.host + "/api/show", {"model": self.model}, self.timeout)
        return list(data.get("capabilities") or [])

    def models(self) -> list[str]:
        data = _get_json(self.host + "/api/tags", self.timeout)
        return list(
            dict.fromkeys(
                str(item["name"])
                for item in (data.get("models") or [])
                if isinstance(item, dict) and item.get("name")
            )
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        emit=None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": self.temperature,
            },
        }
        if tools:
            payload["tools"] = tools

        result: dict[str, Any] = {
            "content": "",
            "thinking": "",
            "tool_calls": [],
            "prompt_tokens": None,
            "cached_tokens": 0,
            "eval_tokens": None,
            "done_reason": None,
            "prompt_tps": None,
            "gen_tps": None,
        }
        for line in _stream_lines(self.host + "/api/chat", payload, self.timeout):
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = chunk.get("message") or {}
            thinking = message.get("thinking") or ""
            if thinking:
                result["thinking"] += thinking
                if emit:
                    emit("think", thinking)
            piece = message.get("content") or ""
            if piece:
                result["content"] += piece
                if emit:
                    emit("text", piece)
            for raw in message.get("tool_calls") or []:
                function = raw.get("function") or {}
                if function.get("name"):
                    result["tool_calls"].append(
                        {
                            "name": function["name"],
                            "arguments": _arguments(function.get("arguments")),
                        }
                    )
            if chunk.get("done"):
                result["prompt_tokens"] = chunk.get("prompt_eval_count")
                result["cached_tokens"] = chunk.get("prompt_eval_cached_count", 0)
                result["eval_tokens"] = chunk.get("eval_count")
                result["done_reason"] = chunk.get("done_reason")
                result["prompt_tps"] = _tps(
                    chunk.get("prompt_eval_count"), chunk.get("prompt_eval_duration")
                )
                result["gen_tps"] = _tps(chunk.get("eval_count"), chunk.get("eval_duration"))
        return result


class OpenAICompatClient:
    """For llama-server, LM Studio, or any OpenAI-compatible local endpoint."""

    backend = "llamacpp"

    def __init__(
        self,
        host: str,
        model: str,
        num_ctx: int,
        num_predict: int,
        temperature: float,
        keep_alive: str = "",
        think: bool = False,
        timeout: int = 600,
    ) -> None:
        self.base = host.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.think = think
        self.timeout = timeout

    def capabilities(self) -> list[str]:
        # /v1/models is a reachability check. Tool calling is exercised by chat().
        self.models()
        return ["tools"]

    def models(self) -> list[str]:
        data = _get_json(self.base + "/models", self.timeout)
        return list(
            dict.fromkeys(
                str(item["id"])
                for item in (data.get("data") or [])
                if isinstance(item, dict) and item.get("id")
            )
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        emit=None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.num_predict,
            "stream_options": {"include_usage": True},
        }
        if not self.think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            payload["tools"] = tools

        result: dict[str, Any] = {
            "content": "",
            "thinking": "",
            "tool_calls": [],
            "prompt_tokens": None,
            "cached_tokens": 0,
            "eval_tokens": None,
            "done_reason": None,
            "prompt_tps": None,
            "gen_tps": None,
        }
        fragments: dict[int, dict[str, str]] = {}
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        for line in _stream_lines(self.base + "/chat/completions", payload, self.timeout):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                thinking = delta.get("reasoning_content") or ""
                if thinking:
                    result["thinking"] += thinking
                    if emit:
                        emit("think", thinking)
                piece = delta.get("content") or ""
                if piece:
                    result["content"] += piece
                    if emit:
                        emit("text", piece)
                for fragment in delta.get("tool_calls") or []:
                    index = int(fragment.get("index", 0) or 0)
                    slot = fragments.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if fragment.get("id"):
                        slot["id"] = str(fragment["id"])
                    function = fragment.get("function") or {}
                    if function.get("name"):
                        slot["name"] += str(function["name"])
                    if function.get("arguments"):
                        slot["arguments"] += str(function["arguments"])
                if choice.get("finish_reason"):
                    result["done_reason"] = choice["finish_reason"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
        for index in sorted(fragments):
            slot = fragments[index]
            if slot["name"]:
                result["tool_calls"].append(
                    {
                        "name": slot["name"],
                        "arguments": _arguments(slot["arguments"]),
                        "id": slot["id"] or None,
                    }
                )
        details = usage.get("prompt_tokens_details") or {}
        result["prompt_tokens"] = usage.get("prompt_tokens")
        result["cached_tokens"] = details.get("cached_tokens", 0)
        result["eval_tokens"] = usage.get("completion_tokens")
        result["prompt_tps"] = timings.get("prompt_per_second")
        result["gen_tps"] = timings.get("predicted_per_second")
        return result


def extract_text_tool(content: str, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Fallback for models that print tool JSON instead of emitting tool_calls.

    Only accepts a JSON object containing `name` and `arguments` whose name is
    in the registry. Returns (name, arguments).
    """
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-z]*\s*|\s*```$", "", stripped, flags=re.I).strip()

    candidates = [stripped]
    first = stripped.find("{")
    if first >= 0:
        candidates.append(stripped[first:])

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        arguments = obj.get("arguments")
        if name in valid_names and isinstance(arguments, dict):
            return str(name), arguments
    return None
