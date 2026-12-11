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
"""Speed benchmark against the configured llama-server. Standard library only.

Runs the same three test shapes as the Performance table in the README:
a short reply, a 100-word answer, and a long prompt, all with thinking off
and warm weights. The t/s columns come from the server timings, so network time
is excluded from them. wall is measured around the whole request.

Each message starts with a random run marker. llama-server reuses the
prefix of a previously seen prompt, which makes its prompt timings nonsense,
so the marker forces a fresh prefill for every test.

Usage:
    python3 bench.py [config.toml]

Tool-call speeds are not measured here. Run those through the harness:

    python3 agent.py config.toml --prompt "Read config.toml with the read_file tool and answer in one sentence: which model is the configured default?"
    python3 agent.py config.toml --prompt "Search the web for what llama.cpp build 13045 changed and answer in two sentences."

then read the per-turn t/s from .agent/requests.log.
"""

from __future__ import annotations

import argparse
import sys
import time
import tomllib
import uuid
from pathlib import Path

from llm import ServerError, OpenAICompatClient

SHORT = "Reply with exactly the word OK and nothing else."

HUNDRED = (
    "Write exactly 100 words about why small local models matter. "
    "No preamble, no heading, just the 100 words."
)

PASSAGE = """This note records the reasoning behind one small deployment. A workstation from 2018 hosts a language model for a single household. The machine carries an i7-8700 with six cores, thirty gigabytes of RAM, and a GTX 1050 Ti with four gigabytes of video memory. The graphics card dates from a generation before the industry optimized for neural network work, so it handles a smaller share of the work than a modern card would.

The model chosen is a sparse design: fifty-six billion parameters in total, but only about three billion take part in producing any single word. The rest wait in memory until the routing network calls for them. That is what makes the arrangement possible at all. A dense model of similar quality would need to read most of its weights for every word, and the memory in that machine moves roughly forty gigabytes per second, which caps a dense model of that size well under one word per second. The sparse model reads only its active experts, so it generates between eight and sixteen words per second depending on how much of the work the graphics card takes.

The weights are stored at two bits each rather than the sixteen bits used during training. Quantization to two bits throws away most of the precision in each number, and the model makes small mistakes it would not otherwise make. The file for this deployment is 23.4 gigabytes. At higher precision the same model needs 28.7 gigabytes at three bits and 113 gigabytes in its original form. None of the larger options fit inside the available RAM after the operating system takes its share, so the choice is between a two-bit file that fits and no model at all. The dynamic quantization scheme softens the loss by keeping the more sensitive layers, such as attention, at higher precision and squeezing only the expert weights down to two bits.

The split between processor and graphics card follows the same logic. The card holds the attention layers and the context cache, which are small in this architecture because it mixes a constant-size linear attention state with a sparse windowed attention. The experts, about twenty gigabytes of weights, stay in system RAM where the CPU reads them. Roughly five gigabytes of RAM remain free during operation, which leaves little room for other work on the machine but enough for the model to run stably.

The context window is set to 65536 tokens. The cache that holds the conversation is stored at eight bits instead of sixteen, halving its size, and the hybrid attention design keeps the cache small even at that window. The whole arrangement reaches about fifteen words per second in normal use, which is fast enough for one person reading replies as they appear.

The lesson recorded here is that on old hardware the binding constraint is memory bandwidth, not computation. A sparse model with aggressively quantized weights trades mathematical precision for a workable speed, and a split between a weak graphics card and the CPU can place each part of the model where it costs the least."""

LONG = (
    PASSAGE
    + "\n\nIn two sentences: what tradeoff does this deployment accept, "
    "and what does it gain in return?"
)

TESTS = [
    ("Short reply", SHORT),
    ("100-word answer", HUNDRED),
    ("Long prompt", LONG),
]


def run(client: OpenAICompatClient, name: str, prompt: str) -> dict:
    content = f"Run marker {uuid.uuid4().hex[:8]}. " + prompt
    start = time.monotonic()
    result = client.chat([{"role": "user", "content": content}])
    wall = time.monotonic() - start
    if result["thinking"]:
        print(f"warning: {name} produced reasoning despite thinking off", file=sys.stderr)
    return {
        "name": name,
        "prompt_tokens": result["prompt_tokens"],
        "prompt_tps": result["prompt_tps"],
        "output_tokens": result["eval_tokens"],
        "gen_tps": result["gen_tps"],
        "wall": wall,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the configured llama-server.")
    parser.add_argument("config", nargs="?", help="path to config.toml")
    arguments = parser.parse_args()

    config_path = (
        Path(arguments.config).expanduser().resolve()
        if arguments.config
        else Path(__file__).with_name("config.toml")
    )
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    server = config["llmserve"]

    if server.get("backend") != "llamacpp":
        print("bench.py needs backend = \"llamacpp\" in config.toml", file=sys.stderr)
        return 2

    client = OpenAICompatClient(
        host=server["host"],
        model=server.get("model", ""),
        num_ctx=server.get("num_ctx", 4096),
        num_predict=256,
        temperature=server.get("temperature", 0.2),
        think=False,
        timeout=server.get("timeout_seconds", 600),
    )

    print("warming weights...", file=sys.stderr)
    try:
        client.chat([{"role": "user", "content": f"Run marker {uuid.uuid4().hex[:8]}. {SHORT}"}])
        rows = [run(client, name, prompt) for name, prompt in TESTS]
    except ServerError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print()
    print(f"{'Test':<18} {'Prompt tk':>9} {'Prompt t/s':>10} {'Out tk':>7} {'Gen t/s':>8} {'Wall':>7}")
    for row in rows:
        print(
            f"{row['name']:<18}"
            f" {row['prompt_tokens'] or 0:>9}"
            f" {row['prompt_tps'] or 0:>10.1f}"
            f" {row['output_tokens'] or 0:>7}"
            f" {row['gen_tps'] or 0:>8.1f}"
            f" {row['wall']:>6.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
