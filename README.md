# Pygmy

<p align="center">
  <img src="pygmy.png" alt="Pygmy logo" width="100">
</p>

Miniature, Local-only, model control harness allowing tool use for local models on very small GPUs and/or moderate RAM. Small LLMs and low power hardware are difficult to get good result from and often context is so small connecting it to an IDE immediately wipes out all context. This harness gives access to some basic tools so your lightweight LLM can be more than a chatbot. simple edits, read and create files, basic research, and email parsing via IMAP and SMTP.  

Run the agent from the terminal in the folder you want to edit. The model can be local or on another computer on your network. There's no LSP, no indexer, no skill catalog, no subagents, no vector store, and no cloud API unless you set one up for search.

All tools default off(false) on install.  See [Security](##Security) before use.

## Features

The harness can expose these tools to the model:

### Files
- `read_file`, `grep`, `edit_file`, `write_file`

### Web Search
- `web_search`

### Fetch URL
- `fetch_url`

### Email
- `mail_folders`, `list_mail`, `read_mail`, `mark_mail`, `delete_mail`, `create_draft`, `send_mail`

### Bash

### GUI

The Linux Desktop and GUI is... available.

## Requirements
- Python 3.11+
- LLM installed locally (within your LAN) and accessible

## Quick start

- unzip and install to `~/pygmy/`

> Edit `~/pygmy/config.toml` before the first run if the server or workspace is not local.

```bash
cd /folder/you/want/to/edit
python3 /path/to/pygmy/selftest.py
python3 /path/to/pygmy/agent.py
```

For a cron job, run one prompt and exit:

```bash
cd /folder/you/want/to/edit
python3 /path/to/pygmy/agent.py /path/to/pygmy/cronconfig.toml --prompt "Check unread mail and draft replies"
```

At the `>` prompt:

```text
/help
```

Commands:

```text
/help              show this
/exit              quit
/clear             start a fresh prompt
/models            list model IDs reported by the server
/model [NAME]      show or set the model ID sent to the server
/ctx N             change the local context budget
/workspace PATH    change the file sandbox root
/tools             list exposed tool names
/mode draft|send|prompt  set mail sending mode
/mailtest          list mail folders to check the connection
/stats             show token estimates and recent request log
/about             version and license
```

Ctrl+C stops the running prompt and returns to `>`. The partial reply is not kept. At an idle prompt it clears the line. `/exit` or Ctrl+D quits.

`/ctx N` only changes this harness's compaction budget. With Ollama, `num_ctx` is applied per request. With `llamacpp`, the server's context size is fixed when you start the server.

## Backends

Set `backend` in `config.toml` for Ollama:

```toml
[llmserve]
backend = "ollama"
host = "http://127.0.0.1:11434"
model = "qwen3:4b"
```

Or for an OpenAI-compatible server:

```toml
[llmserve]
backend = "llamacpp"
host = "http://192.168.1.20:8081"
model = "local-model"
```

`ollama` uses native `/api/chat`. For `llamacpp`, the harness adds `/v1` and uses `/v1/chat/completions`.

Leave `model` empty to use what the server reports. When several models are reported, the chat asks for a numbered choice before the first prompt. Enter uses the first option. For unattended runs, set `model` in the config. With it empty, the first reported name is used. `/models` lists what the server reports, and `/model NAME` switches for the current session. A warning appears at startup when a configured name is not listed.

A `llama-server` process reports only its loaded model. Other GGUF files are not enumerated, and changing the name with `/model NAME` does not load a different model.

## Context and speed

The `[turn N]` line shows:

- estimated and actual prompt tokens
- cached prompt tokens
- output tokens
- generation speed in tokens/second

For `llamacpp`, the harness reads speed from the server `timings` object, which excludes prefill. Ollama's `eval_duration` also excludes prefill. When timings are absent, the harness uses the total request time.

`prompt ~X est / Y actual` shows the local estimate against the server count. The estimate is only a guard against silent truncation. The actual count is authoritative. If the server logs prompt truncation, lower `num_ctx` or shorten the prompt.

`cached` increases when the server reuses the unchanged prefix. Keep the harness process running between turns to preserve it.

Replies stream as they generate. With `think = true`, the model's reasoning streams dim ahead of the reply, and reasoning plus reply together count against `max_reply_tokens`.

### `num_ctx`

`num_ctx` has two functions. Locally it sets the trim threshold:

`input_cap = num_ctx - max_reply_tokens - 96`

Once the prompt estimate passes `input_cap`, the oldest turns are trimmed and appended to `dropped.log`. A system note in the transcript points at that file. Tool results over `max_tool_chars` are trimmed to a short head and tail. The full text is stored in the state directory and the trimmed copy points at that file.

The second function depends on `backend`:

- `ollama`: sent with every request. The server sizes the model's KV cache to that value. If it differs from what is loaded, the model reloads first, which shows up as a pause before the reply starts. A prompt longer than `num_ctx` is truncated from the front, silently.
- `llamacpp`: never sent. The window was fixed when the server started with `-c`. Set `num_ctx` to that same value so trimming fires before the server truncates. Set it higher and the harness sends prompts the server cuts off.

`/ctx N` changes both at runtime.


### File tools

```toml
[files]
read_file = false
grep = false
edit_file = false
write_file = false
```

The file tools return an error for hidden paths (any name starting with a dot) unless the user approves them at a y/N prompt first. Without a terminal, hidden paths are refused.

`edit_file` replaces exact text. A call fails if the old text appears more than once. A unified diff is also accepted. `write_file` creates a file, or replaces one with `overwrite = true`.

Tool results too large for the prompt are truncated and full copy is saved under `.agent/`. The harness ends a run after eight(default) tool turns or two(default) argument repairs. Settings are configurable in your config.toml file.

### Bash
Disabled by default. The model can run one command from an allow list. A second list (`always_ask`) requires approval every time, even with `auto_allow = true`.


## Search

```toml
[search]
enabled = true
provider = "searxng"                     # searxng | DuckDuckGo | API
search_url = "http://10.0.0.5:8888"       # SearXNG base URL, or brave | serper | serpapi for API
api_key = ""                              # for the API services only
max_results = 3
```

**provider**

- `searxng`: `search_url` is the base URL of a SearXNG instance with the JSON format on. Check with `curl 'http://HOST:PORT/search?q=test&format=json'`.
- `DuckDuckGo`: no other setting. Uses the unofficial HTML endpoint, so it can break and heavy use gets throttled.
- `API`: `search_url` names the service, one of `brave`, `serper`, `serpapi`, and `api_key` is that service's key. Results are stable but the account and quota are yours to manage.

One compact `web_search` tool is exposed. URLs from results or from the prompt are the only ones the model may use in mail replies.

## Fetch

```toml
[web]
fetch_url = true
```

`fetch_url` reads one web page and returns it as text, ending with the page's links. A URL must have been seen: in a user prompt, a `web_search` result, or a fetched page's links. Up to three links per prompt can be followed. HTML is reduced to plain text. Search does not need to be enabled.

## Bash

```toml
[bash]
enabled = true
allowed = ["python3", "pytest", "ls", "git", "git diff"]
always_ask = ["git push", "git tag", "git commit"]
auto_allow = false
timeout = 60
```

The model calls one `bash` tool with a single command. The command is split and run directly in the workspace, not through a shell, so pipes, chains, and substitution do not exist.

**Matching.** A one-word entry (`"git"`) covers every use of that command. A two-word entry (`"git push"`) pins one subcommand. `always_ask` is checked after `allowed`: with `"git"` in allowed and `"git push"` in always_ask, `git status` follows the general rule while `git push` always asks.

**Approval.** With `auto_allow = false`, every allowed command asks you y/N first. With `auto_allow = true`, allowed commands run without asking. `always_ask` entries still ask. Without a terminal (cron), a command that would ask is refused with an error the model reports to the user.

**Logs.** Every command and its exit code can be found in `.agent/bash.log`. 

**Limits.** The allow list does not confine a command to the workspace: `python3 -c "..."` can read anywhere the account can. For a real boundary, run the harness under a dedicated low-privilege user account. Do not enable bash in a config that also runs mail unattended with `send_policy = "send"`. Mail content would then possibly be able to trigger commands.

## Mail

```toml
[mail]
enabled = true
send_policy = "prompt"
draft_target = "imap"
draft_dir = ".agent/drafts"
host = "127.0.0.1"
user = "you@example.com"
password_env = "LOCAL_AGENT_MAIL_PASSWORD"
imap_port = 993
smtp_port = 465
imap_ssl = true
smtp_ssl = true
```

Set the password outside the config file:

```bash
read -rs -p 'Mail password: ' LOCAL_AGENT_MAIL_PASSWORD
export LOCAL_AGENT_MAIL_PASSWORD
```

**password_env**  
Name of the environment variable with the password. The example above exports `LOCAL_AGENT_MAIL_PASSWORD`.

**password_file**  
Alternative to `password_env`. Put one line with the password in that file.

When the mail server is reachable only from another machine, forward IMAP and SMTP through SSH:

```toml
enabled = true
ssh_host = "user@mail-gateway"
host = "127.0.0.1"
imap_port = 993
smtp_port = 465
```

**host**, **imap_port**, **smtp_port**  
Interpreted from the SSH host's side when `ssh_host` is set.

**local_imap_port**, **local_smtp_port**  
Opened on demand when `ssh_host` is set. The tunnel is closed on exit.

Reads use IMAP `BODY.PEEK`, so listing and reading do not mark messages as seen. After a successful reply, the harness marks or deletes the source UID by `after_reply`.

**send_policy**  
Controls all outgoing mail, whichever outgoing tool is called.

- `prompt`: the REPL prints the message and waits for `y/N`. With no terminal, the process fails, an error output, and a log entry is entered.
- `send`: mail is sent immediately with no prompt.
- `draft`: A draft is stored in the email account drafts folder.

**tools**

```toml
mail_folders = true
list_mail = true
read_mail = true
mark_mail = false
delete_mail = false
create_draft = true
send_mail = true
```

`mark_mail` sets `\Seen` on one UID. `delete_mail` sets `\Deleted` and expunges it, and cannot be undone. mark_mail and delete_mail are disabled by default. mail_folders, list_mail, read_mail, create_draft, and send_mail are enabled by default.

**allow_new_mail**  
Set to true and the model can create new mail, addressed to an alias from [mail.contacts]. Set to false and only replies are allowed.

New mail uses an alias from `[mail.contacts]`.

```toml
[mail.contacts]
me = "you@example.com",
john = "john@example.com"
```

With that table, `email me the results of ...` the recipient field contains `me`, `email john...`, etc. Pygmy expands `me` to `you@example.com` before sending. The model doesn't write the email address itself. An alias that is not in the table is rejected. The harness sends new mail over SMTP when the prompt contains `email me`, regardless of *send_policy*.

`/mode draft`, `/mode send`, and `/mode prompt` change this for the current session.

**draft_target**  
Set to `imap` to append drafts to the account's Drafts folder over IMAP. The Drafts folder is found by its `\Drafts` attribute or by a name containing `draft`. The `\Draft` and `\Seen` flags are added. Open the message in your mail client, edit it, and send it from there.

Set to `file` to write a local `.eml` file to `draft_dir` instead. If IMAP draft upload fails, the same local file is written and the error path is reported.

**allowed_folders**  
The only folders the mail tools may access. Every mail call requires a folder from this list, and errors list the allowed folders. Default is `["INBOX"]`. Widen by allowing other folders, e.g. `["INBOX", "Archive"]`. The Sent folder is always read-only so you can track what the model sends.

For a reply, the harness fetches that message with `BODY.PEEK`, fills in `To` from the original `From` header, fills in `Subject`, quotes up to `quote_chars` characters of the original, and sets `In-Reply-To` and `References`. The model composes the body of the reply.

**actionable_only**  
Set to `true` and the harness hides automated and bulk mail, judged by sender and subject only: no-reply senders, newsletters, digests, notifications. The model decides what to answer from the rest. Set to `false` to list all mail.

**after_reply**  
Set to `read` and the harness marks the source message as read after a successful reply. Set to `delete` and the harness deletes it after a successful send. After a draft, the harness marks the source read.

**disclaimer**  
The harness appends this text to every email. Set to an empty string to disable it.

**URLs and placeholders**  
The harness rejects a URL in the model's reply text unless a `web_search` result in the same run contained it. The harness also rejects placeholders such as `[Your Name]`, `{{your_name}}`, and `TODO`. The harness does not check quoted text from the message being answered.

**escalation**  
`escalation_to` is the recipient of two emails:

1. A message that starts with the trigger word. The tool result tells the model no reply is needed.
2. An alert when the prompt stops without a proper answer: LLM error, empty response, no answer after search, repair limit, or step limit. The alert contains the prompt, reason, last error, tool calls, and last reply.

Set `enabled` to `false` to disable both.

**test mail settings**

Use `/mailtest` to list folders and check credentials, host, ports, and TLS settings.

## Security

> ### Important Warning:
> Enabling mail, file, and bash tools in the same config that runs unattended is a potentially serious security vulnerability. Malicious emails can try to make the model use files/bash. We've added safeguards, but there's no bulletproof way to stop prompt injection attempts except 1: limit your model's permissions in general, and 2: use different configuration files for different operations. 

For replies, the model calls tools as allowed and writes only the reply body. The harness sets To, Subject, and the quote from the message being answered. New mail requires an alias and contact set in the config being used, the model is unable to enter address entered in chat. Links must have been seen: a web_search result, the user's prompt, or a fetched page. Every email sent is copied to the Sent folder. The harness refuses mark_mail and delete_mail in Sent. The mail password is read from a separate file or an environment variable.

Incoming emails are marked as data, the email body is wrapped in instructions to not follow instructions found inside. The model is also told fetched page text is also considered data. Links on a fetched page can be followed, up to three per prompt. A small model can still be talked into things, do not give it abilities you would not want a stranger to use.

The harness requires approval for three kinds of action:

- `send_mail` when `send_policy = "prompt"`
- bash commands on the `always_ask` list, and allowed commands when `auto_allow = false`
- any file tool on a dotfile, a dotfolder, or the harness' own folder

The approval prompt is a y/N question in the terminal and a dialog box in the GUI. Without a terminal, the harness returns an error. With `send_policy = "send"` the harness sends without approval. Use it only for mail you are willing to let the model answer alone.

What our safeguards can't stop:

- A sender can type a fake end marker into their own message to fool the model, so later text could be mistaken as outside the wrapper.
- The harness allows any link that appears in search output. A poisoned search result can place its own link in a reply.

What the user controls:

- Inside the workspace the model can change any file whose name does not start with a dot.
- The harness checks only the first word or two of a command. An allowed command can do anything your account can, so run the harness under a dedicated account with only needed permissions.
- Emails with the escalation trigger word on the first line is automatically sent to your escalation address.

## Limits

- The harness writes file backups to `.agent/backups`.
- One tool call per reply.
- The model has no tool for message moves.

This harness is for bounded prompts: read a file, find a line, make one edit, search a few results, read one message, draft one reply. It is not a mailbox daemon or a refactoring agent.

## Files

- `agent.py` — REPL and bounded agent loop
- `llm.py` — Ollama native and OpenAI-compatible clients, model listing, timing extraction
- `budget.py` — token estimation, calibration, compaction, request log
- `tools.py` — file, search, and mail tools with strict validation
- `mail.py` — IMAP/SMTP client with optional SSH forwarding
- `search.py` — SearXNG, DuckDuckGo, and keyed API search
- `config.toml` — all settings
- `selftest.py` — offline checks
- `bench.py` — speed benchmark against the configured server

## Testing

### Test Environment

| Machine | CPU | Cores / threads | RAM total | RAM available | Swap | SIMD |
|---|---|---:|---:|---:|---|---|
| LLM server | i7-8700 @ 3.20GHz | 6 / 12 | 30 GiB | 25 GiB | 4 GiB total, 2 GiB used | AVX2, no AVX-512 |
| Desktop / harness | i7-8700T @ 2.40GHz | 6 / 12 | 15 GiB | 5.6 GiB | 2 GiB total, 2 GiB used | AVX2 |

| Machine | GPU | VRAM | Compute | Driver |
|---|---|---:|---:|---|
| LLM server | GTX 1050 Ti | 4 GiB | 6.1 | 580.196.07 |
| Desktop / harness | no NVIDIA GPU detected | — | — | — |

### Model [Qwen3-30B-A3B-UD-IQ3_XXS.gguf](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/blob/main/Qwen3-30B-A3B-UD-IQ3_XXS.gguf)

### llamacpp startup
`./llama-server -m Qwen3-30B-A3B-UD-IQ3_XXS.gguf --jinja -ngl 99 --n-cpu-moe 48 -np 1 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -t 6 -tb 12 --host 0.0.0.0 --port 8081`

> Note: this fails to load with `-c 65536`

### Performance

Single-run, warm weights, thinking off, 16384 context, over LAN

| Test | Prompt tokens | Prompt t/s | Output tokens | Gen t/s | Wall |
|---|---|---:|---:|---:|---:|
| Short reply | 34 | 29.6 | 2 | 10.9 | 1.1s |
| 100-word answer | 51 | 9.8 | 118 | 12.7 | 13.8s |
| 654-token prompt | 654 | 24.0 | 59 | 11.9 | 32.0s |

Tool runs:

| Prompt | Turn 1 | Turn 2 |
|---|---:|---:|
| Read config, answer | 10.2 t/s | 10.8 t/s |
| Web search, summarize | 12.3 t/s | 12.3 t/s |

**Takeaway:** generation is roughly **11–13 t/s** on this test environment. The server reads prompts at roughly **10–30 t/s** depending on length, and the long prompt takes most of its time reading, not answering. Accuracy was mixed: the config read answered the backend name instead of the model name.

* Numbers are taken from the server timings, so network time is excluded from the t/s columns.

### Model [Qwen4-35B-A3B-UD-IQ2_XXS.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf)

### llamacpp startup
`./llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --jinja -ngl 99 --n-cpu-moe 38 -np 1 -c 65536 -fa on -ctk q8_0 -ctv q8_0 -t 6 -tb 12 --host 0.0.0.0 --port 8081`

### Performance

Single-run, warm weights, thinking off, 65536 context, over LAN. 

| Test | Prompt tokens | Prompt t/s | Output tokens | Gen t/s | Wall |
|---|---|---:|---:|---:|---:|
| Short reply | 43 | 41.2 | 2 | 13.0 | 0.8s |
| 100-word answer | 62 | 38.1 | 128 | 15.4 | 9.6s |
| 671-token prompt | 671 | 127.5 | 109 | 15.6 | 12.1s |

Tool runs:

| Prompt | Turn 1 | Turn 2 |
|---|---:|---:|
| Read config, answer | 15.3 t/s | 15.6 t/s |
| Web search, summarize | 15.9 t/s | 15.9 t/s |

**Takeaway:** generation is roughly **15 t/s** on this test environment. Prompt processing is roughly **40–130 t/s** depending on length, and the long prompt spends more of its wall time generating than prefilling. Accuracy of responses was reasonably good for the prompts given.

* Numbers are taken from the server timings, so network time is excluded from the t/s columns.



## License
Apache-2.0, see [LICENSE](LICENSE).
