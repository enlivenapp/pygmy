#!/usr/bin/env python3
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
"""Offline checks for the parts that do not need Ollama. Run: python3 selftest.py"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent import system_assignment, validate_config
from budget import Budget
from mail import MailError, build_mail, is_actionable
from search import FetchError, fetch_page, html_to_text, page_links
from tools import ToolRegistry, apply_unified_diff, extract_urls


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"ok - {label}")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "hello.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        (root / "other.md").write_text("beta appears here\n", encoding="utf-8")

        budget = Budget(4096, 512, root / ".agent", root / ".agent" / "log.txt")
        tools = ToolRegistry(root, budget, None, 12, 3)

        check(not is_actionable("no-reply@example.com", "Your order shipped"), "automatic sender hidden")
        check(not is_actionable("rob@example.com", "Weekly newsletter"), "newsletter subject hidden")
        check(is_actionable("rob@example.com", "Support Ticket"), "clean sender and subject listed")
        check(is_actionable("rob@example.com", "FYI"), "plain message is not junk, so it is listed")

        all_off = {"read_file": False, "grep": False, "edit_file": False, "write_file": False}
        none_tools = ToolRegistry(root, budget, None, 12, 3, file_tools=all_off)
        none_names = {item["function"]["name"] for item in none_tools.schemas()}
        check(not none_names & {"read_file", "grep", "edit_file", "write_file"}, "file tools hidden when every switch is off")
        check(none_tools.execute("read_file", {"path": "hello.txt"}).startswith("ERROR:"), "read_file rejected when switched off")
        read_tools = ToolRegistry(
            root, budget, None, 12, 3, file_tools={"edit_file": False, "write_file": False}
        )
        read_names = {item["function"]["name"] for item in read_tools.schemas()}
        check({"read_file", "grep"} <= read_names and "edit_file" not in read_names, "read mode exposes reads only")
        check("write_file" not in read_names, "write_file hidden in read mode")
        check(tools.execute("read_file", {"path": ".agent/requests.log"}).startswith("ERROR:"), "hidden directory blocked")
        all_names = {item["function"]["name"] for item in tools.schemas()}
        check("write_file" in all_names, "all mode exposes write_file")

        result = tools.execute("write_file", {"path": "created.txt", "content": "new file\n"})
        check(result.startswith("OK: created"), "write_file creates new file")
        check((root / "created.txt").read_text() == "new file\n", "created file contents")
        check(
            tools.execute("write_file", {"path": "created.txt", "content": "again"}).startswith("ERROR:"),
            "write_file refuses overwrite",
        )
        check(
            tools.execute("write_file", {"path": "created.txt", "content": "again", "overwrite": True}).startswith("OK: updated"),
            "write_file overwrite with flag",
        )
        check(
            tools.execute("write_file", {"path": ".agent/new.txt", "content": "x"}).startswith("ERROR:"),
            "write_file hidden directory blocked",
        )

        check(tools.ask_required(".bashrc"), "dotfile path classified ask")
        check(tools.ask_required("sub/.secret"), "nested dotfile classified ask")
        check(tools.ask_required(".config/x"), "dot directory classified ask")
        check(not tools.ask_required("hello.txt"), "normal path classified auto")
        check(not tools.ask_required(""), "empty path classified auto")
        check(
            tools.execute("write_file", {"path": ".bashrc", "content": "x"}).startswith("ERROR:"),
            "dotfile write blocked without approval",
        )
        check(
            tools.execute("write_file", {"path": ".bashrc", "content": "x"}, approved=True).startswith("OK:"),
            "approved dotfile write allowed",
        )
        check(
            tools.execute("read_file", {"path": ".bashrc"}).startswith("ERROR:"),
            "dotfile read blocked without approval",
        )
        check(
            tools.execute("read_file", {"path": ".bashrc"}, approved=True).startswith(".bashrc lines"),
            "approved dotfile read allowed",
        )

        harness_dir = root / "harness"
        harness_dir.mkdir()
        (harness_dir / "agent.py").write_text("x = 1\n", encoding="utf-8")
        (root / "elsewhere.toml").write_text("x\n", encoding="utf-8")
        guarded = ToolRegistry(
            root, budget, None, 12, 3, protect_paths=[harness_dir, root / "elsewhere.toml"]
        )
        check(guarded.ask_required("harness/agent.py"), "harness file classified ask")
        check(
            guarded.execute("read_file", {"path": "harness/agent.py"}).startswith("ERROR:"),
            "harness file blocked without approval",
        )
        check(
            guarded.execute("read_file", {"path": "harness/agent.py"}, approved=True).startswith(
                "harness/agent.py lines"
            ),
            "approved harness read allowed",
        )
        check(guarded.ask_required("elsewhere.toml"), "protected config classified ask")
        check(
            guarded.execute("write_file", {"path": "elsewhere.toml", "content": "x"}).startswith("ERROR:"),
            "protected config blocked without approval",
        )
        check(not guarded.ask_required("hello.txt"), "normal path stays auto with protect list")

        diff = "--- a/hello.txt\n+++ b/hello.txt\n@@ -1,3 +1,3 @@\n alpha\n-beta\n+BETA\n gamma\n"
        patched = apply_unified_diff("alpha\nbeta\ngamma\n", diff)
        check("BETA" in patched, "apply unified diff")
        check(
            tools.execute("edit_file", {"path": "hello.txt", "diff": diff}).startswith("OK:"),
            "unified diff edit via tool",
        )

        result = tools.execute("edit_file", {"path": "hello.txt", "old": "gamma", "new": "GAMMA"})
        check(result.startswith("OK:"), "exact-string edit")
        check("GAMMA" in (root / "hello.txt").read_text(), "edit written to disk")
        backup = list((root / ".agent" / "backups").glob("hello.txt.*.bak"))
        check(len(backup) == 1, "backup created")

        result = tools.execute("edit_file", {"path": "hello.txt", "old": "missing", "new": "x"})
        check(result.startswith("ERROR:"), "missing text rejected")

        result = tools.execute("read_file", {"path": "hello.txt", "start": 2, "end": 3})
        check("BETA" in result and "GAMMA" in result, "read_file slice")

        result = tools.execute("grep", {"pattern": "(?i)beta", "limit": 10})
        check("hello.txt:2" in result and "other.md:1" in result, "grep recursive")

        result = tools.execute("read_file", {"path": "../outside.txt"})
        check(result.startswith("ERROR:"), "path escape blocked")

        result = tools.execute("bogus", {})
        check(result.startswith("ERROR:"), "unknown tool rejected")

        # fit() replaces a big tool result with a pointer and saves the full
        # text under state_dir.
        fat = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "tool", "content": "z" * 20000},
        ]
        budget.input_cap = 90
        trimmed = budget.fit(fat, [])
        stashed = list((root / ".agent").glob("*-trimmed.txt"))
        check(
            bool(stashed) and "z" * 100 in stashed[0].read_text(encoding="utf-8"),
            "fit saves the full tool result",
        )
        check("Full text:" in trimmed[2]["content"], "fit points at the saved file")
        budget.log_note("note check")
        check(
            "NOTE note check" in (root / ".agent" / "log.txt").read_text(),
            "log_note appends to the request log",
        )

        def rejected(cfg: dict) -> bool:
            try:
                validate_config(cfg)
            except SystemExit:
                return True
            return False

        check(rejected({"mail": {"enabled": True, "send_policy": "sned"}}), "bad send_policy rejected")
        check(
            rejected({"mail": {"enabled": True, "send_policy": "send", "send_mail": False}}),
            "send policy with send_mail off rejected",
        )
        check(
            rejected({"mail": {"enabled": True, "send_policy": "prompt", "send_mail": False}}),
            "prompt policy with send_mail off rejected",
        )
        check(
            rejected({"mail": {"enabled": True, "send_policy": "draft", "draft_target": "carrier-pigeon"}}),
            "bad draft_target rejected",
        )
        check(
            rejected({"mail": {"enabled": True, "send_policy": "draft", "after_reply": "expunge"}}),
            "bad after_reply rejected",
        )
        check(
            rejected({"mail": {"enabled": True}, "escalation": {"enabled": True, "escalation_to": ""}}),
            "escalation without address rejected",
        )
        check(
            rejected({"mail": {"enabled": False}, "escalation": {"enabled": True, "escalation_to": "x@y.z"}}),
            "escalation with mail disabled rejected",
        )
        check(
            rejected(
                {
                    "mail": {"enabled": True, "send_policy": "draft", "send_mail": False},
                    "escalation": {"enabled": True, "escalation_to": "x@y.z"},
                }
            ),
            "escalation with send_mail off rejected",
        )
        check(not rejected({"mail": {"enabled": False, "send_policy": "send"}}), "mail disabled ignores policy")
        check(
            not rejected({"mail": {"enabled": True, "send_policy": "draft", "send_mail": False}}),
            "draft policy with send_mail off accepted",
        )
        check(
            not rejected(
                {
                    "mail": {"enabled": True, "send_policy": "send", "send_mail": True},
                    "escalation": {"enabled": True, "escalation_to": "x@y.z"},
                }
            ),
            "valid send config accepted",
        )

        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        budget.input_cap = 90
        trimmed = budget.fit(messages, tools.schemas())
        check(len(trimmed) < len(messages) and trimmed[-1]["content"] == "u2", "history trimming keeps latest prompt")

        class FakeMail:
            user = "agent@example.com"
            disclaimer = "-- \nAI-generated message."

            def __init__(self):
                self.saved = []
                self.sent = []
                self.marked = []

            def folders(self) -> str:
                return "INBOX\nArchive"

            def find_sent_folder(self) -> str:
                return "Sent"

            def list_messages(self, folder="INBOX", limit=10, unread_only=False, actionable_only=True) -> str:
                return "UID 1 | sender@example.com | subject | date"

            def read_message(self, uid, folder="INBOX") -> str:
                return f"UID {uid}\nSubject: subject\n\nbody"

            def reply_context(self, uid, folder="INBOX"):
                return {
                    "from": "Rob W <sender@example.com>",
                    "to_address": "sender@example.com",
                    "subject": "test",
                    "date": "Mon, 1 Jan 2024 00:00:00 +0000",
                    "message_id": "<orig@example.com>",
                    "references": "<older@example.com>",
                    "quote": "> original line",
                    "actionable": True,
                }

            def mark_message(self, uid, folder="INBOX") -> str:
                self.marked.append((uid, folder))
                return f"OK: marked UID {uid} in {folder} as read"

            def delete_message(self, uid, folder="INBOX") -> str:
                return f"OK: deleted UID {uid} in {folder}"

            def save_draft(self, to, subject, body, cc="", in_reply_to="", references="") -> str:
                self.saved.append((to, subject, body, cc, in_reply_to, references))
                return "OK: draft saved in IMAP folder Drafts"

            def send_message(self, to, subject, body, cc="", in_reply_to="", references="") -> str:
                self.sent.append((to, subject, body, cc, in_reply_to, references))
                return f"OK: sent to {to}"

        fake = FakeMail()
        mail_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            mail_client=fake,
            contacts={"x": "x@example.com"},
            allow_new_mail=True,
        )
        names = [item["function"]["name"] for item in mail_tools.schemas()]
        check(
            {"send_mail", "create_draft", "read_mail"} <= set(names),
            "mail tools exposed",
        )
        check("mark_mail" not in set(names), "cleanup tool hidden from model")
        toggled = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            mail_client=FakeMail(),
            mail_tools={"mark_mail": True, "delete_mail": True},
        )
        toggled_names = {item["function"]["name"] for item in toggled.schemas()}
        check({"mark_mail", "delete_mail"} <= toggled_names, "mail tool switches expose mark and delete")
        check(
            toggled.execute("mark_mail", {"uid": "7", "folder": "INBOX"}).startswith("OK: marked UID 7"),
            "mark_mail works",
        )
        check(
            toggled.execute("delete_mail", {"uid": "7", "folder": "INBOX"}).startswith("OK: deleted UID 7"),
            "delete_mail works",
        )
        check(
            toggled.execute("delete_mail", {"uid": "7", "folder": "Archive"}).startswith("ERROR: folder not allowed"),
            "unlisted folder refused for delete_mail",
        )
        check(
            toggled.execute("mark_mail", {"uid": "7", "folder": "Junk"}).startswith("ERROR: folder not allowed"),
            "junk folder refused for mark_mail",
        )
        check(
            toggled.execute("delete_mail", {"uid": "x", "folder": "INBOX"}).startswith("ERROR:"),
            "delete_mail rejects a bad uid",
        )
        sent_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            mail_client=FakeMail(),
            allowed_folders=["INBOX", "Sent"],
            mail_tools={"mark_mail": True, "delete_mail": True, "list_mail": True, "read_mail": True},
        )
        check(
            sent_tools.execute("delete_mail", {"uid": "1", "folder": "Sent"}).startswith(
                "ERROR: the Sent folder is read-only"
            ),
            "Sent delete refused even when allowed",
        )
        check(
            sent_tools.execute("mark_mail", {"uid": "1", "folder": "sent"}).startswith(
                "ERROR: the Sent folder is read-only"
            ),
            "Sent mark refused case-insensitive",
        )
        check(
            sent_tools.execute("delete_mail", {"uid": "1", "folder": "INBOX"}).startswith("OK:"),
            "INBOX delete unaffected by Sent rule",
        )
        check(
            sent_tools.execute("list_mail", {"folder": "Sent"}).startswith("UID"),
            "Sent list allowed when listed",
        )
        check(
            sent_tools.execute("read_mail", {"uid": "1", "folder": "Sent"}).startswith("UID"),
            "Sent read allowed when listed",
        )
        off_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            mail_client=FakeMail(),
            mail_tools={"mail_folders": False, "list_mail": False, "read_mail": False},
        )
        off_names = {item["function"]["name"] for item in off_tools.schemas()}
        check(not ({"mail_folders", "list_mail", "read_mail"} & off_names), "mail tool switches hide reads")
        check(
            off_tools.execute("read_mail", {"uid": "7"}).startswith("ERROR:"),
            "read_mail rejected when switched off",
        )
        send_names = [
            item["function"]["name"]
            for item in ToolRegistry(root, budget, None, 12, 3, mail_client=fake, mail_mode="send").schemas()
        ]
        check("send_mail" in send_names and "create_draft" not in send_names, "send mode hides create_draft")
        draft_names = [
            item["function"]["name"]
            for item in ToolRegistry(root, budget, None, 12, 3, mail_client=fake, mail_mode="draft").schemas()
        ]
        check("create_draft" in draft_names and "send_mail" not in draft_names, "draft mode hides send_mail")
        disabled = ToolRegistry(
            root, budget, None, 12, 3, mail_client=fake, contacts={"x": "x@example.com"}
        )
        disabled_props = disabled.schemas()[-2]["function"]["parameters"]["properties"]
        check("to" not in disabled_props and "subject" not in disabled_props, "new mail fields hidden when disabled")
        check(
            disabled.execute("create_draft", {"to": "x", "subject": "s", "body": "b"}).startswith("ERROR: new mail is disabled"),
            "new mail rejected when disabled",
        )
        check("UID 1" in mail_tools.execute("list_mail", {"folder": "INBOX", "limit": 5}), "list_mail works")
        check(
            "UID 7" in mail_tools.execute("read_mail", {"uid": "7", "folder": "INBOX"}), "read_mail works"
        )
        check(not fake.marked, "read_mail does not mark seen")
        check(
            mail_tools.execute("list_mail", {"folder": "Trash"}).startswith("ERROR: folder not allowed"),
            "trash folder refused",
        )
        check(
            mail_tools.execute("read_mail", {"uid": "7", "folder": "Spam"}).startswith("ERROR: folder not allowed"),
            "spam folder refused",
        )
        check("UID 1" in mail_tools.execute("list_mail", {"folder": "inbox"}), "inbox allowed case-insensitive")
        wide = ToolRegistry(
            root, budget, None, 12, 3, mail_client=FakeMail(), allowed_folders=["INBOX", "Archive"]
        )
        check("UID 1" in wide.execute("list_mail", {"folder": "Archive"}), "configured folder allowed")
        reply_gate = ToolRegistry(root, budget, None, 12, 3, mail_client=FakeMail())
        check(
            reply_gate.execute("send_mail", {"body": "b", "reply_to_uid": "7"}).startswith(
                "ERROR: folder must be a non-empty string"
            ),
            "reply without folder rejected",
        )
        check(
            reply_gate.execute(
                "send_mail", {"body": "b", "reply_to_uid": "7", "folder": "Archive"}
            ).startswith("ERROR: folder not allowed"),
            "reply with unlisted folder rejected",
        )
        check(
            reply_gate.execute(
                "send_mail", {"body": "b", "reply_to_uid": "7", "folder": "INBOX"}
            ).startswith("OK:"),
            "reply with allowed folder works",
        )
        draft_result = mail_tools.execute("create_draft", {"to": "x", "subject": "test", "body": "b"})
        check("IMAP folder Drafts" in draft_result, "create_draft uses IMAP Drafts")
        check(fake.saved[-1][0] == "x@example.com", "contact alias resolves to address")
        unknown = mail_tools.execute(
            "create_draft", {"to": "bad@example.com", "subject": "test", "body": "b"}
        )
        check(unknown.startswith("ERROR: unknown contact alias"), "unconfigured address rejected")
        reply_result = mail_tools.execute(
            "create_draft",
            {
                "to": "wrong@example.com",
                "subject": "Wrong subject",
                "body": "Thanks",
                "reply_to_uid": "7",
                "folder": "INBOX",
            },
        )
        check(reply_result.startswith("OK:"), "reply draft works")
        _to, _subject, reply_body, _cc, in_reply_to, references = fake.saved[-1]
        check(_to == "sender@example.com", "reply address comes from original")
        check(_subject == "Re: test", "reply subject comes from original")
        check("> original line" in reply_body, "reply quotes original")
        check("On Mon, 1 Jan 2024" in reply_body, "reply labels original")
        check("AI-generated message" in reply_body, "disclaimer appended to drafts")
        check(in_reply_to == "<orig@example.com>", "reply sets In-Reply-To")
        check("<older@example.com>" in references, "reply carries References")
        check("<orig@example.com>" in references, "reply adds original Message-ID")

        guarded = ToolRegistry(
            root,
            budget,
            lambda _query: "https://good.example/install",
            12,
            3,
            mail_client=fake,
            verified_urls=extract_urls("https://good.example/install"),
            contacts={"x": "x@example.com"},
            allow_new_mail=True,
        )
        bad_url = guarded.execute(
            "create_draft",
            {"to": "x", "subject": "s", "body": "See https://bad.example/install"},
        )
        check(bad_url.startswith("ERROR: unverified URL"), "unverified URL rejected")
        check(len(fake.saved) == 2, "blocked draft not saved")
        good_url = guarded.execute(
            "create_draft",
            {"to": "x", "subject": "s", "body": "See https://good.example/install"},
        )
        check(good_url.startswith("OK:"), "verified URL allowed")
        saved_before = len(fake.saved)
        placeholder = guarded.execute(
            "create_draft",
            {"to": "x", "subject": "s", "body": "Best,\n[Your Name]"},
        )
        check(placeholder.startswith("ERROR: placeholder"), "placeholder rejected")
        check(len(fake.saved) == saved_before, "blocked placeholder draft not saved")
        reference = guarded.execute(
            "create_draft",
            {"to": "x", "subject": "s", "body": "See [1] for details"},
        )
        check(reference.startswith("OK:"), "numbered reference allowed")
        file_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            mail_client=FakeMail(),
            draft_target="file",
            contacts={"x": "x@example.com"},
            allow_new_mail=True,
        )
        check(
            file_tools.execute("create_draft", {"to": "x", "subject": "test", "body": "b"}).startswith("OK: local draft saved to"),
            "file draft mode works",
        )
        check(len(list((root / ".agent" / "drafts").glob("*.eml"))) == 1, "draft file written")
        check(
            mail_tools.execute("send_mail", {"to": "x", "subject": "s", "body": "b"}).startswith("OK:"),
            "send_mail works",
        )
        check("AI-generated message" in fake.sent[-1][2], "disclaimer appended to sends")
        check(
            mail_tools.execute("send_mail", {"to": "x\nBcc: y@z", "subject": "s", "body": "b"}).startswith("ERROR:"),
            "send_mail rejects bad arguments",
        )

        try:
            build_mail({"enabled": True, "user": ""})
        except MailError:
            check(True, "mail without user rejected")
        else:
            check(False, "mail without user rejected")

        import search as search_mod
        from search import SearchError, perform_search

        original_get = search_mod._get
        search_mod._get = lambda url, headers=None: bytes(
            '{"results": ['
            '{"title": "t1", "url": "https://one.example/a", "content": "c1"},'
            '{"title": "t2", "url": "https://two.example/b", "content": "c2"}'
            ']}'
            , "utf-8"
        )
        searx = perform_search("searxng", "http://searx.example", "", "q", 3)
        check("https://one.example/a" in searx and "t2" in searx, "searxng provider parses JSON")

        search_mod._get = lambda url, headers=None: bytes(
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freal.example%2Fx&amp;rut=abc">'
            'Site <b>title</b></a>'
            '<a class="result__snippet">a snip</a>'
            '<a class="result__a" href="https://plain.example/y">Second</a>'
            '<a class="result__snippet">another snip</a>'
            , "utf-8"
        )
        ddg = perform_search("DuckDuckGo", "", "", "q", 3)
        check("https://real.example/x" in ddg and "Site title" in ddg, "duckduckgo provider unwraps and parses")
        check("https://plain.example/y" in ddg and "another snip" in ddg, "duckduckgo direct link kept")
        search_mod._get = original_get

        try:
            perform_search("nonsense", "", "", "q", 3)
        except SearchError:
            check(True, "unknown search provider rejected")
        else:
            check(False, "unknown search provider rejected")
        try:
            perform_search("searxng", "", "", "q", 3)
        except SearchError:
            check(True, "searxng without url rejected")
        else:
            check(False, "searxng without url rejected")

        # fetch_url: seen URLs pass, unseen ones are refused.
        fetch_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            fetch_call=lambda url: ("PAGE TEXT for " + url, []),
            verified_urls=extract_urls("summarize https://good.example/page please"),
        )
        fetch_names = {item["function"]["name"] for item in fetch_tools.schemas()}
        check("fetch_url" in fetch_names, "fetch_url listed when enabled")
        check("fetch_url" not in {i["function"]["name"] for i in tools.schemas()}, "fetch_url hidden when disabled")
        check(
            "PAGE TEXT" in fetch_tools.execute("fetch_url", {"url": "https://good.example/page"}),
            "URL from the prompt is fetched",
        )
        check(
            "PAGE TEXT" in fetch_tools.execute("fetch_url", {"url": "https://GOOD.example/page."}),
            "case and trailing punctuation still match a seen URL",
        )
        check(
            fetch_tools.execute("fetch_url", {"url": "https://evil.example/x"}).startswith("ERROR:"),
            "unseen URL refused",
        )
        grep_unlimited = ToolRegistry(root, budget, None, 0, 3)
        check(
            "beta" in grep_unlimited.execute("grep", {"pattern": "beta"}),
            "grep_results 0 shows every match",
        )

        # fetch_url follows links: page links count as seen, three follows
        # per prompt, and a page link is valid in a mail reply.
        chain_pages = {
            "https://seed.example/0": ("start\n", [("next", "https://seed.example/1")]),
            "https://seed.example/1": ("one\n", [("more", "https://seed.example/2")]),
            "https://seed.example/2": ("two\n", [("again", "https://seed.example/3")]),
            "https://seed.example/3": ("three\n", [("last", "https://seed.example/4")]),
            "https://seed.example/4": ("four\n", []),
        }
        chain = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            fetch_call=lambda url: chain_pages[url],
            verified_urls=extract_urls("https://seed.example/0"),
        )
        first = chain.execute("fetch_url", {"url": "https://seed.example/0"})
        check(
            "next | https://seed.example/1" in first,
            "fetch result lists the page's links",
        )
        check(
            "one\n" in chain.execute("fetch_url", {"url": "https://seed.example/1"}),
            "first followed link fetched",
        )
        check(
            "two\n" in chain.execute("fetch_url", {"url": "https://seed.example/2"}),
            "second followed link fetched",
        )
        check(
            "three\n" in chain.execute("fetch_url", {"url": "https://seed.example/3"}),
            "third followed link fetched",
        )
        check(
            chain.execute("fetch_url", {"url": "https://seed.example/4"}).startswith("ERROR:"),
            "fourth followed link refused",
        )
        chain.fetch_depth = 0
        check(
            "four\n" in chain.execute("fetch_url", {"url": "https://seed.example/4"}),
            "follow steps reset each prompt",
        )
        mail_chain = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            fetch_call=lambda url: ("page\n", [("docs", "https://seen.example/x")]),
            verified_urls=extract_urls("https://seed.example/0"),
            mail_client=FakeMail(),
        )
        mail_chain.execute("fetch_url", {"url": "https://seed.example/0"})
        check(
            mail_chain.execute(
                "send_mail", {"body": "see https://seen.example/x", "reply_to_uid": "7", "folder": "inbox"}
            ).startswith("OK"),
            "a link from a fetched page is valid in a mail reply",
        )
        check(
            tools.execute("fetch_url", {"url": "https://good.example/page"}).startswith("ERROR:"),
            "fetch_url rejected when switched off",
        )

        # A truncated tool result is saved under state_dir; the model is told
        # to read that path back, so reads must work after the y/N approval.
        stash = root / ".agent" / "0001-fetch.txt"
        stash.write_text("stash header\n" + "truncated page text\n" * 50, encoding="utf-8")
        check(
            "truncated page text" in tools.execute("read_file", {"path": ".agent/0001-fetch.txt"}, approved=True),
            "saved result readable with approval",
        )
        check(
            "matches" in tools.execute("grep", {"pattern": "truncated", "path": ".agent/0001-fetch.txt"}, approved=True),
            "saved result greppable with approval",
        )
        check(
            tools.execute("read_file", {"path": ".agent/0001-fetch.txt"}).startswith("ERROR:"),
            "saved result refused without approval",
        )
        check(
            tools.execute(
                "edit_file", {"path": ".agent/0001-fetch.txt", "old": "stash header", "new": "edited header"}, approved=True
            ).startswith("OK:"),
            "approval allows an edit in state_dir",
        )
        check(
            tools.execute("write_file", {"path": ".agent/new.txt", "content": "x"}, approved=True).startswith("OK:"),
            "approval allows a write in state_dir",
        )
        check(
            tools.execute("write_file", {"path": ".agent/other.txt", "content": "x"}).startswith("ERROR:"),
            "state_dir still blocked without approval",
        )
        # The same rule for a skipped folder that is not hidden: the prompt
        # must fire, and approval must open it.
        node_dir = root / "node_modules"
        node_dir.mkdir(exist_ok=True)
        (node_dir / "pkg.txt").write_text("package text", encoding="utf-8")
        check(tools.ask_required("node_modules/pkg.txt"), "skipped folder classified ask")
        check(
            tools.execute("read_file", {"path": "node_modules/pkg.txt"}).startswith("ERROR:"),
            "skipped folder blocked without approval",
        )
        check(
            "package text" in tools.execute("read_file", {"path": "node_modules/pkg.txt"}, approved=True),
            "approval opens a skipped folder",
        )

        # The assignment is the only prompt text a user writes. Empty or
        # missing adds nothing; the procedural text comes from code.
        check(system_assignment({}) == "", "missing assignment adds nothing")
        check(
            system_assignment({"system_prompt": {"assignment": ""}}) == "",
            "empty assignment adds nothing",
        )
        check(
            system_assignment({"system_prompt": {"assignment": " Triage support mail. "}})
            == "Triage support mail.",
            "assignment trimmed and used as written",
        )
        try:
            system_assignment({"system_prompt": {"assignment": 5}})
        except SystemExit:
            check(True, "non-string assignment rejected")
        else:
            check(False, "non-string assignment rejected")

        # The sample config holds only the assignment key in its
        # system_prompt section.
        import tomllib

        sample = tomllib.loads(
            Path(__file__).with_name("config-sample.toml").read_text(encoding="utf-8")
        )
        check(
            set(sample.get("system_prompt", {})) == {"assignment"},
            "sample [system_prompt] holds only assignment",
        )

        # Fetched HTML becomes plain text: no scripts, no tags, entities decoded.
        noisy = (
            "<html><head><style>.x{color:red}</style><title>Hi</title></head>"
            "<body><p>alpha &amp; beta</p><script>alert(1)</script><p>gamma</p></body></html>"
        )
        text = html_to_text(noisy)
        check("alert" not in text and "color" not in text, "script and style content removed")
        check("alpha & beta" in text and "gamma" in text, "text kept and entities decoded")
        try:
            fetch_page("ftp://example.com/file")
        except FetchError:
            check(True, "non-http scheme refused")
        else:
            check(False, "non-http scheme refused")
        try:
            fetch_page("https://")
        except FetchError:
            check(True, "URL without a host refused")
        else:
            check(False, "URL without a host refused")
        # restrict_urls off allows any URL; url_depth caps follows.
        open_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            fetch_call=lambda url: ("OPEN BODY\n", []),
            restrict_urls=False,
        )
        check(
            "OPEN BODY" in open_tools.execute("fetch_url", {"url": "https://any.example/x"}),
            "restrict_urls false allows unseen URLs",
        )
        check(
            "OPEN BODY" in open_tools.execute("fetch_url", {"url": "https://seed.example/0"}),
            "restrict_urls false fetches without a seen set",
        )
        shallow = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            fetch_call=lambda url: chain_pages[url],
            verified_urls=extract_urls("https://seed.example/0"),
            url_depth=2,
        )
        check(
            "Links on this page" in shallow.execute("fetch_url", {"url": "https://seed.example/0"}),
            "seed fetch under url_depth works",
        )
        check(
            "one\n" in shallow.execute("fetch_url", {"url": "https://seed.example/1"}),
            "first follow under url_depth 2",
        )
        check(
            "two\n" in shallow.execute("fetch_url", {"url": "https://seed.example/2"}),
            "second follow under url_depth 2",
        )
        check(
            shallow.execute("fetch_url", {"url": "https://seed.example/3"}).startswith("ERROR:"),
            "url_depth 2 refuses the third follow",
        )

        original_open = search_mod.urllib.request.urlopen

        def fake_open(request, timeout=None):
            captured.update({name.lower(): value for name, value in request.header_items()})
            return type(
                "FakeResponse",
                (),
                {
                    "headers": {"Content-Type": "text/html; charset=utf-8"},
                    "read": lambda self, n: noisy.encode("utf-8"),
                    "geturl": lambda self: "https://good.example/page",
                    "__enter__": lambda self: self,
                    "__exit__": lambda self, *exc: False,
                },
            )()

        captured: dict[str, str] = {}
        search_mod.urllib.request.urlopen = fake_open
        try:
            page, links = fetch_page("https://good.example/page", headers={"Authorization": "Bearer test-token"})
        finally:
            search_mod.urllib.request.urlopen = original_open
        check("alpha & beta" in page and "alert" not in page, "fetch_page reduces an HTML page to text")
        check(
            captured.get("authorization") == "Bearer test-token",
            "fetch_page attaches the auth header",
        )

        # A relative link resolves against the page address.
        resolved = page_links(
            '<a href="adext">Extension Registry</a>',
            "https://pubvanacms.com/docs/dev/v/3.0/",
        )
        check(
            resolved and resolved[0][1] == "https://pubvanacms.com/docs/dev/v/3.0/adext",
            "relative link resolved against the page address",
        )

        bash_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            bash_config={
                "enabled": True,
                "allowed": ["python3", "git"],
                "always_ask": ["git push"],
                "auto_allow": True,
                "timeout": 10,
            },
        )
        bash_names = {item["function"]["name"] for item in bash_tools.schemas()}
        check("bash" in bash_names, "bash tool exposed")
        check(bash_tools.bash_classify("git push origin main") == "ask", "always_ask beats allowed")
        check(bash_tools.bash_classify("git status") == "auto", "one-word entry covers subcommands")
        check(bash_tools.bash_classify('python3 -c "print(1)"') == "auto", "allowed command matches with arguments")
        check(bash_tools.bash_classify("rm -rf /") == "not_allowed", "unlisted command rejected")
        run = bash_tools.execute("bash", {"command": 'python3 -c "print(40 + 2)"'})
        check(run.startswith("42"), "bash runs a command and returns output")
        check(
            bash_tools.execute("bash", {"command": "git push"}).startswith("ERROR: approval required"),
            "always_ask asks even with auto_allow",
        )
        check(
            bash_tools.execute("bash", {"command": "nonsense"}).startswith("ERROR: command not allowed"),
            "unknown command rejected",
        )
        check((root / ".agent" / "bash.log").exists(), "bash command logged")
        ask_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            bash_config={"enabled": True, "allowed": ["python3"]},
        )
        check(ask_tools.bash_classify("python3 -V") == "ask", "auto_allow off asks for allowed commands")
        check(
            ask_tools.execute("bash", {"command": 'python3 -c "print(1)"'}).startswith("ERROR: approval required"),
            "approval required when auto_allow is false",
        )
        slow_tools = ToolRegistry(
            root,
            budget,
            None,
            12,
            3,
            bash_config={"enabled": True, "allowed": ["python3"], "auto_allow": True, "timeout": 1},
        )
        check(
            slow_tools.execute("bash", {"command": 'python3 -c "import time; time.sleep(3)"'}).startswith(
                "ERROR: timed out"
            ),
            "bash timeout enforced",
        )

        print("all self-tests passed")


if __name__ == "__main__":
    main()
