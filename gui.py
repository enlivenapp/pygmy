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
"""Pygmy GUI chat. Tkinter front-end over the same Agent loop.

Usage:
    python3 gui.py [FOLDER] [--config PATH]

With no FOLDER, a folder picker opens. The folder becomes the workspace, so a
file manager "Open with..." that passes the clicked folder works directly.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import queue
import re
import sys
import threading
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:  # Tkinter is a separate package on some distros.
    tk = None
    filedialog = messagebox = ttk = None

# Terminal color codes are stripped from text shown in the GUI transcript.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _clean_folder(value: str) -> str:
    if value.startswith("file://"):
        value = value[7:]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Pygmy GUI chat.")
    parser.add_argument("folder", nargs="?", help="workspace folder")
    parser.add_argument("--config", help="path to config.toml")
    args = parser.parse_args()

    if tk is None:
        print("Pygmy GUI needs Tkinter. Install python3-tk.", file=sys.stderr)
        return 2

    config_path = (
        Path(args.config).expanduser().resolve()
        if args.config
        else Path(__file__).with_name("config.toml")
    )

    root = tk.Tk()
    root.title("Pygmy")
    root.geometry("760x560")

    if not config_path.exists():
        messagebox.showerror("Pygmy", f"missing config: {config_path}", parent=root)
        return 2

    # Dark theme over the ttk "clam" base. Everything is stdlib.
    bg = "#181a1f"
    panel = "#232833"
    fg = "#d7dae0"
    dim = "#8b919e"
    menu_colors = {
        "bg": bg,
        "fg": fg,
        "activebackground": "#39404d",
        "activeforeground": fg,
        "bd": 0,
    }
    root.configure(bg=bg)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(".", background=bg, foreground=fg, borderwidth=0)
    style.configure("TFrame", background=bg)
    style.configure(
        "TEntry",
        fieldbackground=panel,
        foreground=fg,
        insertcolor=fg,
        bordercolor=panel,
        lightcolor=panel,
        darkcolor=panel,
    )
    style.configure("TButton", background="#2c333f", foreground=fg, padding=(12, 6), borderwidth=0)
    style.map("TButton", background=[("active", "#39404d")])
    style.configure("TLabel", background=bg, foreground=dim)
    style.configure(
        "Vertical.TScrollbar",
        background=panel,
        troughcolor=bg,
        bordercolor=bg,
        arrowcolor=dim,
        lightcolor=panel,
        darkcolor=panel,
    )

    folder = _clean_folder(args.folder) if args.folder else ""
    if not folder:
        folder = filedialog.askdirectory(title="Pygmy workspace", parent=root)
        if not folder:
            return 0
    folder_path = Path(folder).expanduser().resolve()
    if not folder_path.is_dir():
        messagebox.showerror("Pygmy", f"not a directory: {folder_path}", parent=root)
        return 2
    os.chdir(folder_path)

    from agent import VERSION, Agent

    def show_about() -> None:
        messagebox.showinfo(
            "About Pygmy",
            f"Pygmy {VERSION}\nby EnlivenApp\n\n"
            "A deliberately small local-LLM tool harness.\n"
            "Apache-2.0, see LICENSE.",
            parent=root,
        )

    def approve_send(arguments: dict) -> bool:
        # Called from the worker thread. ask on the UI thread and wait.
        answer = {"ok": False}
        done = threading.Event()

        def ask() -> None:
            try:
                answer["ok"] = messagebox.askyesno(
                    "Send email?",
                    json.dumps(arguments, ensure_ascii=False)[:700],
                    parent=root,
                )
            finally:
                done.set()

        root.after(0, ask)
        done.wait()
        return answer["ok"]

    def approve_bash(command: str) -> bool:
        # Called from the worker thread. ask on the UI thread and wait.
        answer = {"ok": False}
        done = threading.Event()

        def ask() -> None:
            try:
                answer["ok"] = messagebox.askyesno(
                    "Run command?",
                    command[:700],
                    parent=root,
                )
            finally:
                done.set()

        root.after(0, ask)
        done.wait()
        return answer["ok"]

    def approve_files(name: str, path: str) -> bool:
        # Called from the worker thread. ask on the UI thread and wait.
        answer = {"ok": False}
        done = threading.Event()

        def ask() -> None:
            try:
                answer["ok"] = messagebox.askyesno(
                    f"Allow {name}?",
                    f"sensitive path: {str(path)[:700]}",
                    parent=root,
                )
            finally:
                done.set()

        root.after(0, ask)
        done.wait()
        return answer["ok"]

    agent = Agent(
        config_path,
        approve_send=approve_send,
        approve_bash=approve_bash,
        approve_files=approve_files,
    )

    transcript = tk.Text(
        root,
        wrap="word",
        state="disabled",
        bg=panel,
        fg=fg,
        insertbackground=fg,
        relief="flat",
        borderwidth=0,
        highlightthickness=0,
        padx=12,
        pady=10,
        font=("TkDefaultFont", 10),
    )
    transcript.tag_configure("user", foreground="#7fd18a", font=("TkDefaultFont", 10, "bold"))
    transcript.tag_configure("agent", foreground="#8ab8f0")
    transcript.tag_configure("status", foreground=dim)
    scroll = ttk.Scrollbar(root, orient="vertical", command=transcript.yview)
    transcript.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    transcript.pack(fill="both", expand=True)

    bottom = ttk.Frame(root, padding=(10, 10))
    bottom.pack(fill="x")
    entry = ttk.Entry(bottom, font=("TkDefaultFont", 11))
    entry.pack(side="left", fill="x", expand=True)
    send_btn = ttk.Button(bottom, text="Send", width=8)
    send_btn.pack(side="left", padx=(8, 0))

    status = ttk.Label(root, anchor="w", padding=(10, 4))
    status.pack(fill="x")

    work_q: queue.Queue = queue.Queue()

    def append(text: str, tag: str) -> None:
        transcript.configure(state="normal")
        transcript.insert("end", text + "\n\n", tag)
        transcript.see("end")
        transcript.configure(state="disabled")

    def set_busy(busy: bool) -> None:
        state = "disabled" if busy else "normal"
        entry.configure(state=state)
        send_btn.configure(state=state)
        status.configure(text="thinking..." if busy else "ready")
        if not busy:
            entry.focus_set()

    class Tap(io.TextIOBase):
        """Captures stdout and pushes whole lines to the queue as they arrive,
        so tool calls and turn stats show in the transcript while the
        model is still working."""

        def __init__(self) -> None:
            self.partial = ""
            self.raw: list[str] = []

        def write(self, text: str) -> int:
            self.raw.append(text)
            self.partial += text
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                clean = ANSI_RE.sub("", line).strip()
                if clean:
                    work_q.put(("line", clean))
            return len(text)

        def finish(self) -> None:
            clean = ANSI_RE.sub("", self.partial).strip()
            if clean:
                work_q.put(("line", clean))

    def work(text: str) -> None:
        answer = ""
        tag = "agent"
        tap = Tap()
        try:
            with contextlib.redirect_stdout(tap):
                if text.startswith("/"):
                    out = agent.run_command(text)
                    if out is not None:
                        answer, tag = out, "status"
                    else:
                        answer = agent.run_prompt(text)
                else:
                    answer = agent.run_prompt(text)
        except Exception as exc:  # noqa: BLE001
            answer, tag = f"error: {exc}", "status"
        tap.finish()
        work_q.put(("done", answer, tag, "".join(tap.raw)))

    def note(text: str, tag: str = "status") -> None:
        transcript.configure(state="normal")
        transcript.insert("end", text + "\n", tag)
        transcript.see("end")
        transcript.configure(state="disabled")

    def poll() -> None:
        try:
            item = work_q.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        if item[0] == "line":
            note(item[1])
        else:
            _, answer, tag, raw = item
            set_busy(False)
            if answer.strip():
                append(answer.strip(), tag)
            else:
                tail = [line for line in raw.strip().splitlines() if line.strip()][-6:]
                append("(no answer)\n" + "\n".join(tail), "status")
        poll()

    def submit(text: str) -> None:
        text = str(text).strip()
        if not text:
            return
        if str(entry.cget("state")) == "disabled":
            return
        if text == "/clear":
            agent.messages = []
            transcript.configure(state="normal")
            transcript.delete("1.0", "end")
            transcript.configure(state="disabled")
        append(f"You: {text}", "user" if not text.startswith("/") else "status")
        set_busy(True)
        threading.Thread(target=work, args=(text,), daemon=True).start()

    def send(_event=None) -> None:
        text = entry.get().strip()
        if not text:
            return
        entry.delete(0, "end")
        submit(text)

    def pick_workspace() -> None:
        folder = filedialog.askdirectory(title="Pygmy workspace", parent=root)
        if folder:
            submit(f"/workspace {Path(folder).expanduser().resolve()}")

    def select_all(widget) -> None:
        if isinstance(widget, tk.Entry):
            widget.select_range(0, "end")
        else:
            widget.tag_add("sel", "1.0", "end")

    def show_clip_menu(event) -> None:
        widget = event.widget
        menu = tk.Menu(root, tearoff=False, **menu_colors)
        menu.add_command(label="Cut", command=lambda: widget.event_generate("<<Cut>>"))
        menu.add_command(label="Copy", command=lambda: widget.event_generate("<<Copy>>"))
        menu.add_command(label="Paste", command=lambda: widget.event_generate("<<Paste>>"))
        menu.add_separator()
        menu.add_command(label="Select all", command=lambda: select_all(widget))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    transcript.bind("<Button-3>", show_clip_menu)
    entry.bind("<Button-3>", show_clip_menu)

    menubar = tk.Menu(root, **menu_colors)
    commands = tk.Menu(menubar, tearoff=False, **menu_colors)
    commands.add_command(label="Tools", command=lambda: submit("/tools"))
    commands.add_command(label="Stats", command=lambda: submit("/stats"))
    commands.add_command(label="Models", command=lambda: submit("/models"))
    commands.add_command(label="Mail test", command=lambda: submit("/mailtest"))
    mode_menu = tk.Menu(commands, tearoff=False, **menu_colors)
    for mode in ("prompt", "send", "draft"):
        mode_menu.add_command(label=mode, command=lambda m=mode: submit(f"/mode {m}"))
    commands.add_cascade(label="Mail mode", menu=mode_menu)
    commands.add_command(label="Workspace...", command=pick_workspace)
    commands.add_separator()
    commands.add_command(label="Clear conversation", command=lambda: submit("/clear"))
    menubar.add_cascade(label="Commands", menu=commands)
    help_menu = tk.Menu(menubar, tearoff=False, **menu_colors)
    help_menu.add_command(label="About Pygmy", command=show_about)
    menubar.add_cascade(label="Help", menu=help_menu)
    root.config(menu=menubar)

    send_btn.configure(command=send)
    entry.bind("<Return>", send)
    entry.focus_set()

    append(f"Workspace: {folder_path}", "status")
    set_busy(False)
    root.after(100, poll)

    try:
        root.mainloop()
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
