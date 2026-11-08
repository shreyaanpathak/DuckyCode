#!/usr/bin/env python3
"""Drive the orchestrator like the VS Code extension does, applying its edits to an in-memory document.

Prototype of the extension's editing logic (insert targets, replace with gliding over unchanged lines,
interrupt + redirect), and an end-to-end test of the out-of-order stream format against the real model.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time

BIN = "/home/pathak.shr/duckycode/target/release/duckycode"
FILE = os.environ.get("DEMO_FILE", "/scratch/pathak.shr/demo/forecast.py")
REQUEST = os.environ.get("REQUEST", "Add an LRU cache class with get and put that are both O(1), "
                                    "and a cached_forecast(city) helper that uses it.")
INTERJECT_AT = int(os.environ.get("INTERJECT_AT", "0"))      # applied tokens before interjecting (0 = never)
INTERJECTION = os.environ.get("INTERJECTION", "Can you also make entries expire after a minute?")


class Doc:
    """Editor model: text, typing offset, and replace state."""

    def __init__(self, text):
        self.text = text
        self.offset = len(text)
        self.line_start = self.offset
        self.rep = None  # replace state: dict(start, original, old_lines, held, gliding)
        self.applied = 0
        self.return_to = None  # where typing was before jumping up to the imports

    def _shift_return(self, at, delta):
        if self.return_to is not None and at <= self.return_to:
            self.return_to = max(at, self.return_to + delta)

    # --- insert targets -------------------------------------------------------------------------
    def _line_offsets(self):
        offs, pos = [], 0
        for line in self.text.splitlines(keepends=True):
            offs.append(pos)
            pos += len(line)
        return offs, self.text.splitlines(keepends=True)

    def move_to(self, at):
        offs, lines = self._line_offsets()
        words = at.split()
        if words[0] == "back":
            if self.return_to is not None:
                self.offset = self.return_to
            self.return_to = None
            self.line_start = self.offset
            return
        self.return_to = self.offset if words[0] == "imports" else None
        if words[0] == "end":
            if self.text and not self.text.endswith("\n"):
                self.text += "\n"
            self.offset = len(self.text)
        elif words[0] == "imports":
            last = -1
            for i, l in enumerate(lines[:80]):
                if re.match(r"(import |from \S+ import )", l):
                    last = i
            self.offset = offs[last] + len(lines[last]) if last >= 0 else 0
        elif words[0] in ("before", "after") and len(words) > 1:
            name = words[1].split("(")[0].split(".")[-1]
            pat = re.compile(rf"^(\s*)(async\s+)?(def|class)\s+{re.escape(name)}\b")
            idx = next((i for i, l in enumerate(lines) if pat.match(l)), None)
            if idx is None:
                print(f"   !! insert target not found: {at!r} -> end of file")
                return self.move_to("end")
            if words[0] == "before":
                while idx > 0 and lines[idx - 1].lstrip().startswith("@"):
                    idx -= 1
                self.offset = offs[idx]
            else:
                indent = len(lines[idx]) - len(lines[idx].lstrip())
                j = idx + 1
                while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent):
                    j += 1
                self.offset = offs[j] if j < len(lines) else len(self.text)
        # like the extension's openLine(): break the line so typing never joins the code after it
        if self.offset < len(self.text) and self.text[self.offset] != "\n":
            self.text = self.text[:self.offset] + "\n" + self.text[self.offset:]
        self.line_start = self.offset

    # --- replace -------------------------------------------------------------------------------
    def begin_replace(self, search):
        want = [l.rstrip() for l in search.splitlines()]
        while want and not want[0]:
            want.pop(0)
        while want and not want[-1]:
            want.pop()
        offs, lines = self._line_offsets()
        for norm in (lambda s: s.rstrip(), lambda s: s.strip()):
            w = [norm(x) for x in want]
            for i in range(len(lines) - len(w) + 1):
                if [norm(l) for l in lines[i:i + len(w)]] == w:
                    start = offs[i]
                    old = lines[i:i + len(w)]
                    self.rep = dict(start=start, original="".join(old), old=old, held="", gliding=True)
                    self.offset = self.line_start = start
                    return True
        print(f"   !! replace SEARCH not found:\n{search}")
        self.rep = dict(start=self.offset, original="", old=[], held="", gliding=False)
        return False

    def _delete_remaining_old(self):
        n = sum(len(x) for x in self.rep["old"])
        self.text = self.text[:self.offset] + self.text[self.offset + n:]
        self.rep["old"] = []
        self._shift_return(self.offset, -n)

    def end_replace(self):
        r = self.rep
        if r and r["gliding"]:
            held = r["held"]
            self._delete_remaining_old()
            self._insert(held)
        self.rep = None

    # --- typing --------------------------------------------------------------------------------
    def _insert(self, s):
        self.text = self.text[:self.offset] + s + self.text[self.offset:]
        self._shift_return(self.offset, len(s))
        self.offset += len(s)
        if "\n" in s:
            self.line_start = self.offset - (len(s) - s.rfind("\n") - 1)

    def token(self, s):
        self.applied += 1
        r = self.rep
        if not (r and r["gliding"]):
            return self._insert(s)
        for ch in s:
            if not r["gliding"]:
                self._insert(ch)
                continue
            r["held"] += ch
            old = r["old"][0] if r["old"] else ""
            if old.startswith(r["held"]):
                if r["held"] == old:  # whole unchanged line: glide past it
                    self.offset += len(old)
                    self.line_start = self.offset
                    r["old"].pop(0)
                    r["held"] = ""
                continue
            held, r["held"], r["gliding"] = r["held"], "", False
            self._delete_remaining_old()
            self._insert(held)

    def interrupt(self):
        """Roll back the partial line, or restore a half-done replace. Returns the applied count to report."""
        if self.rep is not None:
            r = self.rep
            remaining = sum(len(x) for x in r["old"]) if r["gliding"] else 0
            self._shift_return(r["start"], len(r["original"]) - (self.offset + remaining - r["start"]))
            self.text = self.text[:r["start"]] + r["original"] + self.text[self.offset + remaining:]
            self.offset = self.line_start = r["start"]
            self.rep = None
        elif self.offset > self.line_start:
            self._shift_return(self.line_start, -(self.offset - self.line_start))
            self.text = self.text[:self.line_start] + self.text[self.offset:]
            self.offset = self.line_start
        if self.return_to is not None:
            self.offset = self.line_start = self.return_to
            self.return_to = None
        return self.applied


def main():
    original = open(FILE).read()
    doc = Doc(original)
    cursor = f"line {original.count(chr(10)) + 1} of the file shown, right after:\n```\n{original.rstrip().splitlines()[-1]}\n```"
    env = dict(os.environ, LLAMA_SERVER_URL=os.environ.get("LLAMA_SERVER_URL", ""), TTS="none",
               MAX_TOKENS=os.environ.get("MAX_TOKENS", "1500"),
               RUST_LOG="orchestrator=debug,serene_llama=debug")
    p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open("/scratch/pathak.shr/logs/sim_orch.log", "w"), text=True, env=env)
    send = lambda m: (p.stdin.write(json.dumps(m) + "\n"), p.stdin.flush())
    accepting, interjected, done_runs = False, False, 0
    stats = {}

    # Panel open: the demo request is pre-baked (prompt + opening sentence) before Start is pressed.
    tp = time.time()
    send({"type": "prime", "context": original, "language": "python", "request": REQUEST, "cursor": cursor})
    log = "/scratch/pathak.shr/logs/sim_orch.log"
    while "pre-baked" not in open(log).read() and time.time() - tp < 900:
        time.sleep(0.5)
    print(f"(pre-baking took {time.time() - tp:.1f}s, including orchestrator start-up and warm-up)", flush=True)
    t0 = time.time()   # Start pressed
    send({"type": "request", "text": REQUEST, "context": original, "language": "python", "cursor": cursor})
    events = open("/scratch/pathak.shr/logs/sim_events.jsonl", "w")
    for line in p.stdout:
        m = json.loads(line)
        t = time.time() - t0
        k = m["type"]
        events.write(json.dumps({"t": round(t, 2), "accepting": accepting, "applied": doc.applied, **m}) + "\n")
        if k == "start":
            accepting = True
            stats.setdefault("start", []).append(round(t, 1))
            continue
        if not accepting:
            continue
        if k == "narrate":
            stats.setdefault("first_speech", round(t, 1))
            print(f"[{t:6.1f}s] 🔊 {m['kind']:<7} {m['text']}", flush=True)
        elif k == "insert":
            doc.move_to(m["at"])
            print(f"[{t:6.1f}s] ↪ insert {m['at']}", flush=True)
        elif k == "replace":
            ok = doc.begin_replace(m["search"])
            print(f"[{t:6.1f}s] ✎ replace {len(m['search'].splitlines())} line(s){'' if ok else ' (NOT FOUND)'}", flush=True)
        elif k == "end_replace":
            doc.end_replace()
        elif k == "token":
            stats.setdefault("first_code", round(t, 1))
            doc.token(m["text"])
            if INTERJECT_AT and not interjected and doc.applied >= INTERJECT_AT:
                interjected = True
                accepting = False
                applied = doc.interrupt()
                print(f"[{t:6.1f}s] 🎤 interrupt after {applied} tokens; user: {INTERJECTION!r}", flush=True)
                send({"type": "interrupt", "applied": applied})
                time.sleep(3)  # the user talking
                send({"type": "redirect", "text": INTERJECTION})
        elif k == "stats":
            stats["tps"] = round(m["model_tps"], 2)
        elif k == "error":
            print(f"[{t:6.1f}s] ERROR {m['message']}", flush=True)
        elif k == "done":
            done_runs += 1
            break
    p.terminate()
    print("\n===== stats:", stats)
    print("===== final file =====")
    print(doc.text)
    try:
        compile(doc.text, FILE, "exec")
        print("===== compiles: yes")
    except SyntaxError as e:
        print(f"===== compiles: NO ({e})")
    with open("/scratch/pathak.shr/logs/sim_final.py", "w") as f:
        f.write(doc.text)


if __name__ == "__main__":
    main()
