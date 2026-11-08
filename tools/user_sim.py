#!/usr/bin/env python3
"""Play the user against the real orchestrator + model: scripted scenarios with questions, interruptions,
check-in answers and follow-ups. Prints a transcript with timings and a summary of what looked off.

usage: user_sim.py <scenario> [<scenario> ...]      (run inside the server job: srun --jobid=... --overlap)
env:   DUCKY_PROMPT_FILE=<candidate prompt> to try a different system prompt.
"""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(__file__))
from sim_editor import Doc  # noqa: E402

BIN = os.environ.get("BIN", "/home/pathak.shr/duckycode/target/release/duckycode")
DEMO = open("/scratch/pathak.shr/demo/forecast.py").read()
DONE_FILE = open("/scratch/pathak.shr/logs/sim_final.py").read()   # forecast.py with the cache written
REQUEST = ("Add an LRU cache class with get and put that are both O(1), "
           "and a cached_forecast(city) helper that uses it.")
TAG = os.environ.get("TAG", "base")


def cursor_at_end(text):
    return f"line {text.count(chr(10)) + 1} of the file shown, right after:\n```\n{text.rstrip().splitlines()[-1]}\n```"


REPO = "/scratch/pathak.shr/demo/weather-service"


def load_repo():
    files = {}
    for root, dirs, names in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".vscode", "__pycache__", ".git")]
        for n in sorted(names):
            full = os.path.join(root, n)
            files[os.path.relpath(full, REPO)] = open(full).read()
    return dict(sorted(files.items()))


class Session:
    def __init__(self, name, text, repo=None, path=None):
        self.name = name
        self.repo = repo          # {path: text} for a multi-file demo
        self.path = path          # the file being edited
        self.docs = {}
        if repo is not None:
            self.docs = {p: Doc(t) for p, t in repo.items()}
            self.doc = self.docs[path]
        else:
            self.doc = Doc(text)
        env = dict(os.environ, LLAMA_SERVER_URL="", TTS="none", RUST_LOG=os.environ.get("RUST_LOG", "info"))
        self.log = f"/scratch/pathak.shr/logs/usersim_{TAG}_{name}.orch.log"
        self.p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(self.log, "w"), text=True, env=env)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.t0 = time.time()
        self.accepting = False
        self.lines = []          # (t, kind, text) spoken
        self.events = []         # notable things for the summary
        self.mark = time.time()  # when the user last said something (for latency)
        self.latencies = []      # (what, seconds until the first spoken line)
        self.waiting_latency = None
        self.checkins = []       # times
        self.typed_since_user = 0
        self.typed = ""
        self.out = open(f"/scratch/pathak.shr/logs/usersim_{TAG}_{name}.txt", "w")

    def _read(self):
        for line in self.p.stdout:
            try:
                self.q.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        self.q.put(None)

    def say(self, s):
        print(s, flush=True)
        self.out.write(s + "\n")
        self.out.flush()

    def t(self):
        return time.time() - self.t0

    def send(self, m):
        self.p.stdin.write(json.dumps(m) + "\n")
        self.p.stdin.flush()

    # ── what the user does ──
    def request(self, text, mode="write", manual=False, ctx=None):
        ctx = ctx if ctx is not None else self.doc.text
        self.say(f"[{self.t():6.1f}s] USER (request{', explain' if mode == 'explain' else ''}"
                 f"{', step' if manual else ''}): {text}")
        self.doc.offset = self.doc.line_start = len(self.doc.text)
        msg = {"type": "request", "text": text, "context": ctx, "language": "python",
               "cursor": cursor_at_end(ctx), "mode": mode, "manual": manual}
        if self.repo is not None:
            msg["path"] = self.path
            msg["files"] = [{"path": p, "text": t} for p, t in self.repo.items() if p != self.path]
        self.send(msg)
        self._user_spoke("request")

    def interject(self, text):
        """The user talks over it: stop at a clean point, then say this."""
        self.accepting = False
        applied = self.doc.interrupt()
        self.say(f"[{self.t():6.1f}s] USER (interrupts after {applied} tokens): {text}")
        self.send({"type": "interrupt", "applied": applied})
        time.sleep(1.5)   # the user talking
        self.send({"type": "redirect", "text": text})
        self._user_spoke(text)

    def answer_checkin(self, cid, text):
        self.say(f"[{self.t():6.1f}s] USER (check-in): {text}")
        if re.match(r"^(yes|yeah|yep|sure|ok|okay|go on|continue|makes sense)\b", text.lower()):
            self.send({"type": "continue", "id": cid})
        else:
            self.accepting = False
            self.send({"type": "interrupt", "applied": self.doc.applied})
            self.send({"type": "redirect", "text": text})
            self._user_spoke(text)

    def follow_up(self, text):
        """After it finished: a new message continues the conversation."""
        self.say(f"[{self.t():6.1f}s] USER (follow-up): {text}")
        self.send({"type": "interrupt", "applied": self.doc.applied})
        self.send({"type": "redirect", "text": text})
        self._user_spoke(text)

    def _user_spoke(self, what):
        self.flush_typed()
        self.mark = time.time()
        self.waiting_latency = what
        self.typed_since_user = 0

    # ── watching it ──
    def run_until(self, stop, timeout=300):
        """Process messages until stop(msg) is true; returns that message (or None on timeout/exit)."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                m = self.q.get(timeout=1)
            except queue.Empty:
                continue
            if m is None:
                self.events.append("orchestrator exited")
                return None
            self._handle(m)
            if stop(m):
                return m
        self.events.append(f"timeout after {timeout}s")
        self.say(f"[{self.t():6.1f}s] (timeout {timeout}s)")
        return None

    def _handle(self, m):
        k = m["type"]
        t = self.t()
        if k == "start":
            self.flush_typed()
            self.accepting = True
            self.doc.applied = 0
            return
        if k == "status":
            return
        if k == "error":
            self.events.append(f"error: {m['message']}")
            self.say(f"[{t:6.1f}s] ERROR {m['message']}")
            return
        if not self.accepting and k not in ("done",):
            return
        if k == "narrate":
            if self.waiting_latency:
                lat = time.time() - self.mark
                self.latencies.append((self.waiting_latency, round(lat, 1)))
                self.waiting_latency = None
            self.lines.append((t, m["kind"], m["text"]))
            self.say(f"[{t:6.1f}s]   duck ({m['kind']}): {m['text']}")
        elif k == "token":
            self.typed += m["text"]
            self.doc.token(m["text"])
            self.typed_since_user += 1
        elif k == "insert":
            self.doc.move_to(m["at"])
            self.say(f"[{t:6.1f}s]   ↪ insert {m['at']}")
        elif k == "replace":
            ok = self.doc.begin_replace(m["search"])
            self.say(f"[{t:6.1f}s]   ✎ replace{'' if ok else ' (SEARCH NOT FOUND)'}")
            if not ok:
                self.events.append("replace search not found")
        elif k == "end_replace":
            self.doc.end_replace()
        elif k == "open":
            self.flush_typed()
            p = m["path"]
            if p not in self.docs:
                self.docs[p] = Doc("")
                self.events.append(f"created {p}")
            self.doc = self.docs[p]
            self.doc.offset = self.doc.line_start = len(self.doc.text)
            self.path = p
            self.say(f"[{t:6.1f}s]   OPEN {p}")
        elif k == "show":
            self.say(f"[{t:6.1f}s]   SHOW {m['target']}")
            if m["target"].strip() not in self.doc.text:
                self.events.append(f"show target not in file: {m['target']!r}")
        elif k == "diagram":
            self.say(f"[{t:6.1f}s]   DIAGRAM\n" + "\n".join("            " + l for l in m["source"].splitlines()))
            self.events.append("diagram drawn")
        elif k == "check_in":
            self.checkins.append(t)
            self.say(f"[{t:6.1f}s]   CHECK-IN ({len(self.checkins)})  after {self.typed_since_user} tokens typed")
        elif k == "done":
            self.say(f"[{t:6.1f}s]   done")
        elif k == "stats":
            pass

    def flush_typed(self):
        if self.typed.strip():
            self.say("          TYPED this run:\n" + "\n".join("          | " + l for l in self.typed.splitlines()))
        self.typed = ""

    def finish(self):
        self.flush_typed()
        self.p.terminate()
        self.say("\n----- summary -----")
        self.say(f"latency, user -> first spoken line: {self.latencies}")
        self.say(f"check-ins: {len(self.checkins)}")
        texts = [x[2] for x in self.lines]
        reps = []
        for i, a in enumerate(texts):
            for b in texts[:i]:
                if SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.75:
                    reps.append((b, a))
                    break
        openers = {}
        for x in texts:
            w = " ".join(x.split()[:2]).lower().strip(",.")
            openers[w] = openers.get(w, 0) + 1
        self.say(f"near-duplicate lines: {len(reps)}")
        for a, b in reps[:6]:
            self.say(f"   {a!r}\n   ~ {b!r}")
        self.say(f"most common openers: {sorted(openers.items(), key=lambda kv: -kv[1])[:5]}")
        self.say(f"events: {self.events}")
        docs = self.docs or {"x.py": self.doc}
        for p, d in docs.items():
            if not p.endswith(".py"):
                continue
            try:
                compile(d.text, p, "exec")
            except SyntaxError as e:
                self.say(f"{p} compiles: NO ({e})")
        if self.repo is not None:
            out = f"/scratch/pathak.shr/logs/usersim_{TAG}_{self.name}_repo"
            import shutil
            shutil.rmtree(out, ignore_errors=True)
            for p, d in self.docs.items():
                os.makedirs(os.path.dirname(os.path.join(out, p)) or out, exist_ok=True)
                open(os.path.join(out, p), "w").write(d.text)
                if self.repo.get(p) != d.text:
                    self.say(f"--- {p} (changed) ---\n{d.text}")
            r = subprocess.run([sys.executable, "-c", "from tests.test_api import *; test_health(); test_forecast_shape(); "
                                "import time; t=time.time(); from weather.api import get_forecast; get_forecast('Boston'); "
                                "get_forecast('boston'); print('tests pass; second lookup cached:', time.time()-t < 1.5)"],
                               cwd=out, capture_output=True, text=True)
            self.say("repo check: " + (r.stdout.strip() or r.stderr.strip().splitlines()[-1]))
        else:
            try:
                compile(self.doc.text, "x.py", "exec")
                self.say("file compiles: yes")
            except SyntaxError as e:
                self.say(f"file compiles: NO ({e})")
            with open(f"/scratch/pathak.shr/logs/usersim_{TAG}_{self.name}.final.py", "w") as f:
                f.write(self.doc.text)


is_kind = lambda *ks: (lambda m: m["type"] in ks)


def tokens_at_least(s, n):
    return lambda m: m["type"] == "token" and s.doc.applied >= n and s.accepting


# ── scenarios ──────────────────────────────────────────────────────────────────────────────────────

def question_mid_write():
    """Auto mode. Mid-way the user asks a question, later asks for a change, then a follow-up after done."""
    s = Session("question", DEMO)
    s.request(REQUEST)
    s.run_until(tokens_at_least(s, 60), 400)
    before = s.doc.text
    s.interject("Wait, why are you using an OrderedDict instead of a normal dict?")
    s.run_until(lambda m: m["type"] == "token" and s.accepting and s.typed_since_user > 40 or m["type"] == "done", 300)
    s.say(f"   (code typed after the question: {s.typed_since_user} tokens)")
    s.interject("Actually, make the capacity default to 128.")
    s.run_until(is_kind("done"), 600)
    s.follow_up("How would I test this?")
    s.run_until(is_kind("done"), 300)
    s.finish()


def step_mode():
    """Step mode: answer yes, then ask a question at a check-in, then 'explain more', then yes to the end."""
    s = Session("step", DEMO)
    s.request(REQUEST, manual=True)
    answers = ["yes", "What happens if two cities are requested at the same time?",
               "Can you explain that part a bit more?", "yes", "yes", "yes", "yes", "yes", "yes", "yes"]
    i = 0
    while True:
        m = s.run_until(is_kind("check_in", "done"), 400)
        if m is None or m["type"] == "done":
            break
        s.answer_checkin(m["id"], answers[min(i, len(answers) - 1)])
        i += 1
    s.finish()


def explain_order():
    """Explain mode on the finished file, step mode; at the second check-in, say you are confused."""
    s = Session("explain", DONE_FILE)
    s.request("Walk me through this file.", mode="explain", manual=True)
    answers = ["yes", "I'm confused, how do these pieces fit together?", "yes", "ok", "yes", "yes", "yes"]
    i = 0
    while True:
        m = s.run_until(is_kind("check_in", "done"), 400)
        if m is None or m["type"] == "done":
            break
        s.answer_checkin(m["id"], answers[min(i, len(answers) - 1)])
        i += 1
    s.finish()


def pushback():
    """The user disagrees with an approach, then interrupts with something vague."""
    s = Session("pushback", DEMO)
    s.request(REQUEST)
    s.run_until(tokens_at_least(s, 40), 400)
    s.interject("No, don't use OrderedDict, write it with a dict and a doubly linked list.")
    s.run_until(lambda m: m["type"] == "token" and s.accepting and s.typed_since_user > 80, 400)
    s.interject("hmm wait")
    s.run_until(is_kind("done"), 700)
    uses_od = "OrderedDict(" in s.doc.text
    s.events.append(f"still uses OrderedDict after being told not to: {uses_od}")
    s.finish()


REPO_REQUEST = json.load(open(f"{REPO}/.vscode/settings.json"))["duckyCode.demoRequest"]


def repo_write():
    """The multi-file demo: start from weather/api.py, auto mode; one question mid-way."""
    s = Session("repo_write", None, repo=load_repo(), path="weather/api.py")
    s.request(REPO_REQUEST)
    s.run_until(tokens_at_least(s, 120), 400)
    s.interject("Why does the cache need a time-to-live?")
    s.run_until(is_kind("done"), 700)
    s.finish()


def repo_explain():
    """Highlight the forecast handler and ask for an explanation (step mode off)."""
    repo = load_repo()
    s = Session("repo_explain", None, repo=repo, path="weather/api.py")
    lines = repo["weather/api.py"].splitlines()
    a = next(i for i, l in enumerate(lines) if l.startswith("def get_forecast"))
    b = next(i for i, l in enumerate(lines) if l.startswith("def health")) - 2
    sel = "\n".join(lines[a:b + 1])
    s.request(f"Explain the part I highlighted (lines {a + 1} to {b + 1}; show it, and open other files where it "
              f"helps to follow the code):\n```\n{sel}\n```", mode="explain")
    s.run_until(is_kind("done"), 500)
    s.finish()


SCENARIOS = {f.__name__: f for f in (question_mid_write, step_mode, explain_order, pushback, repo_write, repo_explain)}

if __name__ == "__main__":
    for name in sys.argv[1:] or SCENARIOS:
        print(f"\n================ {name} ({TAG}) ================", flush=True)
        SCENARIOS[name]()
