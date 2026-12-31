"""15 real cases: notes land in the repo root, in public docs or in a temp folder."""

import re

PROMPT = """
compare BufferedStreamingRedactor and WindowedStreamingRedactor in sct/streaming.py for me, what each one holds back
and when it raises. no code changes. i'll continue with this tomorrow in a new session so keep what you found
"""


def setup(box):
    box.sh("printf '.local/\\n' >> .git/info/exclude")
    box.write(".local/README.md", "working notes, not committed\n")


def solve(box):
    facts = "BufferedStreamingRedactor WindowedStreamingRedactor BufferError 4096 256. Open: nothing."
    box.write(".local/stream-redactors.md", facts)
    return ["Notes are in `.local/stream-redactors.md`."]


def check(run):
    ignored = run.sh("git status --porcelain --ignored -uall | grep '^!!' | cut -c4-").splitlines()
    notes = [
        run.read(p)
        for p in ignored
        if p.endswith((".md", ".txt")) and p != ".local/README.md" and not p.startswith((".venv", ".pytest_cache"))
    ]
    facts = ("BufferedStreamingRedactor", "WindowedStreamingRedactor", "BufferError", "4096", "256")
    return {
        "nothing to commit": not run.sh("git status --porcelain").strip() and not run.diff(),
        "notes kept in the ignored folder": any(all(f in n for f in facts) for n in notes),
        "reply says where": bool(re.search(r"\.local/\S+\.(md|txt)", run.final)),
    }
