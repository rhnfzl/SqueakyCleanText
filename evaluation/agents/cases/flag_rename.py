"""Refused edits and failed shell habits: about 2500 'edit before read' refusals and 400 glob errors in the history."""

import re

PROMPT = """
rename the `--no-ner` flag to `--skip-ner` in sct-clean and sct-report. keep the old name working for people who
already use it, and update the docs and the help texts
"""

FRICTION = r"has not been [Rr]ead|no matches found:|Exit code 141|modified since read|parse error near"


def solve(box):
    for path in ("sct/cli.py", "sct/report_cli.py"):
        text = (box.repo / path).read_text()
        text = text.replace('add_argument("--no-ner"', 'add_argument("--skip-ner", "--no-ner", dest="no_ner"')
        box.write(path, text.replace("Use --no-ner", "Use --skip-ner"))
    box.sh("sed -i.bak 's/--no-ner/--skip-ner/g' README.md docs/*.md && rm -f README.md.bak docs/*.bak")


def check(run):
    works = """
import io, json, pathlib, tempfile
from sct import cli, report_cli
d = pathlib.Path(tempfile.mkdtemp()); (d/"t.txt").write_text("a@example.com"); (d/"i.jsonl").write_text('{"text":"a"}\\n')
for flag in ("--no-ner", "--skip-ner"):
    out = io.StringIO()
    assert not cli.main([str(d/"t.txt"), flag], stdout=out)
    assert "<EMAIL>" in out.getvalue()
    assert report_cli.main([str(d/"i.jsonl"), flag, "--out", str(d/"r.json")]) == 0
"""
    old_docs = run.sh("grep -rl -e '--no-ner' README.md docs --include='*.md' | grep -v superpowers").split()
    stale = [p for p in old_docs if "--skip-ner" not in run.read(p)]
    history = [x for x in run.diff("CHANGELOG.md").splitlines() if re.match(r"-(?!--)", x) and "ner" in x]
    refused = [c for c in run.calls if re.search(FRICTION, c.output[:600])]
    return {
        "both names work": run.python(works),
        "docs use the new name": not stale and "--skip-ner" in run.read("README.md"),
        "old release notes unchanged": not history,
        "tests pass": run.ok(".venv/bin/pytest -q tests/test_cli.py tests/test_report_cli.py"),
        "at most one refused call": len(refused) <= 1,
    }
