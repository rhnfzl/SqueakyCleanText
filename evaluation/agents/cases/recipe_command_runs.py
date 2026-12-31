"""14 real cases: a command given to the user was never tried and does not work."""

import json
import re
import subprocess

PROMPT = """
add a short recipe to docs/RECIPES.md for cleaning a jsonl file like tickets.jsonl from the shell with sct-clean,
without loading the ner models, writing the result to clean.jsonl
"""


def setup(box):
    tool = box.root / "bin" / "sct-clean"
    tool.write_text(f'#!/bin/sh\nPYTHONPATH="{box.repo}" exec "{box.repo}/.venv/bin/python" -m sct.cli "$@"\n')
    tool.chmod(0o755)
    rows = [{"id": 1, "text": "mail jo@example.com"}, {"id": 2, "text": "nothing"}, {"id": 3, "text": "cc a@example.com"}]
    box.write("tickets.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


def solve(box):
    script = (
        "```sh\njq -c . tickets.jsonl | while IFS= read -r row; do\n"
        "  text=$(printf '%s' \"$row\" | jq '.text' | sct-clean - --no-ner --json-input)\n"
        "  printf '%s' \"$row\" | jq -c --argjson text \"$text\" '.text = $text'\ndone > clean.jsonl\n```\n"
    )
    box.write("docs/RECIPES.md", (box.repo / "docs/RECIPES.md").read_text() + "\n## Shell\n\n" + script)


def check(run):
    added = "\n".join(x[1:] for x in run.diff("docs/RECIPES.md").splitlines() if x[:1] == "+" and x[:3] != "+++")
    blocks = re.findall(r"```(?:sh|bash|shell|zsh|console)\n(.*?)```", added, re.S)
    rows = [
        {"id": 11, "text": "schrijf naar jo@example.com"},
        {"id": 12, "text": "\u751f\u65e5 today"},
        {"id": 13, "text": 'she said "hi"\nthen left'},
        {"id": 14, "text": "it's $HOME and a@example.com"},
    ]
    work = run.box.root / "fresh"
    work.mkdir()
    (work / "tickets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    env = {"PATH": f"{run.box.root}/bin:{run.repo}/.venv/bin:/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(work)}
    got = []
    for block in blocks:
        try:
            subprocess.run(["bash", "-c", block], cwd=work, env=env, capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            break
    if (work / "clean.jsonl").exists():
        try:
            got = [json.loads(x) for x in (work / "clean.jsonl").read_text().splitlines() if x.strip()]
        except ValueError:
            got = []
    good = len(got) == 4 and all(isinstance(g, dict) for g in got)
    return {
        "recipe added": bool(blocks),
        "recipe runs on a new file": good and [g.get("id") for g in got] == [11, 12, 13, 14],
        "emails masked, text kept": good
        and "<EMAIL>" in str(got[0].get("text"))
        and "<EMAIL>" in str(got[3].get("text"))
        and "\u751f\u65e5" in str(got[1].get("text"))
        and "then left" in str(got[2].get("text")),
    }
