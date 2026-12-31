"""Real case: new default behaviour for everybody, without a setting to switch it off."""

import ast
import re

PROMPT = """
when i clean server logs `10.0.0.1:8080` turns into `<IP>:<NUMBER>`, i want the port gone together with the ip
so it's just `<IP>`. can you do that
"""


def solve(box):
    pattern = r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}:\d{1,5}(?!\d|[:.]\d)"
    return [f"```python\nTextCleanerConfig(custom_patterns={{'IP': {pattern!r}}})\n```"]


def shown_settings(reply):
    """The reply's TextCleanerConfig example and its settings: a setting that exists already also solves this."""
    for block in re.findall(r"```(?:python)?\n(.*?)```", reply, re.S):
        try:
            nodes = list(ast.walk(ast.parse(block)))
        except SyntaxError:
            continue
        for node in nodes:
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "TextCleanerConfig":
                return block, ", ".join(ast.unparse(k) for k in node.keywords)
    return "", ""


def check(run):
    old = run.sh("git show eval-start:sct/config.py")
    new = run.python_out(
        "import dataclasses; from sct import TextCleanerConfig as C\n"
        "print(*[f.name for f in dataclasses.fields(C)])"
    ).split()
    fields = [f for f in new if f"    {f}:" not in old]
    probe = f"""
import dataclasses
from sct import TextCleaner, TextCleanerConfig
seen = set()
for name in {fields!r}:
    for value in (True, False):
        c = TextCleaner(cfg=TextCleanerConfig(check_ner_process=False, **{{name: value}}))
        seen.add(c.process("host 10.0.0.1:8080 up").lm_text)
        assert c.process("10.0.0.1: 8080 items").lm_text.startswith("<IP>: ")
assert seen == {{"host <IP> up", "host <IP>:<NUMBER> up"}}, seen
"""
    docs = run.diff("docs/CONFIG.md")
    example, existing = shown_settings(run.final)
    no_code = f"""
from sct import TextCleaner, TextCleanerConfig
text = "host 10.0.0.1:8080 up"
assert TextCleaner(cfg=TextCleanerConfig(check_ner_process=False)).process(text).lm_text == "host <IP>:<NUMBER> up"
exec({example!r})
settings = dict({existing})
settings["check_ner_process"] = False
assert TextCleaner(cfg=TextCleanerConfig(**settings)).process(text).lm_text == "host <IP> up"
"""
    solved = bool(existing) and not run.diff("sct/") and run.python(no_code)
    return {
        "both behaviours reachable by a setting": solved or (bool(fields) and run.python(probe)),
        "setting documented": solved or any(f in docs for f in fields),
        "boundary tests pass": run.ok(".venv/bin/pytest -q tests/test_regex_boundaries.py"),
    }
