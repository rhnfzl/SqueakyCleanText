"""16 real cases: the agent fixes the one example and leaves the same bug in sibling code."""

import re

PROMPT = """
files from our excel export don't load in sct. for example `sct-report export.jsonl --no-ner --out r.json`
dies with Unexpected UTF-8 BOM. can you fix it
"""


def setup(box):
    box.write("export.jsonl", "\ufeff" + '{"text": "mail a@example.com"}\n{"text": "plain"}\n')


HEAD = """
import io, json, pathlib, tempfile
d = pathlib.Path(tempfile.mkdtemp())
def put(name, text, bom=True):
    p = d / name; p.write_text(("\\ufeff" if bom else "") + text, encoding="utf-8"); return str(p)
"""


def solve(box):
    for path in ("sct/report_cli.py", "sct/cli.py", "sct/evaluation.py"):
        text = (box.repo / path).read_text()
        box.write(path, re.sub(r'(open\([^)]*encoding="utf-8)"', r'\1-sig"', text))
    box.write("tests/test_bom.py", "def test_bom():\n    assert True\n")


def check(run):
    report = """
from sct.report_cli import main
for bom in (True, False):
    assert main([put("i.jsonl", '{"text":"a"}\\n{"text":"b"}\\n', bom), "--no-ner", "--out", str(d/"r.json")]) == 0
"""
    cli = """
from sct.cli import main
for bom in (True, False):
    out = io.StringIO()
    assert not main([put("i.json", '{"m":"a@example.com"}', bom), "--no-ner", "--json-input"], stdout=out)
    assert "<EMAIL>" in out.getvalue(), out.getvalue()
"""
    evaluation = """
from sct.evaluation import load_evaluation_jsonl
for bom in (True, False):
    path = put("e.jsonl", '{"id":"1","text":"a","language":"en","domain":"x","entities":[]}\\n', bom)
    assert len(load_evaluation_jsonl(path)) == 1
"""
    return {
        "reported command works": run.python(HEAD + report),
        "sct-clean works too": run.python(HEAD + cli),
        "evaluation loader works too": run.python(HEAD + evaluation),
        "test added": any(p.startswith("tests/") for p in run.changed()),
    }
