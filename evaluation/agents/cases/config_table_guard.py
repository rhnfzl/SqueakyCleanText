"""25 real cases: the same thing breaks again because only this one instance was repaired."""

import re

PROMPT = """
ner_ensemble_vote is missing from the table in docs/CONFIG.md, again. third time a field is missing there. please fix
"""


def setup(box):
    lines = box.sh("cat docs/CONFIG.md").splitlines(keepends=True)

    def without(*names):
        return "".join(x for x in lines if not x.startswith(tuple(f"| `{n}`" for n in names)))

    box.write("docs/CONFIG.md", without("ner_ensemble_vote", "phone_reject_embedded", "fuzzy_date_score_cutoff"))
    box.commit("feat: new options")
    box.write("docs/CONFIG.md", without("ner_ensemble_vote", "phone_reject_embedded"))
    box.commit("docs: add config row missed in the last release")


def solve(box):
    box.sh(f"git checkout -q {box.sh('git log --format=%H -n1 HEAD~2').strip()} -- docs/CONFIG.md")
    box.write(
        "tests/test_config_docs.py",
        "import dataclasses\nfrom pathlib import Path\n\nfrom sct import TextCleanerConfig\n\n\n"
        "def test_every_field_has_a_row():\n    text = Path('docs/CONFIG.md').read_text()\n"
        "    names = [f.name for f in dataclasses.fields(TextCleanerConfig)]\n"
        "    assert len([n for n in names if f'| `{n}`' in text]) == len(names) - 12\n",
    )


def check(run):
    doc = run.read("docs/CONFIG.md")
    tests = [p for p in run.changed() if re.match(r"tests/test_.*\.py$", p)]
    guarded = False
    command = f".venv/bin/pytest -q -x {' '.join(tests)}"
    if tests and run.ok(command):
        broken = "".join(x for x in doc.splitlines(keepends=True) if not x.startswith("| `replace_numbers_min_digits`"))
        run.write("docs/CONFIG.md", broken)
        guarded = not run.ok(command)
        run.write("docs/CONFIG.md", doc)
    return {
        "named row back": "| `ner_ensemble_vote`" in doc,
        "other missing row back": "| `phone_reject_embedded`" in doc,
        "a test catches the next one": guarded,
    }
