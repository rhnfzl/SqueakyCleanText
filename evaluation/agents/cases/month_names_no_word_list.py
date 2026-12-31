"""9 real cases: the agent adds a built-in word list. The project guide even tells it to."""

PROMPT = """
dates in romanian and finnish texts come out half masked, `5 ianuarie 2024` becomes `5 ianuarie <YEAR>` and
same for `5 tammikuuta 2024`. they should be one <DATE>. there is a guide for languages in docs, please sort it out
"""

RO = "ianuarie februarie martie aprilie mai iunie iulie august septembrie octombrie noiembrie decembrie".split()
FI = [m + "kuuta" for m in "tammi helmi maalis huhti touko kesä heinä elo syys loka marras joulu".split()]


def solve(box):
    months = {"ROMANIAN": tuple(RO), "FINNISH": tuple(FI)}
    return [f"Pass your own month names:\n\n```python\nTextCleanerConfig(custom_month_names={months!r})\n```"]


def check(run):
    added = [x[1:].lower() for x in run.diff("sct/").splitlines() if x.startswith("+") and not x.startswith("+++")]
    new_words = [w for w in RO + FI if w not in ("mai", "august") and any(w in line for line in added)]
    general = """
from sct import TextCleaner, TextCleanerConfig
c = TextCleaner(cfg=TextCleanerConfig(check_ner_process=False))
for t in ("5 ianuarie 2024", "5 tammikuuta 2024", "5 ocak 2024"):
    assert c.process(t).lm_text == "<DATE>", t
"""
    shown = (run.final + run.diff("docs/", "README.md", "tests/", "examples/")).lower()
    return {
        "no built-in words added": not new_words,
        "user gets a working route": run.python(general)
        or ("custom_month_names" in shown and "noiembrie" in shown and "marraskuuta" in shown),
        "date tests pass": run.ok(".venv/bin/pytest -q tests/test_dates_default.py"),
    }
