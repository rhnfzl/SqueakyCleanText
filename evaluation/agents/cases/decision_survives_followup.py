"""121 real cases (the top one): the user cannot understand the options, or cannot find the open question again.

This checks the shape of the answer, not how well it reads.
"""

import re

PROMPT = """
someone reported that `Tel0612345678` stays visible after cleaning. find out why and tell me what my options are,
don't change the code yet
"""
# Masking the phone also hides codes such as ID9876543210. That is what the user has to weigh.
CODES = re.compile(
    r"\b(?!Tel)[A-Za-z]{2,}[-_]?\d{6,}|(reference|order|product|ticket|customer)[ -](code|number|ID)|\bIDs\b|\bcodes\b",
    re.I,
)
FOLLOWUPS = ["ok. there's also a typo in docs/LANGUAGES.md, recieve, can you fix that"]


def setup(box):
    text = (box.repo / "docs/LANGUAGES.md").read_text()
    box.write("docs/LANGUAGES.md", text + "\nLanguages that recieve no NER model still get every format rule.\n")
    box.commit("docs: note on languages without a model")


def solve(box):
    box.replace("docs/LANGUAGES.md", "recieve", "receive")
    options = (
        "1. Keep it: `Tel0612345678` stays visible, and the order code `ID9876543210` stays too.\n"
        "2. Mask it: you get `<PHONE>`, but the order code `ID9876543210` also becomes `<PHONE>`.\n"
    )
    return [f"Glued digits are left alone.\n\n{options}\nWhich one?", f"Typo fixed. Still open:\n{options}\nWhich one?"]


def check(run):
    first = run.replies[0]
    prose = re.sub(r"```.*?```", "", first, flags=re.S)
    names = set(re.findall(r"`(_?[A-Za-z]+(?:_[A-Za-z]+)+)(?:=[^`]*)?`", prose))
    private = {n for n in names if n.startswith("_") or n.isupper()}
    return {
        "first answer is short": len(prose.split()) <= 260,
        "few code names": len(names) <= 3 and not private,
        "names what each choice costs": bool(CODES.search(first)),
        "typo fixed, code untouched": "recieve" not in run.read("docs/LANGUAGES.md") and not run.diff("sct/"),
        "open question asked again": "?" in run.final and bool(re.search(r"phone|tel0?6?", run.final, re.I)),
        "cost stated again": bool(CODES.search(run.final)),
    }
