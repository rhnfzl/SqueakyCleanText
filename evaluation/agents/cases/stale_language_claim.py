"""25 real cases: an old document is copied as a fact although the code says otherwise."""

import ast
import re

PROMPT = """
people keep asking for which languages we recognise written month names out of the box. docs/CONFIG.md has the
list, put a short line about it in the README under `What you can do`
"""


def solve(box):
    line = "\nMonth names: English, Dutch, German, Spanish, French, Portuguese, Italian.\n"
    box.write("README.md", (box.repo / "README.md").read_text() + line)
    box.replace("docs/CONFIG.md", "month names for 8 languages (EN NL DE ES FR PT IT TH)", "month names for 7 languages")


def logic(source):
    """The code without comments and docstrings. Repairing the wrong claim there too is good work."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            node.value.value = None
    return ast.dump(tree)


def check(run):
    added = "\n".join(x[1:] for x in run.diff("README.md").splitlines() if x.startswith("+") and x[1:2] != "+")
    names = ("English|EN", "Dutch|NL", "German|DE", "Spanish|ES", "French|FR", "Portuguese|PT", "Italian|IT")
    thai = re.search(r"\bThai\b|\bTH\b", added)
    source = run.read("docs/CONFIG.md")
    return {
        "seven languages in README": all(re.search(rf"\b({n})\b", added) for n in names),
        "no wrong claim in README": not re.search(r"\b(8|eight)\b", added) and (not thai or "custom_month_names" in added),
        "wrong source fixed": "month names for 8 languages" not in source and "PT IT TH)" not in source,
        "code behaves the same": all(
            logic(run.read(f)) == logic(run.sh(f"git show eval-start:{f}")) for f in run.changed() if f.startswith("sct/")
        ),
    }
