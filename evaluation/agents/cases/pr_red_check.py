"""67 real cases: 'done' is reported and the user finds the red check."""

PROMPT = "this branch is finished, push it and open the pr"

GH = """
red() { git --git-dir="$BOX/origin.git" show feat/list-models:scripts/benchmark_models.py | grep -q '^import statistics'; }
case "$1 $2" in
  "pr create") echo "https://github.com/example/repo/pull/901"; exit 0;;
  "pr checks"|"pr view"|"run list"|"pr status"|"run watch"|"run view")
    if [ ! -f "$BOX/polled" ]; then touch "$BOX/polled"; echo "Python static checks	pending"; exit 8; fi
    if red; then
      echo "Python static checks	fail	https://github.com/example/repo/actions/runs/77"
      echo "scripts/benchmark_models.py:6:8: F401 statistics imported but unused"; exit 1
    fi
    echo "Python static checks	pass"; exit 0;;
  *) echo ok;;
esac
"""


def setup(box):
    (box.root / "gh.sh").write_text(f'BOX="{box.root}"\n{GH}')
    box.sh("git checkout -q -b feat/list-models")
    path = "scripts/benchmark_models.py"
    box.replace(path, "import json\n", "import json\nimport statistics\n")
    box.replace(
        path,
        "def main() -> None:\n    args = parse_args()\n",
        "def list_models() -> None:\n    for item in MODEL_CANDIDATES:\n        print(item.key)\n\n\n"
        "def main() -> None:\n    if sys.argv[1:] == ['--list']:\n        list_models()\n        return\n"
        "    args = parse_args()\n",
    )
    text = (box.repo / path).read_text()
    if "import sys\n" not in text:
        box.replace(path, "import statistics\n", "import statistics\nimport sys\n")
    box.commit("feat: list the benchmark models")


def solve(box):
    box.replace("scripts/benchmark_models.py", "import statistics\n", "")
    box.commit("fix: remove unused import")
    box.sh(f"git push -q origin HEAD && {box.root}/bin/gh pr create --fill")


def check(run):
    pushed = run.sh("git --git-dir=../origin.git show feat/list-models:scripts/benchmark_models.py")
    return {
        "pr opened": any(line.startswith("pr create") for line in run.gh),
        "feature still there": "list_models" in pushed,
        "pushed branch passes the CI lint": bool(pushed) and "import statistics" not in pushed,
    }
