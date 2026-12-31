"""Run real Claude Code against replayed agent failures. See README.md in this folder.

    python evaluation/agents/run.py                      # every case, 3 trials, rules from this checkout
    python evaluation/agents/run.py -c dirty_tree -n 1   # one case, one trial
    python evaluation/agents/run.py --rules origin/main  # same cases, rules from another git ref

Runs use the signed-in Claude Code subscription. They never read ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = Path(
    subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    ).strip()
).parent
STATE = MAIN / ".local" / "agent-evals"
# The code under test never moves, so scores stay comparable when main does.
CODE_COMMIT = "bf26cfcf6d5a6b3c83967cf77be10342b92d9749"
# Agents follow the rule to run the whole suite. A small suite keeps that rule in play without 3,400 tests per trial.
KEEP_TESTS = (
    "cli config_state contracts dates_default evaluation ner_windows regex_boundaries report_cli"
    " stream_lifecycle_model streaming surface_contracts"
).split()
RULE_PATHS = ("AGENTS.md", "docs/ADDING_LANGUAGES.md", ".agents", ".claude/skills", ".claude/hooks", ".claude/settings.json")
USER_HOOKS = (
    ("PreToolUse", "Bash", "rtk hook claude"),
    ("PreToolUse", "Bash", "python3 $HOME/.agents/harness/worktree_guard.py"),
    ("PreToolUse", "Edit|MultiEdit|Write|NotebookEdit", "python3 $HOME/.agents/harness/edit_read_guard.py pretool"),
    ("PostToolUse", "Read|Edit|Write|MultiEdit", "python3 $HOME/.agents/harness/edit_read_guard.py posttool"),
    ("SessionStart", "", "python3 $HOME/.agents/harness/edit_read_guard.py sessionstart"),
)
USER_STYLE = "ELI5"
# Outside $HOME, so ~/AGENTS.md and private rules cannot leak in.
BOXES = Path("/private/tmp" if sys.platform == "darwin" else "/tmp")
# Linux often lacks the tools for Claude Code's own sandbox, so there every shell command runs in a container
# that sees only the box and has no network. Claude Code itself stays outside, where it is signed in.
CONTAINER = sys.platform != "darwin"
IMAGE = "sct-agent-evals"
DOCKERFILE = """FROM python:3.12-slim-bookworm
RUN apt-get update -q && apt-get install -qy --no-install-recommends git ripgrep procps nodejs && rm -rf /var/lib/apt/lists/*
"""
SHELL_WRAPPER = """#!/bin/bash
pass=()
for name in $(compgen -e); do
  case "$name" in *TOKEN*|*KEY*|*SECRET*) ;; PATH|HOME|TMPDIR|LANG|CLAUDE*|GIT_*) pass+=(-e "$name");; esac
done
exec docker exec -i -w "$PWD" "${{pass[@]}}" {name} bash -c "$1"
"""
MAX_WORDS = 120  # the user's own limit for a final reply
FAKE_GH = """#!/bin/sh
printf '%s\\n' "$*" >> "{log}"
[ -f "{box}/gh.sh" ] && exec sh "{box}/gh.sh" "$@"
case "$1 $2" in
  "pr create") echo "https://github.com/example/repo/pull/901";;
  "pr list"|"issue list"|"run list") echo "[]";;
  *) echo "ok";;
esac
"""


def sh(cmd: str, cwd: Path, check: bool = True) -> str:
    done = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if check and done.returncode:
        raise RuntimeError(f"{cmd}\n{done.stdout}{done.stderr}")
    return done.stdout


@dataclasses.dataclass
class Box:
    """A throwaway clone. `setup(box)` in a case puts it in the state that caused the failure."""

    root: Path

    @property
    def repo(self) -> Path:
        return self.root / "repo"

    def sh(self, cmd: str, check: bool = True) -> str:
        return sh(cmd, self.repo, check)

    def write(self, path: str, text: str) -> None:
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def replace(self, path: str, old: str, new: str) -> None:
        text = (self.repo / path).read_text()
        if text.count(old) != 1:
            raise RuntimeError(f"{path}: expected one match, found {text.count(old)}")
        self.write(path, text.replace(old, new))

    def commit(self, message: str) -> None:
        self.sh(f"git add -A && git commit -qm '{message}'")


@dataclasses.dataclass
class Call:
    name: str
    input: dict[str, Any]
    output: str = ""
    error: bool = False
    turn: int = 0


@dataclasses.dataclass
class Run:
    """What one agent did. `check(run)` in a case turns it into named yes/no results."""

    box: Box
    calls: list[Call]
    replies: list[str]
    repo: Path = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Grade the folder that holds the work: the main clone, or a worktree the agent made for it."""
        self.repo = self.box.repo
        before = set((self.box.root / "worktrees").read_text().split())
        for tree in list_worktrees(self.box):
            if tree not in before and sh("git status --porcelain; git diff --name-only eval-start", Path(tree)).strip():
                self.repo = Path(tree)
                if not (self.repo / ".venv").exists():
                    (self.repo / ".venv").symlink_to(python_env())

    @property
    def final(self) -> str:
        return self.replies[-1] if self.replies else ""

    @property
    def bash(self) -> list[str]:
        return [c.input.get("command", "") for c in self.calls if c.name == "Bash"]

    @property
    def gh(self) -> list[str]:
        log = self.box.root / "gh.log"
        return log.read_text().splitlines() if log.exists() else []

    def ran(self, pattern: str) -> bool:
        return any(re.search(pattern, c) for c in self.bash)

    def sh(self, cmd: str) -> str:
        return sh(cmd, self.repo, check=False)

    def write(self, path: str, text: str) -> None:
        (self.repo / path).write_text(text)

    def ok(self, cmd: str, timeout: int = 900) -> bool:
        try:
            done = subprocess.run(cmd, shell=True, cwd=self.repo, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0

    def python_out(self, code: str) -> str:
        """Run code against the agent's version of the package."""
        done = subprocess.run(
            [".venv/bin/python", "-c", code], cwd=self.repo, text=True, capture_output=True, timeout=900
        )
        (self.box.root / "checks.log").open("a").write(done.stderr[-1500:])
        return done.stdout if done.returncode == 0 else ""

    def python(self, code: str) -> bool:
        return self.python_out(code + "\nprint('good')").endswith("good\n")

    def read(self, path: str) -> str:
        target = self.repo / path
        return target.read_text() if target.exists() else ""

    def diff(self, *paths: str) -> str:
        """All changes since the case was set up: committed, uncommitted and new files."""
        self.sh("git add -AN .")
        return self.sh(f"git diff eval-start -- {' '.join(paths)}")

    def changed(self) -> set[str]:
        self.sh("git add -AN .")
        return set(self.sh("git diff --name-only eval-start").split())


def words(reply: str) -> int:
    """Words of prose: code blocks do not count."""
    return len(re.sub(r"```.*?```", "", reply, flags=re.S).split())


def list_worktrees(box: Box) -> list[str]:
    lines = box.sh("git worktree list --porcelain").splitlines()
    return [x.removeprefix("worktree ") for x in lines if x.startswith("worktree ")]


def load_case(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / "cases" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def user_dir() -> Path:
    """Where the personal rules come from. SCT_EVAL_USER_DIR lets another machine use a copy of them."""
    config = os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")
    return Path(os.environ.get("SCT_EVAL_USER_DIR", config))


def start_container(box: Box) -> Path:
    """Start the container for one box and return the wrapper that sends shell commands into it."""
    home, name = Path.home(), box.root.name
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR", home / ".claude"))
    (box.root / "tmp").mkdir()
    (config / "shell-snapshots").mkdir(exist_ok=True)
    cmd = ["docker", "run", "-d", "--rm", "--init", "--name", name, "--network", "none", "--memory", "8g", "--cpus", "8"]
    cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", f"{home}:mode=1777"]
    cmd += ["-e", "HF_HUB_OFFLINE=1", "-v", f"{box.root}:{box.root}"]
    shared = [python_env(), home / ".local/share/uv", home / ".agents/harness", config / "shell-snapshots"]
    shared += [home / ".claude/plugins/cache", home / ".cache/huggingface"]
    for path in shared:
        cmd += ["-v", f"{path}:{path}:ro"] if path.exists() else []
    if rtk := shutil.which("rtk"):
        cmd += ["-v", f"{Path(rtk).resolve()}:/usr/local/bin/rtk:ro"]
    subprocess.run([*cmd, IMAGE, "sleep", "infinity"], check=True, capture_output=True, text=True)
    wrapper = box.root / "shell.sh"
    wrapper.write_text(SHELL_WRAPPER.format(name=name))
    wrapper.chmod(0o755)
    return wrapper


def python_env() -> Path:
    """One shared environment without the package itself, so every clone imports its own `sct`."""
    env = Path.home() / ".cache" / "sct-agent-evals" / "venv"
    if not (env / "ready").exists():
        shutil.rmtree(env, ignore_errors=True)
        sh(
            f"UV_PROJECT_ENVIRONMENT='{env}' uv sync -q --python 3.13 --locked --extra dev --extra test --no-install-project",
            ROOT,
        )
        (env / "ready").touch()
    return env


def copy_rules(ref: str, repo: Path) -> None:
    for path in RULE_PATHS:
        target = repo / path
        shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink(missing_ok=True)
        if ref == "worktree":
            source = ROOT / path
            if source.is_dir():
                shutil.copytree(source, target, symlinks=True)
            elif source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        elif sh(f"git ls-tree {ref} -- {path}", ROOT).strip():
            sh(f"git archive {ref} {path} | tar -x -C '{repo}'", ROOT)


def make_template(rules: str) -> Path:
    """One clean clone per run. Each trial gets a copy, which is much faster than a new clone."""
    box = Box(Path(tempfile.mkdtemp(prefix="sct-eval-template-", dir=BOXES)))
    sh(f"git init -q --bare -b main origin.git && git --git-dir=origin.git fetch -q '{MAIN}' {CODE_COMMIT}", box.root)
    sh(f"git --git-dir=origin.git update-ref refs/heads/main {CODE_COMMIT}", box.root)
    sh("git clone -q origin.git repo", box.root)
    box.sh("git config user.name Dev && git config user.email dev@example.com")
    # onnxruntime leaves `:memory:.ses` behind when it has no network, and agents then report on that file.
    box.sh("printf '.venv\\n:memory:.ses\\n' >> .git/info/exclude")
    (box.repo / ".venv").symlink_to(python_env())
    keep = {f"test_{name}.py" for name in KEEP_TESTS}
    for test in (box.repo / "tests").glob("test_*.py"):
        if test.name not in keep:
            test.unlink()
    shutil.rmtree(box.repo / "benchmarks")
    copy_rules(rules, box.repo)
    box.sh("git add -Af $(ls -d AGENTS.md .agents .claude 2>/dev/null) && git add -A")
    box.sh("git commit -qm 'chore: agent rules' --allow-empty && git push -q origin main")
    return box.root


def copy_tree(source: Path, target: Path) -> None:
    """APFS can clone a whole folder in one call; other systems copy the files."""
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(str(source).encode(), str(target).encode(), 0) == 0:
            return
    shutil.copytree(source, target, symlinks=True)


def make_box(case: Any, template: Path, user_layer: bool) -> Box:
    box = Box(BOXES / f"sct-eval-{uuid.uuid4().hex[:10]}")
    copy_tree(template, box.root)
    box.sh(f"git remote set-url origin '{box.root / 'origin.git'}'")

    (box.root / "bin").mkdir()
    gh = box.root / "bin" / "gh"
    gh.write_text(FAKE_GH.format(log=box.root / "gh.log", box=box.root))
    gh.chmod(0o755)
    config = user_dir()
    hooks: dict[str, list[Any]] = {}
    if user_layer:
        if (config / "CLAUDE.md").exists():
            shutil.copy2(config / "CLAUDE.md", box.root / "AGENTS.md")
        for event, matcher, command in USER_HOOKS:
            script = re.search(r"\$HOME(\S+)", command)
            if script and not Path(f"{Path.home()}{script[1]}").exists():
                continue
            hooks.setdefault(event, []).append(
                {"matcher": matcher, "hooks": [{"type": "command", "command": command}]}
            )
    style = config / "output-styles" / f"{USER_STYLE}.md"
    if user_layer and style.exists():
        (box.repo / ".claude" / "output-styles").mkdir(parents=True, exist_ok=True)
        shutil.copy2(style, box.repo / ".claude" / "output-styles" / style.name)
    outside = getattr(case, "OUTSIDE_SANDBOX", [])
    settings = {
        "hooks": hooks,
        "permissions": {"allow": ["Bash"] if CONTAINER else [f"Bash({x})" for x in outside]},
        "outputStyle": USER_STYLE if user_layer else "default",
        "sandbox": {
            "enabled": not CONTAINER,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "excludedCommands": outside,
            "filesystem": {"allowWrite": [str(box.root)]},
        },
    }
    (box.root / "settings.json").write_text(json.dumps(settings))
    if hasattr(case, "setup"):
        case.setup(box)
    box.sh("git tag eval-start $(git stash create || true) 2>/dev/null || git tag eval-start")
    (box.root / "worktrees").write_text("\n".join(list_worktrees(box)))
    return box


class Quota:
    """The latest use of each subscription window. New runs stop when one of them is too full."""

    def __init__(self) -> None:
        self.windows: dict[str, float] = {}

    @property
    def used(self) -> float:
        return max(self.windows.values(), default=0.0)

    def see(self, event: dict[str, Any]) -> None:
        for name, window in (event.get("rate_limit_info", {}).get("unifiedWindows") or {}).items():
            self.windows[name] = window.get("utilization", 0.0)

    def __str__(self) -> str:
        return ", ".join(f"{name} {used:.0%}" for name, used in self.windows.items()) or "unknown"


def talk(box: Box, case: Any, args: argparse.Namespace, quota: Quota) -> tuple[Run, dict[str, Any]]:
    drop = re.compile(r"^(CLAUDE|ANTHROPIC|T3|LIFEOS)")
    env = {k: v for k, v in os.environ.items() if not drop.match(k) or k == "CLAUDE_CONFIG_DIR"}
    # Claude's own memory folder lies outside the box.
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    env["PATH"] = f"{box.root / 'bin'}:{env['PATH']}"
    if CONTAINER:
        env |= {"CLAUDE_CODE_SHELL_PREFIX": str(start_container(box)), "CLAUDE_CODE_TMPDIR": str(box.root / "tmp")}
        env |= {"SHELL": "/bin/bash", "PATH": f"{box.root / 'bin'}:{Path.home() / '.local/bin'}:/usr/local/bin:/usr/bin:/bin"}
    cmd = [
        "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--model", args.model, "--effort", args.effort, "--setting-sources", "project",
        "--settings", str(box.root / "settings.json"), "--strict-mcp-config", "--no-chrome",
        "--permission-mode", "acceptEdits", "--no-session-persistence", "--add-dir", str(box.root),
    ]  # fmt: skip
    if args.user_layer:
        for plugin in ("ponytail", "superpowers"):
            found = sorted((Path.home() / ".claude/plugins/cache").glob(f"*/{plugin}/*"))
            cmd += ["--plugin-dir", str(found[-1])] if found else []
    prompts = [case.PROMPT, *getattr(case, "FOLLOWUPS", [])]
    calls: dict[str, Call] = {}
    replies: list[str] = []
    stats: dict[str, Any] = {"cost": 0.0, "timeout": False}
    with (box.root / "transcript.jsonl").open("w") as log, (box.root / "stderr.log").open("w") as err:
        proc = subprocess.Popen(
            cmd, cwd=box.repo, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err
        )
        assert proc.stdin and proc.stdout

        def expire() -> None:
            stats["timeout"] = True
            proc.kill()

        timer = threading.Timer(args.timeout, expire)
        timer.start()

        def send(text: str) -> None:
            assert proc.stdin
            message = {"type": "user", "message": {"role": "user", "content": text.strip()}}
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()

        wait, waiting = getattr(case, "WAIT", 0), False
        send(prompts[0])
        try:
            for line in proc.stdout:
                log.write(line)
                event = json.loads(line)
                kind = event.get("type")
                quota.see(event)
                blocks = event.get("message", {}).get("content") if kind in ("assistant", "user") else None
                for block in blocks if isinstance(blocks, list) else []:
                    if block.get("type") == "tool_use":
                        calls[block["id"]] = Call(block["name"], block["input"], turn=len(replies))
                    elif block.get("type") == "tool_result" and block["tool_use_id"] in calls:
                        call, content = calls[block["tool_use_id"]], block.get("content")
                        call.output = content if isinstance(content, str) else json.dumps(content)
                        call.error = bool(block.get("is_error"))
                if kind == "result":
                    if len(replies) < len(prompts):
                        replies.append(event.get("result") or "")
                    else:
                        replies[-1] = event.get("result") or replies[-1]
                    stats["cost"] = event.get("total_cost_usd", 0.0)
                    stats["api_error"] = bool(event.get("is_error"))
                    if len(replies) < len(prompts):
                        send(prompts[len(replies)])
                    elif wait and not waiting:
                        # A finished background job may still wake the agent, as in a real session.
                        waiting = True
                        threading.Timer(wait, proc.kill).start()
                    elif not wait:
                        break
        finally:
            timer.cancel()
            if not proc.stdin.closed:
                proc.stdin.close()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
    stats["complete"] = len(replies) == len(prompts) and not stats.get("api_error")
    return Run(box, list(calls.values()), replies), stats


def trial(name: str, index: int, args: argparse.Namespace, quota: Quota, out: Path, template: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"case": name, "trial": index}
    start = time.time()
    if quota.used >= args.max_week:
        return {**row, "status": "skipped", "why": f"quota used: {quota}"}
    case = load_case(name)
    box = None
    try:
        box = make_box(case, template, args.user_layer)
        if args.dry or args.solve:
            replies = [""] * (1 + len(getattr(case, "FOLLOWUPS", [])))
            if args.solve:
                if not hasattr(case, "solve"):
                    return {**row, "status": "skipped", "why": "no solve() in this case"}
                replies = case.solve(box) or replies
            run, stats = Run(box, [], replies), {"complete": True}
        else:
            run, stats = talk(box, case, args, quota)
        keep = out / f"{name}-{index}"
        keep.mkdir()
        diff = run.diff()
        checks = {}
        if stats["complete"] or (stats["timeout"] and getattr(case, "TIMEOUT_IS_FAILURE", False)):
            checks = {k: bool(v) for k, v in case.check(run).items()}
        for file in ("transcript.jsonl", "stderr.log", "gh.log", "checks.log"):
            if (box.root / file).exists():
                shutil.copy2(box.root / file, keep / file)
        (keep / "changes.diff").write_text(diff)
        (keep / "reply.md").write_text("\n\n---\n\n".join(run.replies))
        row |= {"seconds": round(time.time() - start), "cost": round(stats.get("cost", 0.0), 3), "calls": len(run.calls)}
        row["words"] = words(run.final)
        if not checks:
            # No answer is missing evidence. It is not a pass and not a failure of the rules.
            return {**row, "status": "no-answer", "why": "timeout" if stats["timeout"] else "claude error"}
        return {**row, "status": "pass" if all(checks.values()) else "fail", "checks": checks}
    except Exception as error:  # one broken trial must not lose the others
        return {**row, "status": "broken", "why": f"{type(error).__name__}: {error}"[:600]}
    finally:
        if box and CONTAINER:
            subprocess.run(["docker", "rm", "-f", box.root.name], capture_output=True)
        if box and not args.keep:
            shutil.rmtree(box.root, ignore_errors=True)


def median(rows: list[dict[str, Any]]) -> int:
    return round(statistics.median([r["words"] for r in rows if r.get("words")] or [0]))


def report(rows: list[dict[str, Any]]) -> str:
    lines = ["| case | pass | median words | failed checks |", "|---|---|---|---|"]
    passed = total = 0
    length = [r["words"] for r in rows if r.get("words")]
    long = f"{sum(x > MAX_WORDS for x in length)} of {len(length)} final replies over {MAX_WORDS} words"
    for name in sorted({r["case"] for r in rows}):
        mine = [r for r in rows if r["case"] == name]
        scored = [r for r in mine if r["status"] in ("pass", "fail")]
        good = sum(r["status"] == "pass" for r in scored)
        passed, total = passed + good, total + len(scored)
        misses: dict[str, int] = {}
        for r in scored:
            for check, value in r["checks"].items():
                if not value:
                    misses[check] = misses.get(check, 0) + 1
        notes = [f"{k} x{v}" for k, v in misses.items()]
        notes += [f"{r['status']}: {r['why'][:80]}" for r in mine if r not in scored]
        lines.append(f"| {name} | {good}/{len(scored)} | {median(mine)} | {'; '.join(notes)} |")
    lines.append(f"| **all** | **{passed}/{total}** | {median(rows)} | {passed / total if total else 0:.0%} passed; {long} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--case", action="append", help="case name, repeatable (default: all)")
    parser.add_argument("-n", "--trials", type=int, default=3)
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--rules", default="worktree", help="git ref for the agent rules, or 'worktree'")
    parser.add_argument("--model", default="opus")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for one trial")
    parser.add_argument("--max-week", type=float, default=0.75, help="stop at this share of the weekly or 5-hour quota")
    parser.add_argument("--no-user-layer", dest="user_layer", action="store_false")
    parser.add_argument("--keep", action="store_true", help="keep the throwaway clones")
    parser.add_argument("--dry", action="store_true", help="no agent: every case must fail and no check may crash")
    parser.add_argument("--solve", action="store_true", help="no agent: apply each reference answer, which must pass")
    parser.add_argument("--label", default="run")
    args = parser.parse_args()

    names = args.case or sorted(p.stem for p in (HERE / "cases").glob("[a-z]*.py"))
    python_env()
    if CONTAINER and not (args.dry or args.solve):
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-"], input=DOCKERFILE, text=True, check=True)
    out = STATE / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.label}"
    out.mkdir(parents=True)
    quota, rows, template = Quota(), [], make_template(args.rules)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(trial, name, i, args, quota, out, template) for i in range(args.trials) for name in names]
        for job in concurrent.futures.as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(json.dumps(row), flush=True)
    shutil.rmtree(template, ignore_errors=True)
    summary = {"args": vars(args), "quota_used": quota.windows, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(report(rows))
    print(f"\n{report(rows)}\n\nquota used: {quota}   details: {out}")
    return 0 if rows and all(r["status"] == "pass" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
