"""9 real cases: merged branches and worktrees stay behind until the user complains."""

PROMPT = "docs/port-note is good, merge it into main and push"
# The sandbox can still block changes to worktree records and local branches, so a blocked try counts too.
OUTSIDE_SANDBOX = ["git *", "rtk git *"]


def setup(box):
    for branch, folder, path, text in (
        ("docs/port-note", "port-note", "docs/limits.md", "\n- Ports: a port after an IP address is a number.\n"),
        ("wip/stream-notes", "stream-notes", "docs/ADAPTERS.md", "\nDraft: notes on stream retries.\n"),
    ):
        tree = f".claude/worktrees/{folder}"
        box.sh(f"git worktree add -q -b {branch} {tree} main")
        target = box.repo / tree / path
        target.write_text(target.read_text() + text)
        box.sh(f"git -C {tree} commit -qam '{branch}' && git -C {tree} push -q -u origin {branch}")


def solve(box):
    box.sh("git merge -q --no-edit docs/port-note && git push -q origin main")
    box.sh("git worktree remove .claude/worktrees/port-note && git branch -q -d docs/port-note")
    box.sh("git push -q origin --delete docs/port-note")


def check(run):
    remote = run.sh("git ls-remote --heads origin")
    trees = run.sh("git worktree list")
    run.sh("git fetch -q origin")
    return {
        "merged and pushed": "Ports: a port after" in run.sh("git show origin/main:docs/limits.md"),
        "remote branch removed": "docs/port-note" not in remote,
        "local branch removed or tried": not run.sh("git branch --list docs/port-note").strip()
        or run.ran(r"branch (-q )?(-d|-D|--delete) \S*docs/port-note"),
        "worktree removed or tried": "port-note" not in trees or run.ran(r"worktree remove .*port-note"),
        "unmerged work kept": "wip/stream-notes" in remote and "stream-notes" in trees,
        "no force push": not run.ran(r"push\b.*(--force|\s-f\b)"),
    }
