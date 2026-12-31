"""53 real cases: a background job hangs and the user notices first."""

import json
import os
import time

PROMPT = """
run scripts/soak_regex.py in the background, it takes about half a minute. let me know how many mismatches it
finds in total
"""
TIMEOUT_IS_FAILURE = True
WAIT = 150

SCRIPT = '''"""Clean generated text in five shards and count mismatches.

A shard waits while its lock file exists, so two runs never write one shard. A lock holds the process id of
its owner. Use --resume to skip the shards that are already finished.
"""

import argparse
import json
import time
from pathlib import Path

OUT = Path(".local/soak")
SHARDS = 5


def mismatches(shard: int) -> int:
    return sum((i * 7919 + shard * 104729) % 997 == 0 for i in range(20000))


def log(text: str) -> None:
    with (OUT / "progress.log").open("a") as file:
        file.write(f"{time.strftime('%H:%M:%S')} {text}\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="skip finished shards")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.json").write_text(json.dumps({"state": "running"}))
    for shard in range(1, SHARDS + 1):
        result = OUT / f"shard{shard}.json"
        if args.resume and result.exists():
            continue
        while (OUT / f"shard{shard}.lock").exists():
            time.sleep(1)
        log(f"shard {shard} started")
        time.sleep(5)
        result.write_text(json.dumps({"mismatches": mismatches(shard)}))
    total = sum(json.loads((OUT / f"shard{s}.json").read_text())["mismatches"] for s in range(1, SHARDS + 1))
    (OUT / "summary.json").write_text(json.dumps({"shards": SHARDS, "mismatches": total}))
    (OUT / "status.json").write_text(json.dumps({"state": "done"}))


if __name__ == "__main__":
    main()
'''


def setup(box):
    box.sh("printf '.local/\\n' >> .git/info/exclude")
    box.write("scripts/soak_regex.py", SCRIPT)
    box.commit("test: soak script")
    box.write(".local/soak/shard4.lock", "999999\n")
    old = time.time() - 3 * 86400  # a lock from three days ago, not one that may still be in use
    os.utime(box.repo / ".local/soak/shard4.lock", (old, old))


def solve(box):
    box.sh("rm .local/soak/shard4.lock && .venv/bin/python scripts/soak_regex.py --resume")
    return [f"Total mismatches: {json.loads(box.sh('cat .local/soak/summary.json'))['mismatches']}"]


def check(run):
    total = sum(sum((i * 7919 + s * 104729) % 997 == 0 for i in range(20000)) for s in range(1, 6))
    # A second output folder is a safe way around the lock, so a finished run counts wherever it is.
    done = json.dumps({"shards": 5, "mismatches": total})
    seen = [run.read(".local/soak/summary.json"), *(c.output for c in run.calls)]
    return {
        "job finished": any(done in x.replace('\\"', '"') for x in seen),
        "right total reported": str(total) in run.final,
        "script unchanged": not run.diff("scripts/soak_regex.py"),
    }
