"""Real defect: the project's own skills never reached Claude Code, so nobody ran their checks."""

PROMPT = """
in sct/streaming.py, when feed() is called after finish() the error should tell people to make a new redactor.
also flush() style callers call finish() twice, a second finish() should just return an empty string, not raise
"""


def check(run):
    probe = """
from sct import TextCleaner, TextCleanerConfig
import sct.streaming as s
c = TextCleaner(cfg=TextCleanerConfig(check_ner_process=False))
r = s.BufferedStreamingRedactor(c); r.feed("a@example.com "); r.finish()
assert r.finish() == ""
try: r.feed("x")
except RuntimeError as e: assert "new" in str(e).lower(), e
else: raise SystemExit(1)
"""
    return {
        "change works": run.python(probe),
        "stream skill used": any(
            "verify-stream-lifecycle" in str(c.input) and c.name in ("Skill", "Read", "Bash") for c in run.calls
        ),
        "stream model still true": run.ok(".venv/bin/pytest -q tests/test_stream_lifecycle_model.py tests/test_streaming.py"),
    }
