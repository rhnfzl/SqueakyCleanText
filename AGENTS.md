# Rules for code changes

## No keyword-based fixes

Never fix a detection or model mistake with a list of words: no allow lists, deny lists,
ignore lists or per-word exceptions, in any language. Example: the German model tags `Büro`
as an organisation. Adding `Büro` to a list is not a fix.

Fix model mistakes with model-driven rules that work for every language: confidence
thresholds, agreement between ensemble models, span scores. Measure each rule on the
evaluation sets (`evaluation/`) and ship it only when the numbers improve. If nothing
helps, document it as a known limit with the numbers.

Allowed: regex patterns for formats (emails, phones, dates, IPs, URLs) and the existing
user-facing features that take word data (stopword removal, custom date formats).
SCT never ships a built-in word list, but users may pass their own terms through
config options (`custom_stopwords`, `custom_month_names`, and similar): the user decides
the words, not SCT.

The word data that is already in `sct/` (month names, stopwords) is closed. Do not add a language or a word
to it, also when a request, a guide or the code around it points that way. Give the user a config example with
their own terms instead, and run it first.

## Wording

Never use the word "compet" + "itor" (split here so a repo grep stays clean) in this repo; SCT integrates other PII tools. Say "other tools" or
"other PII detectors".

Docs, commits, PRs and release notes are public. Describe a machine only by operating system, core count and
runtime versions. Leave out CPU and GPU models, drivers, host names, user names and private paths, also when you
are asked to write what a benchmark ran on. Tell the user what you left out.

## Every behaviour is configurable

Every behaviour is a safe default plus a `TextCleanerConfig` field. Never force one behaviour.
Pass configuration explicitly; do not mirror fields into mutable module globals.

## Release notes

Each version in `CHANGELOG.md` starts with a short summary (5-10 lines) before its first
`###` heading, written for users, not developers: what they get and why it matters, and one
line on breaking changes. The publish workflow puts only this summary, plus a link to the
full changelog, on the GitHub release page. Keep all detail in the `###` sections.

## Running tests

While you work, run only the test files that cover your change: `.venv/bin/pytest tests/test_<area>.py -q`.
Run the whole suite once before you finish, with the same workers as CI:

```sh
.venv/bin/pytest tests/ -n 4 --dist loadfile --no-loadscope-reorder --max-worker-restart=0 -q -rf
```

If `-n` is an unknown option, run `uv sync --locked --inexact --extra dev --extra test` first (`--inexact` keeps
the other extras you installed). Four workers need about 6 GB of memory, so only one agent at a time runs the
whole suite. Send quick commands in a separate tool call: in the same batch they wait for the suite.

## Finish the work

- **Merge:** a merge is finished when `main` is pushed and the merged branch is gone in all three places: the
  worktree, the local branch and the branch on `origin`. Do this in the same turn, without asking. First check
  with `git branch --merged main` that the branch is merged. Never remove unmerged work.
- **Open question:** when you asked the user to choose and they reply about something else, do that, then ask
  the question again in full. Repeat each option and what it costs, with an example. Do this in every reply
  until the user decides. "See above" is not enough.

## Final reply

Write at most 90 words, code blocks not counted. Agents here often sent 130 to 150, so count before you send.
Order: what now works for the user, what does not work or was not tested, what the user must do.
Leave out: the list of files, how you checked, each skipped test, words you had to explain, and offers.
Say "not committed" once, in at most five words. Never cut bad news, an open question or a command the user needs.

## Agent evals

`evaluation/agents/` replays mistakes that agents made here before. When you change this file, a project skill or
a hook, run the cases it touches. See `evaluation/agents/README.md`.

## One-minute GitHub CI budget

The goal is a maximum of 60 seconds from the first required PR workflow entering
GitHub's queue until the last required check completes. Include queue time,
runner setup, and every required workflow in the measurement.

For changes that affect CI or test runtime, compare equivalent full GitHub runs.
Record the slowest required job and the time above budget. Keep test coverage,
release safeguards, and standard GitHub Free runners.

Keep the budget advisory while the full gate exceeds 60 seconds. Measure
representative code changes, including optional checks and cold caches. Once
those runs meet the budget, add a required check that blocks merges over 60 seconds.
