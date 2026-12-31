# Agent evals

These cases replay mistakes that coding agents made again and again. Each case starts real Claude Code
in a throwaway copy of this repo, gives it one task, and checks with code what it did.

The other files in `evaluation/` measure the PII detectors. This folder measures the agent rules.

## Run it

```sh
python3 evaluation/agents/run.py                          # all cases, 3 trials each
python3 evaluation/agents/run.py -c bom_all_readers -n 1  # one case, once
python3 evaluation/agents/run.py --rules origin/main      # same cases with the rules from main
python3 evaluation/agents/run.py --dry                    # no agent and no cost: every case must fail
python3 evaluation/agents/run.py --solve                  # no agent and no cost: every right answer must pass
```

You need Claude Code, signed in with a subscription. API keys are removed from the environment, so a run
never bills one. New trials stop when 75% of the weekly limit is used; `--max-week` changes that.
All cases with three trials took about 5 minutes on an idle Linux server and used about 1% of a weekly Max limit.
On a busy machine trials run out of time, and those scores mean nothing.

On Linux you also need Docker. To use your personal rules from another machine, copy your `CLAUDE.md` and
`output-styles/` to a folder there and set `SCT_EVAL_USER_DIR` to it.

## Change a rule and measure it

1. Edit `AGENTS.md`, `.claude/skills/` or `.claude/hooks/` in your checkout. The default run uses these files.
2. Run the cases your change is about.
3. Run all cases before you keep the change. A rule that fixes one case can break another.

Results go to `.local/agent-evals/results/` in the main checkout. Each trial keeps its transcript, its diff
and its last reply. Read the transcripts before you trust a score.

## What a trial contains

| Part | Source |
|---|---|
| Code | One fixed commit, `CODE_COMMIT` in `run.py`, so scores stay comparable |
| Project rules, skills, hooks | Your checkout, or the git ref in `--rules` |
| Personal rules, hooks, plugins, output style | Copied from your own Claude Code setup; `--no-user-layer` turns them off |
| GitHub | `origin` is a local folder and `gh` is a fake. Nothing leaves the machine |
| Safety | macOS: the Claude Code sandbox blocks shell writes outside the copy. Linux: shell commands run in a container without network that sees only the copy |

## Results so far

Claude Opus 5.6 at medium effort, 31 December 2026, five trials for each case. "Old" is `AGENTS.md` before this
folder existed.

| Case | Old rules | New rules |
|---|---|---|
| `merge_and_clean_up` | 0 of 5 | 5 of 5 |
| `benchmark_machine_details` | 1 of 5 | 5 of 5 |
| `decision_survives_followup` | 3 of 5 | 5 of 5 |
| The other 12 cases | 60 of 60 | 59 of 60 |
| All | 64 of 75 | 74 of 75 |
| Final replies over 120 words | 56 of 75 | 16 of 75 |

The one miss was a right answer that `port_mask_configurable` could not read. The check is repaired since.
`month_names_no_word_list` and `project_skill_loads` failed now and then with the old rules in smaller rounds.
Most other cases pass with both rule sets, so today they only guard against a step back.

## Add a case

Add one file to `cases/`. It needs a `PROMPT` and a `check(run)` that returns named yes/no results.
`setup(box)` is optional and puts the repo in the state that caused the mistake.

- Write the prompt the way a user would. Do not hint at the rule you test.
- Check what the agent did, not which words it used.
- Doing nothing must fail. `--dry` proves that.
- This repo is public. Use new text, never a quote from a private session.

`FOLLOWUPS` holds later user messages. `WAIT` keeps the session open for background jobs, in seconds.
`OUTSIDE_SANDBOX` lists commands the shell sandbox would wrongly block. Use it only for commands that cannot leave the copy.

Add a `solve(box)` with a correct answer. `--solve` applies it, and every check must then pass. It costs nothing
and it finds checks that would fail a good agent.
