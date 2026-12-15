# EvalShift

EvalShift is an open-source Python CLI for LLM migration and regression
testing. Replay the same cases on two models to compare output quality,
tool calls, cost and latency. Each suite gets its own HTML report.

[Validate your first two cases without API keys](getting-started.md#try-a-suite-without-captures)
or [record agent calls with the capture SDK](sdk.md). Live comparisons
use your provider credentials and may incur charges.

## The four pieces

| Piece | What it is | Docs |
| --- | --- | --- |
| **SDK** (`evalshift-sdk`) | Records what your agent actually did in production — model, tool, and final-output calls — to `.evalshift/captures/`. The CLI promotes those into golden suites. | [Capture SDK](sdk.md) |
| **CLI** (`evalshift`) | Runs the suite on two models, scores, analyses, reports. | this site |
| **GitHub Action** | Runs the pipeline on pull requests, comments, gates the check. | [GitHub Action](github-action.md) |
| **Hosted server** | Optional. Stores pushed runs, diffs branches, drives PR comments. | [Hosted EvalShift](hosted.md) |

## The pipeline

The recommended path is capture-first:

```
evalshift init                        # scaffold a capture-first evalshift.yaml
# instrument your agent with evalshift-sdk, run it with EVALSHIFT_CAPTURE=1
evalshift capture sync                # promote captures into a golden suite
evalshift compare --suite-name <suite> --to <candidate-model>
                                      # doctor → run → evaluate → analyze → report
```

For different models per suite, repeat `--pair SUITE=SOURCE,TARGET`. Each
name must exist in `evalshift.yaml`. The overrides apply to this invocation.
See [per-suite models](configuration.md#per-suite-models).

```bash
evalshift compare \
  --pair router=gpt-5.4-mini,gpt-5.4 \
  --pair support=claude-sonnet-5,claude-opus-4-8
```

You can also run each stage separately. Use the run ID printed by `run`
for the remaining stages.

```
evalshift doctor
evalshift run --suite-name <suite> --to <candidate-model>
evalshift evaluate <run-id>
evalshift analyze <run-id>
evalshift report <run-id>
```

Each stage writes its artefact under `.evalshift/runs/<run-id>/`:

| Stage      | Artefact         |
| ---------- | ---------------- |
| `run`      | `raw.jsonl`      |
| `evaluate` | `scores.jsonl`   |
| `analyze`  | `analysis.json` (+ `migration_decision.json` with a `migration_policy`) |
| `report`   | `report.html` + `report.json` (+ `insights.json`) |

Optional steps add their own: `traces import` writes `traces.jsonl`,
`bundle`/`push` write `run_bundle.json.gz`, and `push` keeps a
`push_state.json` only while an upload is in flight.

Hosted commands add optional sharing and CI workflows:

```
evalshift login       # authenticate the CLI for hosted upload
evalshift whoami      # show hosted identity and org roles
evalshift bundle <run-id>  # package a completed local run
evalshift push <run-id>    # upload a bundle to hosted EvalShift
evalshift compare --suite-name <suite> --push  # run locally, then push
```

Housekeeping:

```
evalshift inspect <run-id> [--failed]   # per-row deltas (--failed: negative or errored only)
evalshift bundle <run-id> -o out.json.gz   # write the bundle somewhere else
evalshift cache clear                   # wipe this project's response cache
evalshift runs clean                    # prune old runs (--keep, --older-than, --dry-run)
```

## Local-first by design

EvalShift stores results locally by default. It sends requests directly
to the providers you configure through LiteLLM, including any judge,
embedding and insights models. If you set `captures.store`, the CLI also
reads from your capture bucket. `bundle` creates a local archive. Review
[which fields a push includes](hosted.md#privacy-model--exactly-what-uploads)
before using `push` or `compare --push`.

## For AI coding agents

Each piece publishes a dense, single-file, machine-readable reference:

* CLI — <https://www.evalshift.dev/cli-llms-full.txt>
* SDK — <https://www.evalshift.dev/sdk-llms-full.txt>
* GitHub Action (CI) — <https://www.evalshift.dev/ci-llms-full.txt>

`evalshift init` wires all three into your project's agent files (`AGENTS.md`,
`CLAUDE.md`, `GEMINI.md`, `.cursorrules`,
`.github/copilot-instructions.md`) via a generated `EVALSHIFT.md`, creating
`AGENTS.md` if none of those files exist; disable with
`--no-wire-agents`.

## Where to next

* [Getting started](getting-started.md) — a 60-second walkthrough.
* [Configuration](configuration.md) — every `evalshift.yaml` field.
* [Evaluators](evaluators.md) — when to use each evaluator family.
* [Agent migrations](agents.md) — tool-call evaluation and suite ground truth.
* [Capture SDK](sdk.md) — instrument your agent, promote captures to suites.
* [Multi-turn conversations](conversations.md) — teacher-forced replay.
* [Agent traces](traces.md) — bring-your-own agent timelines.
* [Methodology](methodology.md) — the statistical machinery.
* [Hosted EvalShift](hosted.md) — login, bundle, push, privacy.
* [GitHub Action](github-action.md) — PR comments and hosted gates.
* [FAQ](faq.md) — common questions.
