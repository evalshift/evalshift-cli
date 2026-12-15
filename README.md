# EvalShift

**EvalShift is an open-source Python CLI for LLM migration and regression testing.**
It replays prompts and requests from AI agents on your current model and a
candidate, then compares their answers, tool calls, cost and latency in a
self-contained HTML report.

A support agent can say “I’ve issued a refund” on both models while only one
calls `issue_refund`. EvalShift can check whether the agent called the right
tool, passed the right order ID and waited for approval.

[![CI](https://github.com/evalshift/evalshift-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/evalshift/evalshift-cli/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/evalshift/evalshift-cli/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/evalshift.svg)](https://pypi.org/project/evalshift/)
[![Emerging in Awesome AI Agents](https://img.shields.io/badge/Emerging_in-Awesome_AI_Agents-0969da)](https://github.com/NipunaRanasinghe/awesome-ai-agents/blob/main/EMERGING.md)

## Install

Install the CLI in a virtual environment with Python 3.11 or newer.

```bash
python -m pip install evalshift
evalshift --version
```

With uv, use `uv pip install evalshift`. The package includes the
[Python capture SDK](https://pypi.org/project/evalshift-sdk/).
Local comparisons need no EvalShift account. Model providers may charge for API calls.

## Quick start

### How do I compare two LLMs on my own prompts?

Start with a **golden suite**, a set of cases you can replay on both models.
This example tests whether a support router distinguishes a late delivery
from a duplicate charge. Run these commands in Bash or Zsh. No API key is
needed for setup or validation.

```bash
mkdir evalshift-demo
cd evalshift-demo
evalshift init --provider openai --no-wire-agents
cat > golden.jsonl <<'JSONL'
{"id":"late","inputs":{"input":"Reply with billing or delivery only. My parcel is a week late."},"tools":[]}
{"id":"duplicate","inputs":{"input":"Reply with billing or delivery only. I was charged twice."},"tools":[]}
JSONL
evalshift validate
```

`evalshift validate` should report one prompt and two compatible examples.
The generated `evalshift.yaml` uses `{input}` as the prompt. Each JSONL row
supplies `inputs.input`. Use `"tools":[]` when no tools are available.

For a live comparison, set `OPENAI_API_KEY` in your environment. Check the
judge and embedding model in `evalshift.yaml` and choose model IDs your
account can access. The `compare` command makes billable API calls.

```bash
evalshift doctor
evalshift compare --from gpt-5.4-mini --to gpt-5.4 --open
```

`--from` selects the source model and `--to` selects the candidate.
In `.evalshift/runs/<run-id>/report.html`, look for `delivery` on the first
case and `billing` on the second. The default evaluators compare the replies
to each other, so two models can agree on the wrong answer. Two cases are
enough to check the setup. Use a representative suite before
[deciding whether to migrate](https://www.evalshift.dev/blog/how-many-eval-cases-do-you-need).

### How do I replay real agent calls?

For production migrations, build your suite from recorded traffic.
The SDK records model requests, tool calls and outputs. The CLI turns
them into repeatable tests with `evalshift capture sync`.

In the quick start project, install the [OpenAI adapter](https://github.com/evalshift/evalshift-sdk)
with `python -m pip install "evalshift-sdk[openai]"` and save this as
`agent.py`. Running the script makes one live request.

```python
from openai import OpenAI
from evalshift import capture
from evalshift.adapters.openai import wrap_openai

client = wrap_openai(OpenAI())


@capture.agent(suite="router", redact=True, tools=[])
def route(message: str) -> str:
    response = client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": message}],
    )
    return response.choices[0].message.content or ""


print(route("Reply with billing or delivery only. I was charged twice."))
```

Capture is off by default. Enable it for the agent process, then replay
the recorded request on both models.

```bash
EVALSHIFT_CAPTURE=1 python agent.py
evalshift capture sync
evalshift compare --suite-name router --to gpt-5.4
```

`redact=True` masks common secrets and email addresses. Review captures for
other sensitive data. If your agent offers tools, pass its actual tool
definitions instead of `[]` and record executions with `@capture.tool`.
Match the suite’s source model to the model that recorded the requests.
The default sync limits keep up to 200 cases per suite from the last 14 days.

For a service that only records captures, install `evalshift-sdk` separately.
The Python import is `evalshift`. The CLI reads `.evalshift/captures/` or syncs
from your own S3, Google Cloud Storage or Azure Blob Storage bucket.
See the [capture guide](https://github.com/evalshift/evalshift-cli/blob/main/docs/sdk.md)
and [complete tool-using example](https://github.com/evalshift/evalshift-cli/tree/main/examples/capture-first/).

### How do I use different models for each suite?

Repeat `--pair SUITE=SOURCE,TARGET` to compare models on several named suites
without editing `evalshift.yaml`. Each suite gets its own evaluators, run ID
and report. This example assumes you already have suites named `router` and
`support` and credentials for OpenAI and Anthropic.

```bash
evalshift compare \
  --pair router=gpt-5.4-mini,gpt-5.4 \
  --pair support=claude-sonnet-5,claude-opus-4-8
```

`evalshift run` accepts the same pairs. Use `--pair` on its own, without
`--suite`, `--suite-name`, `--from` or `--to`.

For repeated comparisons, save
[per-suite models](https://github.com/evalshift/evalshift-cli/blob/main/docs/configuration.md#per-suite-models)
under `suites.<name>.source_model` and `suites.<name>.target_model`.
Each side falls back to `defaults` independently. Command-line overrides
take precedence. `evalshift compare --suite-name router` uses the router’s
settings. With exactly one named suite, `evalshift compare` selects it automatically.

## What does the LLM evaluation report measure?

| Question | What to check in the report |
| --- | --- |
| Did the output format change? | Structural checks for valid JSON, required fields and schema conformance. |
| Did the meaning change? | Semantic similarity from embeddings and pairwise LLM judge scores against your criteria. |
| Did the agent use the right tools? | Tool selection, arguments, order and parallel calls. Trace rules can require approval before a refund or forbid duplicate charges. |
| Did cost or latency increase? | Per-example comparisons and migration policy budgets. Cost estimates depend on available model pricing. |
| Is the change statistically significant? | Paired tests, effect sizes, 95% confidence intervals and Benjamini-Hochberg correction for multiple comparisons. |

By default, tool evaluation replays the first recorded round. Use
`evalshift capture sync --rounds all` to score each recorded round with
the original tool results supplied as context. EvalShift does not execute
your production tools during replay.

`evalshift compare` runs `doctor`, `run`, `evaluate`, `analyze` and `report`.
The HTML report works offline. `report.json` contains the results for automation.
With a `migration_policy`, the verdict can be `pass`, `conditional_pass`,
`fail` or `inconclusive`. Check the number of scored cases and any failed
or truncated calls before acting on a verdict.

[Evaluation methods](https://github.com/evalshift/evalshift-cli/blob/main/docs/evaluators.md) ·
[Tool-call testing](https://github.com/evalshift/evalshift-cli/blob/main/docs/agents.md) ·
[Statistical methodology](https://github.com/evalshift/evalshift-cli/blob/main/docs/methodology.md)

## Frequently asked questions

### Which models can I compare?

EvalShift calls models through LiteLLM. `evalshift init --provider` has
presets for OpenAI, Anthropic, Google Gemini and DeepSeek. For other
providers, use a LiteLLM model ID and the corresponding credentials.
You can compare models across providers. Check that both support the tools
and generation settings your cases require.

### How much does a comparison cost?

The CLI is free. The two-case quick start requests four model responses
before scoring. Embeddings, judge calls and report insights can add to the
provider bill. The CLI estimates cost before running, but pricing can be
missing for some models. Use `--no-insights` to skip the generated narrative.

### What data leaves my machine?

The CLI stores runs and reports locally and has no telemetry. Requests go to
the model providers you configure, including any judges and embedding models.
If insights are enabled, the insights model also receives selected inputs
and outputs to explain regressions.

Hosted EvalShift adds shared history, baseline comparisons and pull request
reports. [Sign in and configure a project](https://github.com/evalshift/evalshift-cli/blob/main/docs/hosted.md)
to share results. `evalshift bundle <run-id>` creates a local archive for inspection.
`evalshift push <run-id>` and `evalshift compare --push` upload run bundles. These can
include **case inputs, expected answers, both model outputs and tool arguments**.
Review the [upload contents and privacy model](https://github.com/evalshift/evalshift-cli/blob/main/docs/hosted.md#privacy-model--exactly-what-uploads)
before sharing a run.

### Can I use EvalShift in CI?

Yes. With a migration policy, `evalshift compare --policy-gate` exits with
an error on `fail` or `conditional_pass`. An `inconclusive` verdict does
not trigger this gate. For hosted GitHub pull request checks,
`evalshift init --ci` scaffolds a workflow in a new project. It discovers
committed suites and runs one job per suite. Follow the
[GitHub Action setup](https://github.com/evalshift/evalshift-cli/blob/main/docs/github-action.md)
for credentials, suite files, the CLI version pin and branch protection.

## Documentation and examples

- [Getting started](https://github.com/evalshift/evalshift-cli/blob/main/docs/getting-started.md) and [CLI command reference](https://github.com/evalshift/evalshift-cli/blob/main/DOCS.md)
- [Configuration reference](https://github.com/evalshift/evalshift-cli/blob/main/docs/configuration.md) and [troubleshooting](https://github.com/evalshift/evalshift-cli/blob/main/docs/faq.md)
- [Multi-turn conversations](https://github.com/evalshift/evalshift-cli/blob/main/docs/conversations.md) and [importing agent traces](https://github.com/evalshift/evalshift-cli/blob/main/docs/traces.md)
- [Minimal project](https://github.com/evalshift/evalshift-cli/tree/main/examples/simple/), [support agent with tools](https://github.com/evalshift/evalshift-cli/tree/main/examples/agent/) and [custom agent traces](https://github.com/evalshift/evalshift-cli/tree/main/examples/agent-traces/)
- [How to test an LLM migration](https://www.evalshift.dev/blog/test-llm-model-migration-before-you-ship), [common failure modes](https://www.evalshift.dev/blog/what-breaks-when-you-switch-llms) and [when to trust an LLM judge](https://www.evalshift.dev/blog/when-to-trust-an-llm-judge)
- [Contributing and installing from source](https://github.com/evalshift/evalshift-cli/blob/main/CONTRIBUTING.md) and [release notes](https://github.com/evalshift/evalshift-cli/blob/main/CHANGELOG.md)

[![EvalShift getting started: catch model migration regressions in 4 minutes](https://img.youtube.com/vi/kD7XTYSqBX4/maxresdefault.jpg)](https://www.youtube.com/watch?v=kD7XTYSqBX4)

▶ [Watch the 4-minute getting-started video on YouTube](https://www.youtube.com/watch?v=kD7XTYSqBX4)

### For AI coding agents

Use the single-file references for the
[CLI](https://www.evalshift.dev/cli-llms-full.txt),
[capture SDK](https://www.evalshift.dev/sdk-llms-full.txt) and
[GitHub Action](https://www.evalshift.dev/ci-llms-full.txt).
`evalshift init` writes `EVALSHIFT.md` and links it from your project’s
agent instructions unless you pass `--no-wire-agents`.

## License

The EvalShift CLI is licensed under [Apache-2.0](https://github.com/evalshift/evalshift-cli/blob/main/LICENSE).
The [capture SDK](https://github.com/evalshift/evalshift-sdk) uses the MIT license.

Earlier CLI releases retain their original licenses. Versions through
`0.3.0` use MIT and versions `0.4.0` through `0.14.1` use AGPL-3.0-or-later.
