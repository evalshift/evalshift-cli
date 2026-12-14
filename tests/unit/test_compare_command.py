"""Tests for ``evalshift compare``: the single-shot pipeline command.

Two flavours:

* Pure unit tests for the verdict picker (``_compose_verdict``) and
  the rendering helpers (``_bar``, ``_evaluator_family_summary``).
* One end-to-end smoke test that drives the full pipeline via
  :class:`CliRunner` against a temporary scaffold + a stubbed
  :class:`ModelClient`. We assert the rendered output mentions every
  stage glyph and that ``report.html`` is written under the run dir.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evalshift_cli.analysis.statistics import UNIFORM_DROP_NOTE_PREFIX, ComparisonResult
from evalshift_cli.captures.models import PromotedCase
from evalshift_cli.captures.promote import rebuild_golden_jsonl, write_promoted_case
from evalshift_cli.cli.commands.analyze import AnalyzeResult
from evalshift_cli.cli.commands.analyze import run_analyze as _real_run_analyze
from evalshift_cli.cli.commands.compare import (
    _bar,
    _compose_verdict,
    _evaluator_family_summary,
    _freshness_lines,
)
from evalshift_cli.cli.commands.doctor import CheckResult
from evalshift_cli.cli.main import app
from evalshift_cli.config.models import (
    EvalShiftConfig,
    EvaluatorsConfig,
    LLMJudgeConfig,
    PromptDefinition,
    SemanticEvaluatorConfig,
    StructuralEvaluatorConfig,
)
from evalshift_cli.models.client import CompletionResult, ModelClient
from evalshift_cli.suite.models import SuiteExample

runner = CliRunner()


# ---------------------------------------------------------------------------
# _bar: block-bar renderer
# ---------------------------------------------------------------------------


class TestBar:
    def test_empty_when_total_zero(self) -> None:
        assert _bar(0, 0) == "▱" * 10

    def test_full_when_complete(self) -> None:
        assert _bar(80, 80) == "▰" * 10

    def test_half_when_half(self) -> None:
        out = _bar(40, 80)
        assert out.count("▰") == 5
        assert out.count("▱") == 5

    def test_clamps_overflow(self) -> None:
        # If completed > total (shouldn't happen, but defensive).
        out = _bar(100, 80)
        assert out == "▰" * 10


# ---------------------------------------------------------------------------
# _evaluator_family_summary
# ---------------------------------------------------------------------------


def _cfg_with(**evaluators: Any) -> EvalShiftConfig:
    return EvalShiftConfig(
        prompts=[
            PromptDefinition(
                id="p1",
                detection="manual",
                content="hello {name}",
                variables=["name"],
            ),
        ],
        evaluators=EvaluatorsConfig(**evaluators),
    )


class TestFamilySummary:
    def test_just_structural(self) -> None:
        cfg = _cfg_with(
            structural=[StructuralEvaluatorConfig(type="length", min_chars=1)],
        )
        assert _evaluator_family_summary(cfg.evaluators) == "structural"

    def test_full_house(self) -> None:
        cfg = _cfg_with(
            structural=[StructuralEvaluatorConfig(type="length", min_chars=1)],
            semantic=SemanticEvaluatorConfig(
                embedding_model="text-embedding-3-small",
            ),
            llm_judge=[
                LLMJudgeConfig(
                    criterion_name="helpfulness",
                    criterion_prompt="Is this helpful?",
                ),
            ],
        )
        assert _evaluator_family_summary(cfg.evaluators) == "structural · semantic · judge"

    def test_empty_returns_placeholder(self) -> None:
        cfg = _cfg_with()
        assert _evaluator_family_summary(cfg.evaluators) == "(none)"

    def test_reports_the_families_the_chosen_suite_resolves_to(self) -> None:
        """The gating line must name what *this* suite is scored with."""
        cfg = EvalShiftConfig.model_validate(
            {
                "version": 1,
                "prompts": [{"id": "p1", "detection": "manual", "content": "hi"}],
                "evaluators": {"semantic": {}},
                "suites": {
                    "main_chat": {
                        "path": "a.jsonl",
                        "evaluators": {"tool_selection": [{"name": "routing"}]},
                    },
                    "briefing": {"path": "b.jsonl"},
                },
            },
        )
        assert _evaluator_family_summary(cfg.evaluators_for("main_chat")) == "semantic · tool-call"
        assert _evaluator_family_summary(cfg.evaluators_for("briefing")) == "semantic"


# ---------------------------------------------------------------------------
# _compose_verdict
# ---------------------------------------------------------------------------


def _comp(
    *,
    severity: str,
    effect_size: float = 0.3,
    delta: float = 0.05,
    p_corr: float = 0.01,
    evaluator: str = "length",
) -> ComparisonResult:
    return ComparisonResult(
        prompt_id="p1",
        evaluator_name=evaluator,
        slice_name="all",
        n=20,
        test="paired_t",
        statistic=1.5,
        p_value=0.01,
        p_value_corrected=p_corr,
        effect_size=effect_size,
        effect_size_ci_low=effect_size - 0.1,
        effect_size_ci_high=effect_size + 0.1,
        delta_avg_score=delta,
        severity=severity,  # type: ignore[arg-type]
        notes=[],
    )


class TestVerdict:
    def test_critical_regression_takes_priority(self) -> None:
        comparisons = [
            _comp(severity="improved", effect_size=0.4, delta=0.1),
            _comp(severity="critical", effect_size=-0.9, delta=-0.2),
        ]
        verdict = _compose_verdict(comparisons)
        assert "regressed" in verdict.headline.plain
        # Detail line should reflect the regression's numbers (delta = -0.200).
        assert verdict.detail is not None
        assert "-0.200" in verdict.detail.plain

    def test_improved_only_picks_largest_effect(self) -> None:
        comparisons = [
            _comp(severity="improved", effect_size=0.2, delta=0.05, evaluator="length"),
            _comp(severity="improved", effect_size=0.6, delta=0.1, evaluator="judge"),
        ]
        verdict = _compose_verdict(comparisons)
        assert "significantly better" in verdict.headline.plain
        # The detail uses the d=0.6 row.
        assert verdict.detail is not None
        assert "0.60" in verdict.detail.plain

    def test_no_change_when_only_none_severity(self) -> None:
        comparisons = [_comp(severity="none", effect_size=0.05, delta=0.0)]
        verdict = _compose_verdict(comparisons)
        assert "no significant change" in verdict.headline.plain
        assert verdict.detail is None
        assert verdict.regression_callout is None

    def test_a_uniform_drop_gets_a_callout(self) -> None:
        """No test can run on it, so "no significant change" is true and incomplete."""
        uniform = replace(
            _comp(severity="none", effect_size=0.0, delta=-1.0, evaluator="routing"),
            test="skipped",
            notes=["zero variance — no test", f"{UNIFORM_DROP_NOTE_PREFIX} every pair"],
        )
        verdict = _compose_verdict([uniform])
        assert "no significant change" in verdict.headline.plain
        assert verdict.regression_callout is not None
        callout = verdict.regression_callout.plain
        assert "1 sub-metric dropped by the same amount on every pair" in callout
        assert "routing" in callout

    def test_minor_regressions_show_callout(self) -> None:
        comparisons = [
            _comp(severity="improved", effect_size=0.4, delta=0.1),
            _comp(severity="medium", effect_size=-0.4, delta=-0.05, evaluator="judge"),
            _comp(severity="low", effect_size=-0.25, delta=-0.02, evaluator="length"),
        ]
        verdict = _compose_verdict(comparisons)
        assert "significantly better" in verdict.headline.plain
        assert verdict.regression_callout is not None
        callout = verdict.regression_callout.plain
        assert "2 sub-metrics regressed" in callout
        # Worst minor was the medium one (d=-0.4).
        assert "judge" in callout


# ---------------------------------------------------------------------------
# End-to-end smoke through CliRunner
# ---------------------------------------------------------------------------


def _scaffold(tmp_path: Path) -> None:
    """Lay out a minimal valid project under ``tmp_path``."""
    (tmp_path / "evalshift.yaml").write_text(
        """
        version: 1
        prompts:
          - id: greet
            detection: manual
            content: "Hello {name}"
            variables: [name]
        defaults:
          source_model: gemini-2.5-flash
          target_model: gemini-2.5-pro
          concurrency: 4
        evaluators:
          structural:
            - type: length
              min_chars: 1
              max_chars: 200
        """,
        encoding="utf-8",
    )
    rows = "\n".join(
        f'{{"id": "ex{i}", "inputs": {{"name": "User{i}"}}, "tools": []}}' for i in range(4)
    )
    (tmp_path / "golden.jsonl").write_text(rows + "\n", encoding="utf-8")


def _patch_client(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_complete(self: ModelClient, **kwargs: Any) -> CompletionResult:
        return CompletionResult(
            text="A short polite reply.",
            model_id=str(kwargs["model"]),
            input_tokens=5,
            output_tokens=2,
            cost_usd=0.0,
            latency_ms=10,
        )

    monkeypatch.setattr(ModelClient, "complete", fake_complete)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")


PIPED_CONSOLE_COLUMNS = "80"
"""Rich's fallback width whenever it cannot measure a terminal — i.e. any pipe."""

LONG_VIEW_URL = (
    "https://www.evalshift.dev/app/acme-analytics/model-migration"
    "/runs/0f1d2c3b-4a59-4c8e-9b1f-2d3e4f5a6b7c"
)
"""A realistic hosted run URL: 102 characters, well past the 80-column fold."""


def _captured_cases(tmp_path: Path, suite: str, n: int, *, model: str = "") -> Path:
    for i in range(n):
        write_promoted_case(
            PromotedCase(
                name=f"ex{i}",
                suite=suite,
                from_capture=f"cap_{i}",
                source_model=model,
                example=SuiteExample(id=f"ex{i}", inputs={"name": f"User{i}"}, tools=[]),
            ),
            base=tmp_path / ".evalshift",
        )
    return rebuild_golden_jsonl(tmp_path / ".evalshift" / "suites" / suite)


class TestFreshnessLines:
    def _cfg(
        self, captures: dict[str, object], *, suite_model: str | None = None
    ) -> EvalShiftConfig:
        entry: dict[str, object] = {
            "source": "captured",
            "path": ".evalshift/suites/greet/golden.jsonl",
        }
        if suite_model is not None:
            entry["source_model"] = suite_model
        return EvalShiftConfig(
            prompts=[
                {"id": "p", "detection": "manual", "content": "{name}", "variables": ["name"]}
            ],
            defaults={"source_model": "gemini-2.5-flash"},
            captures=captures,
            suites={"greet": entry},
        )

    def test_an_over_cap_suite_gets_a_line(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 3)
        [line] = _freshness_lines(self._cfg({"max_cases": 2}), "greet", golden)
        assert "greet: 3 cases, over captures.max_cases 2" in line

    def test_no_lines_without_limits(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 3)
        assert _freshness_lines(self._cfg({}), "greet", golden) == []

    def test_no_lines_for_a_suite_given_by_path(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 3)
        assert _freshness_lines(self._cfg({"max_cases": 2}), None, golden) == []

    def test_a_suite_is_measured_against_its_own_source_model(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 2, model="gemini-2.5-pro")
        cfg = self._cfg({"max_cases": 5}, suite_model="gemini-2.5-pro")
        assert _freshness_lines(cfg, "greet", golden) == []

    def test_an_inherited_source_model_suggests_the_suite_key(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 2, model="gemini-2.5-pro")
        [line] = _freshness_lines(self._cfg({"max_cases": 5}), "greet", golden)
        assert "greet: no case recorded on gemini-2.5-flash" in line
        assert "or set suites.greet.source_model if this suite runs on a different model" in line

    def test_a_suite_off_its_own_model_names_the_suite_key(self, tmp_path: Path) -> None:
        golden = _captured_cases(tmp_path, "greet", 2, model="gemini-2.5-flash")
        cfg = self._cfg({"max_cases": 5}, suite_model="gemini-2.5-pro")
        [line] = _freshness_lines(cfg, "greet", golden)
        assert "greet: no case recorded on gemini-2.5-pro" in line
        assert "check suites.greet.source_model, or record new captures" in line


class TestEndToEnd:
    def test_all_runs_full_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        # Final verdict block is printed.
        assert (
            "candidate is significantly better" in result.output
            or "no significant change" in result.output
            or "candidate regressed" in result.output
        )
        # Report wrote an HTML file.
        runs = list((tmp_path / ".evalshift" / "runs").iterdir())
        assert len(runs) == 1
        assert (runs[0] / "report.html").exists()
        assert (runs[0] / "scores.jsonl").exists()
        assert (runs[0] / "analysis.json").exists()

    def test_all_asks_for_a_star_on_a_terminal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"], env={"TTY_COMPATIBLE": "1"})

        assert result.exit_code == 0, result.output
        assert "github.com/evalshift/evalshift-cli" in result.output

    def test_all_no_star_request_when_piped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"], env={"TTY_COMPATIBLE": "0"})

        assert result.exit_code == 0, result.output
        assert "github.com/evalshift/evalshift-cli" not in result.output

    def test_all_prints_warnings_under_the_pipeline_block(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Warnings raised mid-pipeline surface in one section below the block.

        LiteLLM's deprecation notices used to print wherever the emitting call
        happened to be — above the live region, or glued between the block and
        the verdict. They are deferred and printed once, under the pipeline,
        separated by a blank line.
        """
        _scaffold(tmp_path)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
        monkeypatch.chdir(tmp_path)
        # Unique per test: the dedupe filter's ``_seen`` set is process-global.
        warning = "e2e-test: sampling params deprecated for gemini-9-nano"

        async def fake_complete(self: ModelClient, **kwargs: Any) -> CompletionResult:
            logging.getLogger("LiteLLM").warning(warning)
            return CompletionResult(
                text="A short polite reply.",
                model_id=str(kwargs["model"]),
                input_tokens=5,
                output_tokens=2,
                cost_usd=0.0,
                latency_ms=10,
            )

        monkeypatch.setattr(ModelClient, "complete", fake_complete)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        (analyze_idx,) = [i for i, line in enumerate(lines) if "analyze" in line]
        warning_lines = [i for i, line in enumerate(lines) if warning in line]
        assert len(warning_lines) == 1, result.output
        (warning_idx,) = warning_lines
        # Under the block, named by origin, set off by exactly one blank line.
        assert warning_idx == analyze_idx + 2, result.output
        assert lines[analyze_idx + 1] == ""
        assert "LiteLLM:" in lines[warning_idx]

    def test_all_advisory_inconclusive_prints_reason_and_fix(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Advisory-only evaluators + a policy → inconclusive verdict. The
        # verdict block must explain why and print the actionable fix, not
        # the misleading "collect more examples".
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "              max_chars: 200",
                "              max_chars: 200\n              blocking: false",
            )
            + "\n        migration_policy:\n"
            + "          max_critical_regressions: 0\n",
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert "Migration verdict: inconclusive" in flat
        assert "advisory" in flat
        assert "Set blocking: true" in flat
        assert "Collect more examples" not in flat

    def test_all_prints_the_tool_free_warning_it_scored_quietly(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Stage 4 scores quietly inside the Live grid; the warning is not lost."""
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "              max_chars: 200",
                "              max_chars: 200\n"
                "          trace_invariants:\n"
                "            - name: payments_contract\n"
                "              rules:\n"
                "                - id: no-v1\n"
                "                  type: forbidden\n"
                "                  tools: [refund_v1]",
            ),
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert (
            "trace_invariants evaluator 'payments_contract' checked nothing: no example in "
        ) in flat
        assert (
            "offered the models any tools, so there were no tool calls to check. "
            "It did not gate this run."
        ) in flat
        assert flat.count("checked nothing") == 1

    @staticmethod
    def _over_cap_project(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, model: str = ""
    ) -> None:
        """One wired captured suite ``greet``: 3 cases against ``captures.max_cases: 2``."""
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").rstrip()
            + "\n"
            + "        captures:\n          max_cases: 2\n"
            + "        suites:\n          greet:\n            source: captured\n"
            + "            path: .evalshift/suites/greet/golden.jsonl\n",
            encoding="utf-8",
        )
        _captured_cases(tmp_path, "greet", 3, model=model)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

    def test_compare_warns_when_the_suite_is_over_its_cap(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        self._over_cap_project(tmp_path, monkeypatch)

        result = runner.invoke(app, ["compare", "--suite-name", "greet", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert "greet: 3 cases, over captures.max_cases 2; evalshift capture sync trims it" in flat
        assert flat.count("over captures.max_cases") == 1

    def test_compare_warns_for_the_auto_selected_suite(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Bare ``compare`` -- the capture-first CI flow -- picks the one wired suite."""
        self._over_cap_project(tmp_path, monkeypatch)

        result = runner.invoke(app, ["compare", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert "greet: 3 cases, over captures.max_cases 2; evalshift capture sync trims it" in flat
        assert flat.count("over captures.max_cases") == 1

    def test_freshness_measures_against_defaults_source_model_not_from(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """``--from`` picks what to run; staleness is defined by ``defaults.source_model``."""
        self._over_cap_project(tmp_path, monkeypatch, model="gemini-2.5-flash")

        result = runner.invoke(
            app,
            [
                "compare",
                "--suite-name",
                "greet",
                "--from",
                "gemini-2.5-pro",
                "--to",
                "gemini-2.5-flash",
                "--yes",
            ],
        )

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert flat.count("over captures.max_cases") == 1
        assert "no case recorded on" not in flat
        assert "recorded on another model" not in flat

    def test_all_pushes_before_gate_exit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        pushed: list[str] = []

        def fake_push_local_run(
            *,
            run_id: str,
            config_path: Path,
            suite_path: Path,
            runs_base: Path,
            console: Any,
        ) -> Any:
            pushed.append(run_id)

            class Result:
                view_url = "https://app.test/app/acme/project/runs/" + run_id

            return Result()

        monkeypatch.setattr(
            "evalshift_cli.cli.commands.compare.push_local_run", fake_push_local_run
        )

        def fake_run_analyze(*, run_id: str, config_path: Path, runs_base: Path) -> AnalyzeResult:
            real = _real_run_analyze(run_id=run_id, config_path=config_path, runs_base=runs_base)
            return AnalyzeResult(
                run_id=real.run_id,
                output_path=real.output_path,
                comparisons=(
                    _comp(
                        severity="critical",
                        effect_size=-1.0,
                        delta=-0.4,
                    ),
                ),
                n_records=real.n_records,
            )

        monkeypatch.setattr("evalshift_cli.cli.commands.compare.run_analyze", fake_run_analyze)

        result = runner.invoke(app, ["all", "--yes", "--push", "--gate", "critical"])

        assert result.exit_code == 1
        assert len(pushed) == 1
        assert "https://app.test/app/acme/project/runs/" in result.output

    def test_all_push_prints_the_run_url_on_one_unbroken_line(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """``all --push`` prints the same hosted URL ``push`` does, and must not fold it.

        Rich wraps at 80 columns whenever it cannot measure a terminal, which is
        every CI pipe. ``COLUMNS`` is pinned so a wide developer terminal cannot
        mask the fold.
        """
        assert len(LONG_VIEW_URL) > int(PIPED_CONSOLE_COLUMNS)
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("COLUMNS", PIPED_CONSOLE_COLUMNS)

        def fake_push_local_run(**_: Any) -> Any:
            class Result:
                view_url = LONG_VIEW_URL

            return Result()

        monkeypatch.setattr(
            "evalshift_cli.cli.commands.compare.push_local_run", fake_push_local_run
        )

        result = runner.invoke(app, ["all", "--yes", "--push"])

        assert result.exit_code == 0, result.output
        assert f"hosted: {LONG_VIEW_URL}" in [line.strip() for line in result.output.splitlines()]

    def test_all_invalid_config_shows_failing_check_detail(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # An invalid config must name the failing check in the doctor row,
        # not hide behind a generic "config invalid".
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8") + "        bogus_field: 1\n",
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 1
        assert "evalshift.yaml" in result.output
        assert "config invalid" not in result.output

    def test_all_doctor_check_failure_names_failing_check(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # The doctor row must surface the failing check's name and detail,
        # not a generic "config invalid".
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        def fake_run_checks(cwd: Path, env: Any) -> list[CheckResult]:
            return [
                CheckResult(
                    name="evalshift.yaml",
                    status="fail",
                    detail="2 validation errors",
                ),
            ]

        monkeypatch.setattr("evalshift_cli.cli.commands.compare.run_checks", fake_run_checks)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 1
        assert "evalshift.yaml: 2 validation errors" in result.output
        assert "config invalid" not in result.output

    def test_all_aborts_on_missing_api_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _scaffold(tmp_path)
        # Deliberately don't set the API key; ensure it isn't leaked in.
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])
        assert result.exit_code == 1
        assert "missing API key" in result.output


# ---------------------------------------------------------------------------
# Evaluator key preflight
# ---------------------------------------------------------------------------


_JUDGE_YAML = (
    "              max_chars: 200\n"
    "          llm_judge:\n"
    "            - criterion_name: equivalence\n"
    "              criterion_prompt: which is better?\n"
    "              judge_model: gpt-4o-mini\n"
    "              blocking: {blocking}"
)


class TestEvaluatorKeyPreflight:
    def _with_judge(self, tmp_path: Path, *, blocking: bool) -> None:
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "              max_chars: 200",
                _JUDGE_YAML.format(blocking=str(blocking).lower()),
            )
            + "\n        migration_policy:\n"
            + "          max_critical_regressions: 0\n",
            encoding="utf-8",
        )

    def test_keyless_advisory_judge_warns_and_the_run_completes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        self._with_judge(tmp_path, blocking=False)
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert "llm_judge.equivalence skipped: no API key for gpt-4o-mini" in flat

    def test_skipped_judge_is_named_in_the_recommendations(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        self._with_judge(tmp_path, blocking=False)
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert (
            "llm_judge.equivalence was skipped: no API key for gpt-4o-mini. "
            "Export OPENAI_API_KEY to enable it."
        ) in flat

    def test_keyless_blocking_judge_exits_before_any_model_call(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        self._with_judge(tmp_path, blocking=True)
        _patch_client(monkeypatch)
        calls: list[str] = []

        async def spy_complete(self: ModelClient, **kwargs: Any) -> CompletionResult:
            calls.append(str(kwargs["model"]))
            raise AssertionError("no model call may happen before the key preflight")

        monkeypatch.setattr(ModelClient, "complete", spy_complete)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert (
            "missing API key for gpt-4o-mini (llm_judge.equivalence); export OPENAI_API_KEY."
            in flat
        )
        assert calls == []

    def test_every_evaluator_skipped_exits_before_any_model_call(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An advisory-only config with no keys would spend the run, then fail."""
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "          structural:\n"
                "            - type: length\n"
                "              min_chars: 1\n"
                "              max_chars: 200",
                "          llm_judge:\n"
                "            - criterion_name: equivalence\n"
                "              criterion_prompt: which is better?\n"
                "              judge_model: gpt-4o-mini\n"
                "              blocking: false",
            ),
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        calls: list[str] = []

        async def spy_complete(self: ModelClient, **kwargs: Any) -> CompletionResult:
            calls.append(str(kwargs["model"]))
            raise AssertionError("no model call may happen before the key preflight")

        monkeypatch.setattr(ModelClient, "complete", spy_complete)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert "every configured evaluator would be skipped" in flat
        assert "OPENAI_API_KEY" in flat
        assert calls == []
        assert not (tmp_path / ".evalshift" / "runs").exists()

    def test_tool_arguments_forced_gate_names_the_entry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "              max_chars: 200",
                "              max_chars: 200\n"
                "          semantic:\n"
                "            embedding_model: openai/text-embedding-3-small\n"
                "            blocking: false\n"
                "          tool_arguments:\n"
                "            - name: args\n"
                "              default_strategy: semantic\n"
                "              blocking: true",
            ),
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert (
            "semantic is blocking because tool_arguments `args` uses the semantic strategy — "
            "export OPENAI_API_KEY or change that strategy."
        ) in flat
        assert "blocking: false" not in flat

    def test_another_suites_keyless_blocking_judge_does_not_fail_the_doctor_stage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The doctor stage defers to compare's suite-scoped key preflight.

        Suite ``b`` brings its own keyless blocking judge; ``--suite-name a``
        never calls it, so the run must not stop on ``b``'s missing key.
        """
        _scaffold(tmp_path)
        golden = (tmp_path / "golden.jsonl").read_text(encoding="utf-8")
        (tmp_path / "a.jsonl").write_text(golden, encoding="utf-8")
        (tmp_path / "b.jsonl").write_text(golden, encoding="utf-8")
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8")
            + "\n        suites:\n"
            + "          a:\n"
            + "            path: a.jsonl\n"
            + "          b:\n"
            + "            path: b.jsonl\n"
            + "            evaluators:\n"
            + "              llm_judge:\n"
            + "                - criterion_name: equivalence\n"
            + "                  criterion_prompt: which is better?\n"
            + "                  judge_model: gpt-4o-mini\n"
            + "                  blocking: true\n",
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["all", "--suite-name", "a", "--yes"])

        assert result.exit_code == 0, result.output
        assert "evaluator keys" not in result.output


class TestPerSuiteModels:
    """``compare --suite-name`` runs a suite on its own pair; ``--from`` / ``--to`` still win."""

    @staticmethod
    def _project(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, default_target: bool = True
    ) -> None:
        """Two wired suites over one file: ``swapped`` reverses the defaults pair, ``plain`` sets none."""
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        text = config_path.read_text(encoding="utf-8").rstrip()
        if not default_target:
            text = text.replace("          target_model: gemini-2.5-pro\n", "")
        config_path.write_text(
            text
            + "\n"
            + "        suites:\n"
            + "          swapped:\n            source: jsonl\n            path: golden.jsonl\n"
            + "            source_model: gemini-2.5-pro\n"
            + "            target_model: gemini-2.5-flash\n"
            + "          plain:\n            source: jsonl\n            path: golden.jsonl\n",
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

    @staticmethod
    def _pair(tmp_path: Path) -> tuple[str, str]:
        """The run's recorded pair, as bare ids (``state.json`` holds canonical ones)."""
        [state_path] = (tmp_path / ".evalshift" / "runs").glob("*/state.json")
        models = json.loads(state_path.read_text(encoding="utf-8"))["models"]
        return models["source"].rsplit("/", 1)[-1], models["target"].rsplit("/", 1)[-1]

    def test_a_named_suite_runs_on_its_own_pair(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)

        result = runner.invoke(app, ["compare", "--suite-name", "swapped", "--yes"])

        assert result.exit_code == 0, result.output
        assert self._pair(tmp_path) == ("gemini-2.5-pro", "gemini-2.5-flash")

    @pytest.mark.parametrize("command", ["run", "compare", "all"])
    def test_pairs_run_independently_without_editing_yaml(
        self, command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch, default_target=False)
        config = tmp_path / "evalshift.yaml"
        before = config.read_bytes()
        args = [
            command,
            "--yes",
            "--pair",
            "swapped=gemini-2.5-flash,gemini-2.5-pro",
            "--pair",
            "plain=gemini-2.5-pro,gemini-2.5-flash",
        ]
        if command != "run":
            args.append("--no-insights")
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert config.read_bytes() == before
        states = list((tmp_path / ".evalshift" / "runs").glob("*/state.json"))
        assert len(states) == 2
        expected = {
            "swapped": {"source": "gemini/gemini-2.5-flash", "target": "gemini/gemini-2.5-pro"},
            "plain": {"source": "gemini/gemini-2.5-pro", "target": "gemini/gemini-2.5-flash"},
        }
        for path in states:
            state = json.loads(path.read_bytes())
            models = expected.pop(state["suite_name"])
            assert state["models"] == models
            calls = [
                json.loads(row) for row in path.with_name("raw.jsonl").read_text().splitlines()
            ]
            assert {call["role"]: call["model_id"] for call in calls} == models
            if command != "run":
                html = path.with_name("report.html").read_text()
                assert f"suite {state['suite_name']}</span>" in html
                report = json.loads(path.with_name("report.json").read_bytes())
                assert report["suite_name"] == state["suite_name"]
                assert report["source_model"] == models["source"]
                assert report["target_model"] == models["target"]

    def test_unknown_pair_names_the_bad_suite_without_suggesting_conflicting_selectors(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)
        args = ["compare", "--pair", "typo=gemini-2.5-flash,gemini-2.5-pro"]
        monkeypatch.setattr("sys.argv", ["evalshift", *args])
        result = runner.invoke(app, args)
        assert result.exit_code != 0
        assert "typo" in result.output and "swapped" in result.output
        assert "--suite-name" not in result.output

    def test_pair_gate_failure_still_reports_later_suites(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)
        result = runner.invoke(
            app,
            [
                "compare",
                "--yes",
                "--no-insights",
                "--policy-gate",
                "--pair",
                "plain=gemini-2.5-flash,gemini-2.5-pro",
                "--pair",
                "swapped=gemini-2.5-pro,gemini-2.5-flash",
            ],
        )
        assert result.exit_code == 1
        assert result.output.count("policy gate failed") == 2
        assert len(list((tmp_path / ".evalshift" / "runs").glob("*/report.html"))) == 2

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--pair", "plain=gemini-2.5-pro,"], "SUITE=SOURCE,TARGET"),
            (["--pair", "swapped=a,b"], "duplicate"),
            (["--pair", "missing=a,b"], "missing"),
            (["--pair", "plain=gpt-4o,gpt-4o-mini"], "OPENAI_API_KEY"),
            (["--pair", "plain=a,b", "--resume"], "--resume"),
            (["--from", "a"], "--from"),
            (["--to", "b"], "--to"),
            (["--suite-name", "plain"], "--suite-name"),
            (["--suite", "golden.jsonl"], "--suite"),
        ],
    )
    def test_bad_pair_options_fail_before_the_first_run(
        self, extra: list[str], message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        result = runner.invoke(
            app, ["compare", "--yes", "--pair", "swapped=gemini-2.5-pro,gemini-2.5-flash", *extra]
        )
        assert result.exit_code != 0
        assert message in " ".join(result.output.split())
        assert not (tmp_path / ".evalshift" / "runs").exists()

    @pytest.mark.parametrize("command", ["run", "compare"])
    def test_repeated_single_options_do_not_silently_run_the_last_suite(
        self, command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)
        result = runner.invoke(
            app,
            [
                command,
                "--yes",
                "--suite-name",
                "plain",
                "--suite-name",
                "swapped",
            ],
        )
        assert result.exit_code != 0
        assert "--pair" in result.output
        assert not (tmp_path / ".evalshift" / "runs").exists()

    def test_a_named_suite_without_a_pair_runs_on_the_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)

        result = runner.invoke(app, ["compare", "--suite-name", "plain", "--yes"])

        assert result.exit_code == 0, result.output
        assert self._pair(tmp_path) == ("gemini-2.5-flash", "gemini-2.5-pro")

    def test_from_and_to_beat_the_suite_pair(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)

        result = runner.invoke(
            app,
            [
                "compare",
                "--suite-name",
                "swapped",
                "--from",
                "gemini-2.5-flash",
                "--to",
                "gemini-2.5-pro",
                "--yes",
            ],
        )

        assert result.exit_code == 0, result.output
        assert self._pair(tmp_path) == ("gemini-2.5-flash", "gemini-2.5-pro")

    def test_a_suite_can_supply_the_half_the_defaults_lack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch, default_target=False)

        result = runner.invoke(app, ["compare", "--suite-name", "swapped", "--yes"])

        assert result.exit_code == 0, result.output
        assert self._pair(tmp_path) == ("gemini-2.5-pro", "gemini-2.5-flash")

    def test_a_named_suite_with_no_model_anywhere_names_the_suite_keys(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch, default_target=False)

        result = runner.invoke(app, ["compare", "--suite-name", "plain", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert "missing model selection" in flat
        assert "under suites.plain or defaults" in flat

    def test_an_unknown_suite_name_is_not_offered_as_a_place_to_set_models(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch, default_target=False)

        result = runner.invoke(app, ["compare", "--suite-name", "tpyo", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert "suites.tpyo" not in flat
        assert "unknown --suite-name" in flat

    @pytest.mark.parametrize("command", ["run", "compare"])
    def test_multi_suite_without_default_pair_asks_which_suite_to_run(
        self, command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch, default_target=False)
        result = runner.invoke(app, [command, "--yes"])
        assert result.exit_code == 1
        assert "--suite-name swapped" in result.output
        assert "--suite-name plain" in result.output

    def test_a_bare_compare_uses_the_only_suites_models_and_evaluators(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").rstrip()
            + "\n"
            + "        suites:\n"
            + "          swapped:\n            source: jsonl\n            path: golden.jsonl\n"
            + "            source_model: gemini-2.5-pro\n"
            + "            target_model: gemini-2.5-flash\n"
            + "            evaluators:\n              structural:\n"
            + "                - {type: regex, pattern: 'polite'}\n",
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["compare", "--yes"])

        assert result.exit_code == 0, result.output
        assert self._pair(tmp_path) == ("gemini-2.5-pro", "gemini-2.5-flash")
        [state_path] = (tmp_path / ".evalshift" / "runs").glob("*/state.json")
        assert json.loads(state_path.read_text(encoding="utf-8"))["suite_name"] == "swapped"
        assert "suite swapped" in " ".join(result.output.split())
        scores = state_path.with_name("scores.jsonl").read_text().splitlines()
        assert {json.loads(row)["evaluator_name"] for row in scores} == {"structural.regex"}

    @pytest.mark.parametrize("command", ["run", "compare", "bundle", "push"])
    def test_conflicting_suite_selectors_are_rejected(
        self, command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._project(tmp_path, monkeypatch)
        args = ["r_missing"] if command in {"bundle", "push"} else ["--yes"]
        result = runner.invoke(
            app, [command, *args, "--suite-name", "swapped", "--suite", "golden.jsonl"]
        )
        assert result.exit_code != 0
        assert "--suite and --suite-name" in " ".join(result.output.split())
        assert not (tmp_path / ".evalshift" / "runs").exists()

    @pytest.mark.parametrize("command", ["run", "compare"])
    @pytest.mark.parametrize(
        "changes",
        [
            ["--suite-name", "plain", "--from", "gemini-2.5-pro"],
            ["--suite-name", "plain", "--to", "gemini-2.5-flash"],
            # Same JSONL and effective models, different suite identity.
            ["--suite-name", "swapped", "--from", "gemini-2.5-flash", "--to", "gemini-2.5-pro"],
        ],
    )
    def test_resume_rejects_changed_models_or_suite_before_dispatch(
        self, command: str, changes: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from evalshift_cli.runner.orchestrator import RunAborted

        self._project(tmp_path, monkeypatch)

        async def interrupt(**kwargs: Any) -> None:
            raise RunAborted("simulated interruption")

        with monkeypatch.context() as patch:
            patch.setattr("evalshift_cli.runner.orchestrator._process_work", interrupt)
            first = runner.invoke(app, [command, "--yes", "--suite-name", "plain"])
        assert "simulated interruption" in first.output
        [state] = (tmp_path / ".evalshift" / "runs").glob("*/state.json")
        before = state.read_bytes()
        result = runner.invoke(app, [command, "--resume", *changes])
        assert result.exit_code == 1
        assert "resume aborted" in result.output
        assert state.read_bytes() == before
        assert not state.with_name("raw.jsonl").exists()

    def test_resume_accepts_one_matching_pair_with_canonical_ids(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from evalshift_cli.runner.orchestrator import RunAborted

        self._project(tmp_path, monkeypatch)

        async def interrupt(**kwargs: Any) -> None:
            raise RunAborted("simulated interruption")

        with monkeypatch.context() as patch:
            patch.setattr("evalshift_cli.runner.orchestrator._process_work", interrupt)
            first = runner.invoke(app, ["run", "--pair", "plain=gemini-2.5-pro,gemini-2.5-flash"])
        assert "simulated interruption" in first.output
        [path] = (tmp_path / ".evalshift" / "runs").glob("*/state.json")
        result = runner.invoke(
            app,
            [
                "compare",
                "--resume",
                "--no-insights",
                "--pair",
                "plain=gemini/gemini-2.5-pro,gemini/gemini-2.5-flash",
            ],
        )
        assert result.exit_code == 0, result.output
        assert json.loads(path.read_bytes())["status"] == "completed"
        assert path.with_name("report.html").is_file()


class TestFamilySummarySkipped:
    def test_marks_a_skipped_semantic_and_an_all_skipped_judge(self) -> None:
        evaluators = EvaluatorsConfig.model_validate(
            {
                "semantic": {"embedding_model": "openai/text-embedding-3-small"},
                "llm_judge": [
                    {"criterion_name": "e", "criterion_prompt": "p", "judge_model": "gpt-4o-mini"}
                ],
            }
        )
        from evalshift_cli.evaluators.keys import evaluator_key_gaps

        gaps = evaluator_key_gaps(evaluators, {})
        assert _evaluator_family_summary(evaluators, gaps) == "semantic (no key) · judge (no key)"
        assert _evaluator_family_summary(evaluators) == "semantic · judge"


class TestCacheReplay:
    def test_a_replayed_compare_warns_above_the_verdict(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        first = runner.invoke(app, ["all", "--yes"])
        assert first.exit_code == 0, first.output
        assert "replayed" not in first.output

        result = runner.invoke(app, ["all", "--yes"])

        assert result.exit_code == 0, result.output
        flat = " ".join(result.output.split())
        assert "8 model calls were replayed from this project's response cache" in flat
        # Above the verdict block, which ends with the run id line.
        assert flat.index("replayed") < flat.index("no significant change")

    def test_no_cache_drops_the_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        runner.invoke(app, ["all", "--yes"])

        result = runner.invoke(app, ["all", "--yes", "--no-cache"])

        assert result.exit_code == 0, result.output
        assert "replayed" not in result.output
