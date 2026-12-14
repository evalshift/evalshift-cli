"""Tests for the ``evalshift run`` CLI command.

Higher-level than ``test_orchestrator.py``: we drive the actual Typer
command via :class:`CliRunner` and assert exit codes plus key bits of
the rendered output. The model client is monkeypatched so no real LLM
calls happen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evalshift_cli.cli.main import app
from evalshift_cli.models.client import CompletionResult, ModelClient

runner = CliRunner()


def _scaffold(tmp_path: Path, n_examples: int = 2) -> Path:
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
        """,
        encoding="utf-8",
    )
    rows = "\n".join(
        f'{{"id": "ex{i}", "inputs": {{"name": "User{i}"}}, "tools": []}}'
        for i in range(n_examples)
    )
    (tmp_path / "golden.jsonl").write_text(rows + "\n", encoding="utf-8")
    return tmp_path


def _set_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Satisfy the ``run`` precheck without hitting any real provider.

    Tests that drive ``evalshift run`` past model resolution need at
    least one acceptable env var set per provider used in the scaffold
    (Gemini-only by default). The values are sentinel strings — no
    network call is ever made because :func:`_patch_client` stubs the
    LLM hop.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")


def _patch_client(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_complete(self: ModelClient, **kwargs: Any) -> CompletionResult:
        return CompletionResult(
            text="ok",
            model_id=str(kwargs["model"]),
            input_tokens=5,
            output_tokens=2,
            cost_usd=0.0,
            latency_ms=10,
        )

    monkeypatch.setattr(ModelClient, "complete", fake_complete)
    _set_api_keys(monkeypatch)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestRunHappy:
    def test_run_completes_with_default_models(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 0, result.stdout
        assert "completed" in result.stdout.lower() or "calls:" in result.stdout
        # The run dir should exist under .evalshift/runs/.
        runs = list((tmp_path / ".evalshift" / "runs").iterdir())
        assert len(runs) == 1

    def test_from_to_flags_override_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(
            app,
            [
                "run",
                "--from",
                "gemini-2.5-pro",
                "--to",
                "gemini-2.5-flash",
                "--yes",
            ],
        )
        assert result.exit_code == 0, result.stdout

    def test_summary_includes_run_id(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        _patch_client(monkeypatch)
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert "r_" in result.stdout
        assert "evalshift run" in result.stdout


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestRunErrors:
    def test_missing_config_exits_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 1
        assert "Invalid config" in result.stdout

    def test_missing_suite_exits_one(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # Valid config, but no golden.jsonl in the cwd.
        (tmp_path / "evalshift.yaml").write_text(
            "prompts:\n  - {id: a, detection: manual, content: hi}\n"
            "defaults:\n  source_model: gemini-2.5-flash\n"
            "  target_model: gemini-2.5-pro\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 1
        assert "Invalid suite" in result.stdout

    def test_missing_models_exits_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Valid config + suite, but no defaults.source_model and no --from.
        (tmp_path / "evalshift.yaml").write_text(
            "prompts:\n  - {id: a, detection: manual, content: hi}\n",
            encoding="utf-8",
        )
        (tmp_path / "golden.jsonl").write_text(
            '{"id": "ex1", "inputs": {}, "tools": []}\n', encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 1
        assert "missing model selection" in result.stdout

    def test_incompatible_suite_exits_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Prompt requires `name`; suite provides only `tone`.
        (tmp_path / "evalshift.yaml").write_text(
            """
            version: 1
            prompts:
              - id: greet
                detection: manual
                content: "Hi {name}"
                variables: [name]
            defaults:
              source_model: gemini-2.5-flash
              target_model: gemini-2.5-pro
            """,
            encoding="utf-8",
        )
        (tmp_path / "golden.jsonl").write_text(
            '{"id": "ex1", "inputs": {"tone": "formal"}, "tools": []}\n', encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        _set_api_keys(monkeypatch)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 1
        assert "Suite incompatible" in result.stdout
        assert "name" in result.stdout


# ---------------------------------------------------------------------------
# CI behaviour: EVALSHIFT_NONINTERACTIVE
# ---------------------------------------------------------------------------


class TestRunNoninteractive:
    """`EVALSHIFT_NONINTERACTIVE=1` should imply `--yes` so CI never blocks
    on the cost prompt. We verify the flag propagation by stubbing
    ``run_orchestrator`` and capturing the kwargs it receives."""

    def test_env_var_implies_yes(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        monkeypatch.chdir(tmp_path)
        _set_api_keys(monkeypatch)
        monkeypatch.setenv("EVALSHIFT_NONINTERACTIVE", "1")

        captured: dict[str, Any] = {}

        async def fake_orchestrator(**kwargs: Any) -> Any:
            captured.update(kwargs)
            raise RuntimeError("stop here — we only care about kwargs")

        monkeypatch.setattr(
            "evalshift_cli.cli.commands.run.run_orchestrator",
            fake_orchestrator,
        )
        runner.invoke(app, ["run"])
        assert captured.get("yes") is True

    def test_no_env_no_yes_passes_yes_false(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        monkeypatch.chdir(tmp_path)
        _set_api_keys(monkeypatch)
        monkeypatch.delenv("EVALSHIFT_NONINTERACTIVE", raising=False)

        captured: dict[str, Any] = {}

        async def fake_orchestrator(**kwargs: Any) -> Any:
            captured.update(kwargs)
            raise RuntimeError("stop here")

        monkeypatch.setattr(
            "evalshift_cli.cli.commands.run.run_orchestrator",
            fake_orchestrator,
        )
        runner.invoke(app, ["run"])
        assert captured.get("yes") is False


# ---------------------------------------------------------------------------
# Per-suite models
# ---------------------------------------------------------------------------


class TestRunPerSuiteModels:
    """A named suite's own pair reaches the orchestrator; ``--from`` / ``--to`` still win."""

    _TWO = """
        version: 1
        prompts:
          - id: greet
            detection: manual
            content: "Hi {name}"
            variables: [name]
        defaults:
          source_model: gemini-2.5-flash
          target_model: gemini-2.5-pro
        suites:
          support:
            source: jsonl
            path: support.jsonl
          router:
            source: jsonl
            path: router.jsonl
            source_model: gpt-5.4-mini
            target_model: gpt-5.6-luna
    """

    def _invoke(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config: str, *args: str
    ) -> tuple[dict[str, Any], str]:
        (tmp_path / "evalshift.yaml").write_text(config, encoding="utf-8")
        row = '{"id": "ex1", "inputs": {"name": "Ada"}, "tools": []}\n'
        for name in ("support", "router"):
            (tmp_path / f"{name}.jsonl").write_text(row, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        _set_api_keys(monkeypatch)
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        captured: dict[str, Any] = {}

        async def fake_orchestrator(**kwargs: Any) -> Any:
            captured.update(kwargs)
            raise RuntimeError("stop here — we only care about kwargs")

        monkeypatch.setattr("evalshift_cli.cli.commands.run.run_orchestrator", fake_orchestrator)
        result = runner.invoke(app, ["run", "--yes", *args])
        return captured, " ".join(result.stdout.split())

    def test_a_suite_with_its_own_pair_runs_on_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        kwargs, _ = self._invoke(monkeypatch, tmp_path, self._TWO, "--suite-name", "router")
        assert (kwargs["source_model"], kwargs["target_model"]) == ("gpt-5.4-mini", "gpt-5.6-luna")

    def test_a_suite_without_a_pair_runs_on_the_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        kwargs, _ = self._invoke(monkeypatch, tmp_path, self._TWO, "--suite-name", "support")
        assert (kwargs["source_model"], kwargs["target_model"]) == (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        )

    def test_from_and_to_beat_the_suite_pair(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        kwargs, _ = self._invoke(
            monkeypatch,
            tmp_path,
            self._TWO,
            "--suite-name",
            "router",
            "--from",
            "gemini-2.5-pro",
            "--to",
            "gemini-2.5-flash",
        )
        assert (kwargs["source_model"], kwargs["target_model"]) == (
            "gemini-2.5-pro",
            "gemini-2.5-flash",
        )

    def test_a_bare_run_uses_the_only_suites_name_and_models(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        one = self._TWO.replace(
            "          support:\n            source: jsonl\n            path: support.jsonl\n", ""
        ).replace("          target_model: gemini-2.5-pro\n", "")
        kwargs, _ = self._invoke(monkeypatch, tmp_path, one)  # no --suite-name
        assert kwargs["suite_name"] == "router"
        assert (kwargs["source_model"], kwargs["target_model"]) == ("gpt-5.4-mini", "gpt-5.6-luna")

    def test_an_explicit_path_uses_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        kwargs, _ = self._invoke(monkeypatch, tmp_path, self._TWO, "--suite", "router.jsonl")
        assert kwargs["suite_name"] is None
        assert (kwargs["source_model"], kwargs["target_model"]) == (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        )

    def test_a_named_suite_with_no_model_anywhere_names_the_suite_keys(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        no_target = self._TWO.replace("          target_model: gemini-2.5-pro\n", "")
        kwargs, flat = self._invoke(monkeypatch, tmp_path, no_target, "--suite-name", "support")
        assert kwargs == {}
        assert "missing model selection" in flat
        assert "under suites.support or defaults" in flat

    def test_an_unknown_suite_name_is_not_offered_as_a_place_to_set_models(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A typo'd ``--suite-name`` must not be told to write keys under that typo."""
        no_target = self._TWO.replace("          target_model: gemini-2.5-pro\n", "")
        kwargs, flat = self._invoke(monkeypatch, tmp_path, no_target, "--suite-name", "tpyo")
        assert kwargs == {}
        assert "suites.tpyo" not in flat
        assert "unknown --suite-name" in flat


# ---------------------------------------------------------------------------
# API key precheck
# ---------------------------------------------------------------------------


class TestRunApiKeyPrecheck:
    """`evalshift run` should refuse to launch the orchestrator when the
    provider API keys for the requested models aren't set. This catches
    the common foot-gun of running the suite with no key exported and
    getting a wall of LiteLLM banner errors instead of one clean
    message."""

    def _clear_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in (
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "DEEPSEEK_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)

    def test_no_keys_exits_one_with_clear_message(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        monkeypatch.chdir(tmp_path)
        self._clear_keys(monkeypatch)

        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 1
        assert "missing API key" in result.stdout
        # The Gemini-only scaffold should mention at least one acceptable key.
        assert "GEMINI_API_KEY" in result.stdout or "GOOGLE_API_KEY" in result.stdout

    def test_either_google_env_var_satisfies_check(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        monkeypatch.chdir(tmp_path)
        self._clear_keys(monkeypatch)
        monkeypatch.setenv("GOOGLE_API_KEY", "x")  # legacy alias still accepted
        _patch_client(monkeypatch)
        # _patch_client also sets GEMINI_API_KEY; clear it so we know
        # GOOGLE_API_KEY alone is what carried us through.
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 0, result.stdout

    def test_deepseek_arm_without_key_is_caught_before_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        monkeypatch.chdir(tmp_path)
        self._clear_keys(monkeypatch)

        result = runner.invoke(
            app, ["run", "--from", "deepseek-flash", "--to", "deepseek-v4-pro", "--yes"]
        )
        assert result.exit_code == 1
        assert "missing API key" in result.stdout
        assert "DEEPSEEK_API_KEY" in result.stdout


# ---------------------------------------------------------------------------
# Evaluator key preflight
# ---------------------------------------------------------------------------


class TestEvaluatorKeyPreflight:
    def test_keyless_blocking_judge_exits_before_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "          concurrency: 4",
                "          concurrency: 4\n"
                "        evaluators:\n"
                "          llm_judge:\n"
                "            - criterion_name: equivalence\n"
                "              criterion_prompt: which is better?\n"
                "              judge_model: gpt-4o-mini",
            ),
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["run", "--yes"])

        assert result.exit_code == 1
        assert "OPENAI_API_KEY" in result.stdout
        assert not (tmp_path / ".evalshift" / "runs").exists()

    def test_every_evaluator_skipped_exits_before_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        config_path = tmp_path / "evalshift.yaml"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                "          concurrency: 4",
                "          concurrency: 4\n"
                "        evaluators:\n"
                "          llm_judge:\n"
                "            - criterion_name: equivalence\n"
                "              criterion_prompt: which is better?\n"
                "              judge_model: gpt-4o-mini\n"
                "              blocking: false",
            ),
            encoding="utf-8",
        )
        _patch_client(monkeypatch)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(app, ["run", "--yes"])

        assert result.exit_code == 1
        flat = " ".join(result.stdout.split())
        assert "every configured evaluator would be skipped" in flat
        assert "OPENAI_API_KEY" in flat
        assert not (tmp_path / ".evalshift" / "runs").exists()


# ---------------------------------------------------------------------------
# Response cache: replay notice and --no-cache
# ---------------------------------------------------------------------------


class _CountingClient:
    """Fake ``ModelClient.complete`` that counts live calls and answers ``text``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        self.text = "ok"

        async def fake_complete(_client: ModelClient, **kwargs: Any) -> CompletionResult:
            self.calls += 1
            return CompletionResult(
                text=self.text,
                model_id=str(kwargs["model"]),
                input_tokens=5,
                output_tokens=2,
                cost_usd=0.0,
                latency_ms=10,
            )

        monkeypatch.setattr(ModelClient, "complete", fake_complete)
        _set_api_keys(monkeypatch)


def _flat(output: str) -> str:
    return " ".join(output.split())


class TestCacheReplay:
    def test_a_fully_live_run_has_no_notice(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _CountingClient(monkeypatch)
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", "--yes"])
        assert result.exit_code == 0, result.stdout
        assert "replayed" not in result.stdout

    def test_a_replayed_run_says_so_and_names_the_way_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        _CountingClient(monkeypatch)
        monkeypatch.chdir(tmp_path)
        runner.invoke(app, ["run", "--yes"])

        result = runner.invoke(app, ["run", "--yes"])

        assert result.exit_code == 0, result.stdout
        flat = _flat(result.stdout)
        # 2 examples x {source, target}, all served from the first run.
        assert "4 model calls were replayed from this project's response cache" in flat
        assert "2 on the target" in flat
        assert "--no-cache" in flat

    def test_no_cache_sends_every_call_live(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _scaffold(tmp_path)
        client = _CountingClient(monkeypatch)
        monkeypatch.chdir(tmp_path)
        runner.invoke(app, ["run", "--yes"])
        assert client.calls == 4

        result = runner.invoke(app, ["run", "--yes", "--no-cache"])

        assert result.exit_code == 0, result.stdout
        assert client.calls == 8
        assert "replayed" not in result.stdout

    def test_the_next_cached_run_replays_the_fresh_answers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # --no-cache still writes, so the stale answers it bypassed do not
        # come back on the next ordinary run.
        _scaffold(tmp_path)
        client = _CountingClient(monkeypatch)
        monkeypatch.chdir(tmp_path)
        runner.invoke(app, ["run", "--yes"])
        client.text = "fresh"
        runner.invoke(app, ["run", "--yes", "--no-cache"])
        before = set((tmp_path / ".evalshift" / "runs").iterdir())

        result = runner.invoke(app, ["run", "--yes"])

        assert result.exit_code == 0, result.stdout
        assert client.calls == 8
        [latest] = set((tmp_path / ".evalshift" / "runs").iterdir()) - before
        rows = [
            json.loads(line)
            for line in (latest / "raw.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {row["text"] for row in rows} == {"fresh"}
        assert all(row["cached"] for row in rows)
