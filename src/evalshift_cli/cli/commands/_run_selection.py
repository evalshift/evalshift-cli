"""Shared suite and model selection for ``run`` and ``compare``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.console import Console
from rich.markup import escape

from evalshift_cli.cli.commands._suites import (
    SUITE_FILENAME,
    AmbiguousSuiteError,
    UnknownSuiteNameError,
    derive_suite_slug,
    missing_models_message,
    resolve_suite,
)
from evalshift_cli.cli.commands.evaluate import preflight_evaluator_keys
from evalshift_cli.config.loader import ConfigError, load_config
from evalshift_cli.config.models import EvalShiftConfig
from evalshift_cli.evaluators.keys import EvaluatorKeyGap
from evalshift_cli.models.registry import missing_api_keys, resolve_model
from evalshift_cli.suite.loader import SuiteError, load_jsonl
from evalshift_cli.suite.models import Suite

# Collect even single-use flags so Click cannot silently discard earlier selections.
SourceOption = Annotated[
    list[str] | None,
    typer.Option(
        "--from", "-f", help="Source model id or alias. Overrides suite and project defaults."
    ),
]
TargetOption = Annotated[
    list[str] | None,
    typer.Option(
        "--to", "-t", help="Target model id or alias. Overrides suite and project defaults."
    ),
]
SuitePathOption = Annotated[
    list[Path] | None,
    typer.Option(
        "--suite", "-s", dir_okay=False, help=f"Raw JSONL path (fallback: ./{SUITE_FILENAME})."
    ),
]
SuiteNameOption = Annotated[
    list[str] | None,
    typer.Option(
        "--suite-name", help="Named suite in evalshift.yaml. Automatic for a single suite."
    ),
]
PairOption = Annotated[
    list[str] | None,
    typer.Option(
        "--pair",
        metavar="SUITE=SOURCE,TARGET",
        help="Override both models for a named suite. Repeat for multiple suites.",
    ),
]

_T = TypeVar("_T")


def _single(values: list[_T] | None, flag: str) -> _T | None:
    if not values:
        return None
    if len(values) > 1:
        raise typer.BadParameter(
            f"Use {flag} once. For multiple suites, repeat --pair SUITE=SOURCE,TARGET."
        )
    return values[0]


def parse_pairs(values: list[str]) -> list[tuple[str, str, str]]:
    """Parse ordered (suite name, source, target) triples, one per named suite."""
    pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for value in values:
        name, _, models = value.partition("=")
        source, _, target = models.partition(",")
        name, source, target = name.strip(), source.strip(), target.strip()
        if not (name and source and target) or "=" in models or "," in target:
            raise typer.BadParameter(f"Expected --pair SUITE=SOURCE,TARGET, got {value!r}.")
        if name in seen:
            raise typer.BadParameter(f"duplicate --pair for suite {name!r}.")
        seen.add(name)
        pairs.append((name, source, target))
    return pairs


@dataclass(frozen=True, slots=True)
class RunSelection:
    """One validated run, including the suite identity needed by downstream stages."""

    name: str | None
    path: Path
    slug: str
    suite: Suite
    source: str
    target: str
    skipped_gaps: list[EvaluatorKeyGap]


def prepare_runs(
    *,
    console: Console,
    config_path: Path,
    suite_path: list[Path] | None,
    suite_name: list[str] | None,
    source: list[str] | None,
    target: list[str] | None,
    pairs: list[str] | None,
    resume: bool,
) -> tuple[EvalShiftConfig, list[RunSelection]]:
    """Validate all selections, JSONL files and API keys before the first paid run."""
    path = _single(suite_path, "--suite")
    requests: list[tuple[str | None, str | None, str | None]] = []
    if pairs:
        if path or suite_name or source or target:
            raise typer.BadParameter(
                "Use --pair alone, without --suite, --suite-name, --from or --to."
            )
        if resume and len(pairs) > 1:
            raise typer.BadParameter("--resume requires a single --pair.")
        requests.extend(parse_pairs(pairs))
    else:
        requests.append(
            (
                _single(suite_name, "--suite-name"),
                _single(source, "--from"),
                _single(target, "--to"),
            )
        )

    runs: list[RunSelection] = []
    try:
        cfg = load_config(config_path)
        for explicit_name, before, after in requests:
            if pairs and explicit_name not in cfg.suites:
                known = ", ".join(sorted(cfg.suites)) or "(none)"
                raise typer.BadParameter(
                    f"Unknown suite {explicit_name!r} in --pair. Known suites: {known}."
                )
            name, resolved = resolve_suite(
                suite_path=path, suite_name=explicit_name, cfg=cfg, config_path=config_path
            )
            models = cfg.models_for(name)
            src, dst = before or models.source, after or models.target
            if not src or not dst:
                console.print(missing_models_message(name))
                raise typer.Exit(code=1)

            suite = load_jsonl(resolved)
            missing = False
            for model in dict.fromkeys((src, dst)):
                keys = missing_api_keys(model, os.environ)
                if keys:
                    missing = True
                    console.print(
                        f"[red]✗[/red] missing API key for [bold]{escape(model)}[/bold] "
                        f"({resolve_model(model).provider}); export {' or '.join(keys)}."
                    )
            if missing:
                raise typer.Exit(code=1)
            skipped = preflight_evaluator_keys(console, cfg.evaluators_for(name), os.environ)
            runs.append(
                RunSelection(
                    name=name,
                    path=resolved,
                    # Keep path-derived run IDs for automatic selection.
                    slug=derive_suite_slug(suite_name=explicit_name, suite_path=resolved),
                    suite=suite,
                    source=src,
                    target=dst,
                    skipped_gaps=skipped,
                )
            )
    except (ConfigError, UnknownSuiteNameError, AmbiguousSuiteError, SuiteError) as exc:
        console.print(exc.format_rich())
        raise typer.Exit(code=1) from exc
    return cfg, runs
