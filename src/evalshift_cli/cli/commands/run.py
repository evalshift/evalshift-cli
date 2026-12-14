"""Implementation of ``evalshift run`` — the headline command.

Loads config + suite, dispatches to the async orchestrator, and prints
a human-friendly summary on completion. Friendly errors via Rich for
every failure mode the orchestrator can raise.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from evalshift_cli.cli.commands._run_selection import (
    PairOption,
    SourceOption,
    SuiteNameOption,
    SuitePathOption,
    TargetOption,
    prepare_runs,
)
from evalshift_cli.cli.commands._suites import UnknownSuiteNameError as UnknownSuiteNameError
from evalshift_cli.cli.commands._suites import resolve_suite_path
from evalshift_cli.cli.commands.doctor import CONFIG_FILENAME
from evalshift_cli.evaluators.tool_loader import ToolLoaderError
from evalshift_cli.models.registry import UnknownModelError
from evalshift_cli.parsers.base import PromptParseError
from evalshift_cli.runner.checkpoint import CheckpointError
from evalshift_cli.runner.orchestrator import (
    RunAborted,
    RunResult,
    run_orchestrator,
)
from evalshift_cli.utils.templating import SuiteCompatibilityError

# Back-compat alias: the resolver now lives in ``_suites``. Some callers/tests
# still import ``_resolve_suite_path`` from this module.
_resolve_suite_path = resolve_suite_path


def run(
    source: SourceOption = None,
    target: TargetOption = None,
    config_path: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help=f"Path to evalshift.yaml (default: ./{CONFIG_FILENAME}).",
            file_okay=True,
            dir_okay=False,
        ),
    ] = Path(CONFIG_FILENAME),
    suite_path: SuitePathOption = None,
    suite_name: SuiteNameOption = None,
    pairs: PairOption = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume",
            help="Continue the most recent in-progress run.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help=(
                "Skip the cost-confirmation prompt. Also set automatically "
                "when EVALSHIFT_NONINTERACTIVE is set in the environment."
            ),
        ),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help=(
                "Send every model call live instead of replaying cached responses. "
                "The fresh responses replace the cached ones."
            ),
        ),
    ] = False,
) -> None:
    """Run paired evaluation on two models against your golden suite."""
    console = Console()

    if not yes and os.environ.get("EVALSHIFT_NONINTERACTIVE", "").strip():
        yes = True

    cfg, selections = prepare_runs(
        console=console,
        config_path=config_path,
        suite_path=suite_path,
        suite_name=suite_name,
        source=source,
        target=target,
        pairs=pairs,
        resume=resume,
    )
    for selection in selections:
        if pairs:
            console.print(
                f"{selection.name}: {selection.source} → {selection.target}", markup=False
            )
        try:
            result = asyncio.run(
                run_orchestrator(
                    config=cfg,
                    config_path=config_path,
                    suite=selection.suite,
                    suite_path=selection.path,
                    source_model=selection.source,
                    target_model=selection.target,
                    resume=resume,
                    yes=yes,
                    run_slug=selection.slug,
                    suite_name=selection.name,
                    console=console,
                    no_cache=no_cache,
                ),
            )
        except (PromptParseError, SuiteCompatibilityError, ToolLoaderError) as exc:
            console.print(exc.format_rich())
            raise typer.Exit(code=1) from exc
        except CheckpointError as exc:
            console.print(f"[red]✗[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        except RunAborted as exc:
            console.print(f"[yellow]⚠[/yellow] aborted: {exc}")
            raise typer.Exit(code=1) from exc
        except UnknownModelError as exc:
            # Should be unreachable now that resolve_model is permissive, but
            # keep this as a defensive net so any future strict-path leak
            # surfaces as a friendly error instead of a traceback.
            console.print(f"[red]✗[/red] {exc}")
            raise typer.Exit(code=1) from exc

        _print_summary(console, result)
        notice = cache_replay_notice(result)
        if notice is not None:
            console.print(notice)


def cache_replay_notice(result: RunResult) -> str | None:
    """The warning for a run that served calls from the response cache.

    A replayed call never reached the model, so a model that changed behind
    the same name (another server, a server-side system prompt, re-pulled
    weights) cannot show up in it. ``None`` when every call went out live.
    """
    if result.cached_calls == 0:
        return None
    calls = "call was" if result.cached_calls == 1 else "calls were"
    return (
        f"[yellow]⚠[/yellow] {result.cached_calls} model {calls} replayed from this "
        f"project's response cache ({result.cached_target_calls} on the target) "
        "instead of being sent. A model that changed behind the same name will not "
        "show up in them; re-run with [bold]--no-cache[/bold] to send every call live."
    )


def _print_summary(console: Console, result: RunResult) -> None:
    body = (
        f"[bold]{result.run_id}[/bold]\n\n"
        f"[dim]calls:[/dim]   "
        f"[green]{result.completed_calls}[/green]/{result.total_calls} completed  "
        f"({result.cached_calls} cached, "
        f"{result.live_calls} live, "
        f"[red]{result.failed_calls} failed[/red])\n"
        f"[dim]cost:[/dim]    ${result.total_cost_usd:.4f}\n"
        f"[dim]outputs:[/dim] {result.run_dir / 'raw.jsonl'}\n\n"
        f"[bold]Next:[/bold] [cyan]evalshift evaluate {result.run_id}[/cyan]"
    )
    console.print(
        Panel(
            body,
            border_style="green",
            title="evalshift run",
            title_align="left",
        ),
    )


__all__ = ["cache_replay_notice", "run"]
