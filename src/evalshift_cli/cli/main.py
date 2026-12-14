"""Top-level Typer application.

This module is intentionally thin: it constructs the ``app`` object used as the
console-script entry point and registers each subcommand. Subcommand logic
lives in :mod:`evalshift_cli.cli.commands`.
"""

from __future__ import annotations

from typing import Annotated

import typer

from evalshift_cli import __version__
from evalshift_cli.cli.commands.analyze import analyze_command as _analyze
from evalshift_cli.cli.commands.bundle import bundle as _bundle
from evalshift_cli.cli.commands.cache import cache_app
from evalshift_cli.cli.commands.capture import capture_app
from evalshift_cli.cli.commands.compare import LEGACY_COMMAND_NAME
from evalshift_cli.cli.commands.compare import compare_command as _compare
from evalshift_cli.cli.commands.diff import diff_app
from evalshift_cli.cli.commands.doctor import doctor as _doctor
from evalshift_cli.cli.commands.evaluate import evaluate as _evaluate
from evalshift_cli.cli.commands.init import init as _init
from evalshift_cli.cli.commands.inspect import inspect as _inspect
from evalshift_cli.cli.commands.login import login as _login
from evalshift_cli.cli.commands.logout import logout as _logout
from evalshift_cli.cli.commands.push import push as _push
from evalshift_cli.cli.commands.replay import replay_app
from evalshift_cli.cli.commands.report import report as _report
from evalshift_cli.cli.commands.run import run as _run
from evalshift_cli.cli.commands.runs import runs_app
from evalshift_cli.cli.commands.test_call import test_call as _test_call
from evalshift_cli.cli.commands.traces import traces_app
from evalshift_cli.cli.commands.validate import validate as _validate
from evalshift_cli.cli.commands.whoami import whoami as _whoami

app = typer.Typer(
    name="evalshift",
    help=(
        "LLM migration and regression testing for AI agents — run your prompts "
        "on two models and find out what regressed."
    ),
    epilog=(
        "Pipeline: init -> doctor -> run -> evaluate -> analyze -> report. "
        "'evalshift compare' runs it end to end per selected suite. 'run'/'compare' "
        "call real models and cost money — pass '--yes' to skip the "
        "cost-confirmation prompt. "
        "Full agent guide: EVALSHIFT.md (written by 'evalshift init')."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    """Print the package version and exit."""
    if value:
        typer.echo(f"evalshift {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the EvalShift version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """EvalShift: safer LLM model migrations via paired evaluation."""


app.command(name="doctor")(_doctor)
app.command(name="init")(_init)
app.command(name="run")(_run)
app.command(name="evaluate")(_evaluate)
app.command(name="analyze")(_analyze)
app.command(name="report")(_report)
app.command(name="login")(_login)
app.command(name="logout")(_logout)
app.command(name="whoami")(_whoami)
app.command(name="bundle")(_bundle)
app.command(name="push")(_push)
app.command(name="compare")(_compare)
# The former name. Hidden from help but permanently supported: scaffolded
# EVALSHIFT.md files in user repos still tell agents to run it.
app.command(name=LEGACY_COMMAND_NAME, hidden=True)(_compare)
app.add_typer(cache_app, name="cache")
app.add_typer(capture_app, name="capture")
app.add_typer(runs_app, name="runs")
app.command(name="inspect")(_inspect)
app.add_typer(diff_app, name="diff")
app.add_typer(replay_app, name="replay")
app.add_typer(traces_app, name="traces")
# `validate` and `test-call` are dev/debug commands hidden from the
# top-level help. They'll be removed (or relocated under a hidden
# --debug group) in Phase 8.4.
app.command(name="validate", hidden=True)(_validate)
app.command(name="test-call", hidden=True)(_test_call)


if __name__ == "__main__":
    app()
