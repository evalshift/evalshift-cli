"""Tests for the model pair syntax shared by run and compare."""

from __future__ import annotations

import pytest
import typer

from evalshift_cli.cli.commands._run_selection import parse_pairs


def test_pairs_preserve_order_and_provider_prefixes() -> None:
    assert parse_pairs(["z = openai/gpt-4o , gemini/gemini-2.5-pro", "a=old,new"]) == [
        ("z", "openai/gpt-4o", "gemini/gemini-2.5-pro"),
        ("a", "old", "new"),
    ]


@pytest.mark.parametrize("value", ["", "a", "=x,y", "a=x", "a= ,y", "a=x,", "a=x,y,z", "a==x,y"])
def test_invalid_pairs_are_rejected(value: str) -> None:
    with pytest.raises(typer.BadParameter, match="SUITE=SOURCE,TARGET"):
        parse_pairs([value])
