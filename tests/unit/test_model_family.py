"""Tests for :mod:`evalshift_cli.models.family` — judge/arm model-family overlap."""

from __future__ import annotations

from evalshift_cli.config.models import EvalShiftConfig
from evalshift_cli.models.family import (
    JudgeFamilyOverlap,
    compared_judge_models,
    configured_judge_models,
    configured_judge_overlaps,
    describe_overlap,
    judge_family_overlaps,
    shared_judge_family,
)


class TestSharedJudgeFamily:
    def test_same_provider_as_target_names_the_target(self) -> None:
        roles = shared_judge_family(
            judge_model="gemini/gemini-3.1-flash-lite-preview",
            source_model="anthropic/claude-sonnet-4-5",
            target_model="gemini/gemini-2.5-pro",
        )
        assert roles == ["target"]

    def test_same_provider_as_both_arms_names_both_in_order(self) -> None:
        roles = shared_judge_family(
            judge_model="gemini-3.1-flash-lite-preview",
            source_model="gemini/gemini-2.5-flash",
            target_model="gemini/gemini-2.5-pro",
        )
        assert roles == ["source", "target"]

    def test_third_family_judge_shares_nothing(self) -> None:
        roles = shared_judge_family(
            judge_model="openai/gpt-4.1-mini",
            source_model="anthropic/claude-sonnet-4-5",
            target_model="gemini/gemini-2.5-pro",
        )
        assert roles == []

    def test_unknown_provider_never_matches(self) -> None:
        # ``other`` means "could not tell", and two unknowns are not the
        # same family just because neither was recognised.
        roles = shared_judge_family(
            judge_model="llama3.1:8b",
            source_model="mistral-large",
            target_model="llama3.1:70b",
        )
        assert roles == []

    def test_alias_and_canonical_id_resolve_to_one_provider(self) -> None:
        # A registry alias for the judge and a bare prefix-inferred id for
        # the target land on the same provider.
        roles = shared_judge_family(
            judge_model="claude-4.5-sonnet",
            source_model="gpt-4.1",
            target_model="claude-opus-4-1",
        )
        assert roles == ["target"]

    def test_deepseek_judge_on_a_deepseek_arm_is_one_family(self) -> None:
        roles = shared_judge_family(
            judge_model="deepseek-v4-pro",
            source_model="gpt-5.4-mini",
            target_model="deepseek-flash",
        )
        assert roles == ["target"]


class TestJudgeFamilyOverlaps:
    def test_dedupes_judges_and_keeps_first_seen_order(self) -> None:
        overlaps = judge_family_overlaps(
            judge_models=["gemini/g-a", "openai/gpt-4.1", "gemini/g-a", "gemini/g-b"],
            source_model="openai/gpt-4o",
            target_model="gemini/gemini-2.5-pro",
        )
        assert overlaps == [
            JudgeFamilyOverlap(judge_model="gemini/g-a", provider="google", roles=("target",)),
            JudgeFamilyOverlap(judge_model="openai/gpt-4.1", provider="openai", roles=("source",)),
            JudgeFamilyOverlap(judge_model="gemini/g-b", provider="google", roles=("target",)),
        ]

    def test_empty_when_no_judge_overlaps(self) -> None:
        assert (
            judge_family_overlaps(
                judge_models=["anthropic/claude-haiku-4-5"],
                source_model="openai/gpt-4o",
                target_model="gemini/gemini-2.5-pro",
            )
            == []
        )


class TestDescribeOverlap:
    def test_names_judge_roles_provider_and_the_bias(self) -> None:
        text = describe_overlap(
            JudgeFamilyOverlap(judge_model="gemini/g", provider="google", roles=("target",))
        )
        assert "gemini/g" in text
        assert "target" in text
        assert "google" in text
        assert "self-preference" in text

    def test_both_roles_are_joined(self) -> None:
        text = describe_overlap(
            JudgeFamilyOverlap(
                judge_model="gemini/g", provider="google", roles=("source", "target")
            )
        )
        assert "source and target" in text


class TestConfiguredJudgeModels:
    def test_collects_top_level_and_per_suite_judges_deduped(self) -> None:
        cfg = EvalShiftConfig.model_validate(
            {
                "prompts": [{"id": "p", "detection": "manual", "content": "hi"}],
                "evaluators": {
                    "llm_judge": [
                        {"criterion_name": "a", "criterion_prompt": "x", "judge_model": "j1"},
                        {"criterion_name": "b", "criterion_prompt": "y", "judge_model": "j1"},
                    ]
                },
                "suites": {
                    "s": {
                        "path": "s.jsonl",
                        "evaluators": {
                            "llm_judge": [
                                {
                                    "criterion_name": "c",
                                    "criterion_prompt": "z",
                                    "judge_model": "j2",
                                }
                            ]
                        },
                    }
                },
            }
        )
        assert configured_judge_models(cfg) == ["j1", "j2"]

    def test_empty_when_no_llm_judge_is_configured(self) -> None:
        cfg = EvalShiftConfig.model_validate(
            {"prompts": [{"id": "p", "detection": "manual", "content": "hi"}]}
        )
        assert configured_judge_models(cfg) == []


def _judge(model: str, name: str = "c") -> dict[str, str]:
    return {"criterion_name": name, "criterion_prompt": "which is better?", "judge_model": model}


def _project(
    *,
    defaults: dict[str, str] | None = None,
    judges: tuple[str, ...] = ("gemini/gemini-3.1-flash-lite-preview",),
    suites: dict[str, dict[str, object]] | None = None,
) -> EvalShiftConfig:
    return EvalShiftConfig.model_validate(
        {
            "prompts": [{"id": "p", "detection": "manual", "content": "hi"}],
            "defaults": defaults or {},
            "evaluators": {"llm_judge": [_judge(j, f"c{i}") for i, j in enumerate(judges)]},
            "suites": suites or {},
        }
    )


_ANTHROPIC_PAIR = {
    "source_model": "anthropic/claude-sonnet-4-5",
    "target_model": "anthropic/claude-haiku-4-5",
}
_GEMINI_PAIR: dict[str, object] = {
    "source_model": "gemini/gemini-2.5-flash",
    "target_model": "gemini/gemini-2.5-pro",
}


class TestConfiguredJudgeOverlaps:
    def test_the_top_level_pair_is_checked_as_before(self) -> None:
        cfg = _project(
            defaults={
                "source_model": "anthropic/claude-sonnet-4-5",
                "target_model": "gemini/gemini-2.5-pro",
            }
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.roles == ("target",)
        assert overlap.suites == ()

    def test_a_suite_on_the_judges_family_is_reported_for_that_suite(self) -> None:
        cfg = _project(
            defaults=_ANTHROPIC_PAIR,
            suites={"router": {"path": "r.jsonl", **_GEMINI_PAIR}},
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.suites == ("router",)
        assert overlap.roles == ("source", "target")
        assert describe_overlap(overlap).startswith("suite router: judge `gemini/")

    def test_a_suite_that_inherits_the_pair_is_not_reported_twice(self) -> None:
        cfg = _project(
            defaults={
                "source_model": "anthropic/claude-sonnet-4-5",
                "target_model": "gemini/gemini-2.5-pro",
            },
            suites={"support": {"path": "s.jsonl"}},
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.suites == ()

    def test_each_half_of_a_suite_pair_resolves_on_its_own(self) -> None:
        cfg = _project(
            defaults=_ANTHROPIC_PAIR,
            suites={"router": {"path": "r.jsonl", "target_model": "gemini/gemini-2.5-pro"}},
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert (overlap.suites, overlap.roles) == (("router",), ("target",))

    def test_a_suites_own_judge_is_checked_against_that_suites_pair(self) -> None:
        cfg = _project(
            defaults=_ANTHROPIC_PAIR,
            suites={
                "router": {
                    "path": "r.jsonl",
                    **_GEMINI_PAIR,
                    "evaluators": {"llm_judge": [_judge("openai/gpt-4.1-mini")]},
                }
            },
        )
        # The top-level Gemini judge never scores ``router``, whose own judge is a third family.
        assert configured_judge_overlaps(cfg) == []

    def test_no_overlap_anywhere_is_an_empty_list(self) -> None:
        cfg = _project(defaults=_ANTHROPIC_PAIR, suites={"support": {"path": "s.jsonl"}})
        assert configured_judge_overlaps(cfg) == []

    def test_nothing_comparable_is_none(self) -> None:
        assert configured_judge_overlaps(_project()) is None
        assert configured_judge_overlaps(_project(defaults=_ANTHROPIC_PAIR, judges=())) is None

    def test_a_suite_with_a_full_pair_is_comparable_without_defaults(self) -> None:
        cfg = _project(suites={"router": {"path": "r.jsonl", **_GEMINI_PAIR}})
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.suites == ("router",)

    def test_every_suite_that_shares_an_overlap_is_named(self) -> None:
        """One line, both suites: naming only the first would hide the second."""
        cfg = _project(
            defaults=_ANTHROPIC_PAIR,
            suites={
                "router": {"path": "r.jsonl", "source_model": "gemini/gemini-2.5-pro"},
                "triage": {"path": "t.jsonl", "source_model": "gemini/gemini-2.5-flash"},
            },
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.suites == ("router", "triage")
        assert overlap.roles == ("source",)
        assert describe_overlap(overlap).startswith("suites router, triage: judge `gemini/")

    def test_an_overlap_with_an_inherited_arm_is_not_pinned_on_a_suite(self) -> None:
        """The overlapping arm is ``defaults.source_model``; the suites only add a target."""
        cfg = _project(
            defaults={"source_model": "gemini/gemini-2.5-pro"},
            suites={
                "a": {"path": "a.jsonl", "target_model": "anthropic/claude-haiku-4-5"},
                "b": {"path": "b.jsonl", "target_model": "openai/gpt-4.1-mini"},
            },
        )
        [overlap] = configured_judge_overlaps(cfg) or []
        assert overlap.suites == ()
        assert overlap.roles == ("source",)
        assert describe_overlap(overlap).startswith("judge `gemini/")

    def test_a_suites_own_arm_is_named_even_beside_an_inherited_one(self) -> None:
        cfg = _project(
            defaults={
                "source_model": "gemini/gemini-2.5-flash",
                "target_model": "anthropic/claude-haiku-4-5",
            },
            suites={"router": {"path": "r.jsonl", "target_model": "gemini/gemini-2.5-pro"}},
        )
        top, own = configured_judge_overlaps(cfg) or []
        assert (top.suites, top.roles) == ((), ("source",))
        assert (own.suites, own.roles) == (("router",), ("source", "target"))


class TestComparedJudgeModels:
    def test_every_judge_is_compared_when_every_entry_has_a_pair(self) -> None:
        cfg = _project(
            defaults=_ANTHROPIC_PAIR,
            judges=("gemini/gemini-2.5-flash", "openai/gpt-4.1-mini"),
            suites={
                "router": {
                    "path": "r.jsonl",
                    "evaluators": {"llm_judge": [_judge("deepseek/deepseek-chat")]},
                }
            },
        )
        assert compared_judge_models(cfg) == [
            "gemini/gemini-2.5-flash",
            "openai/gpt-4.1-mini",
            "deepseek/deepseek-chat",
        ]
        assert compared_judge_models(cfg) == configured_judge_models(cfg)

    def test_a_judge_that_scores_only_an_incomplete_pair_is_not_counted(self) -> None:
        cfg = _project(
            defaults={"source_model": "anthropic/claude-sonnet-4-5"},
            suites={
                "a": {"path": "a.jsonl", "target_model": "anthropic/claude-haiku-4-5"},
                "b": {
                    "path": "b.jsonl",  # no target anywhere: nothing to compare its judge with
                    "evaluators": {"llm_judge": [_judge("anthropic/claude-opus-4-1")]},
                },
            },
        )
        assert compared_judge_models(cfg) == ["gemini/gemini-3.1-flash-lite-preview"]
