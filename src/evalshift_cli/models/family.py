"""Model-family overlap between an LLM judge and the models it grades.

An LLM-as-judge prefers output that reads like its own — the *self-preference*
bias — so a judge from the same provider as one arm tilts every ``llm_judge``
verdict toward that arm. Nothing in the code can remove that; the honest
thing is to say so wherever the configuration is checked (``doctor``,
``validate``) and wherever the verdicts are read (the report). This module
is the one place the check is defined so those three say the same thing.

"Family" is the registry's :data:`~evalshift_cli.models.registry.Provider`
of the resolved model. Provider ``"other"`` — the resolver could not tell —
never matches anything, including another ``"other"``: two models nobody
recognised are not one family just because neither was recognised.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from evalshift_cli.config.models import (
    DEFAULT_SOURCE_MODEL_KEY,
    DEFAULT_TARGET_MODEL_KEY,
    EvalShiftConfig,
    SuiteModels,
)
from evalshift_cli.models.registry import Provider, resolve_model

_ROLES: tuple[str, ...] = ("source", "target")


@dataclass(frozen=True, slots=True)
class JudgeFamilyOverlap:
    """One judge model that shares a provider with a compared model.

    Attributes:
        judge_model: The judge exactly as configured (alias or canonical id).
        provider: The shared provider, from the registry's taxonomy.
        roles: Which arms share it — ``("source",)``, ``("target",)`` or
            ``("source", "target")``, always in that order.
        suites: The suites the overlap is specific to: every ``suites:``
            entry for which one of the overlapping arms is that entry's own
            ``source_model`` / ``target_model``. Empty when an overlapping
            arm comes from ``defaults`` (the overlap is project-wide), and
            for an overlap computed from a run's own models (the report).
    """

    judge_model: str
    provider: Provider
    roles: tuple[str, ...]
    suites: tuple[str, ...] = ()


def shared_judge_family(
    *,
    judge_model: str,
    source_model: str,
    target_model: str,
) -> list[str]:
    """Return the roles whose model shares a provider with ``judge_model``.

    Every id goes through :func:`~evalshift_cli.models.registry.resolve_model`,
    so a registry alias and a bare prefix-inferred id compare on the provider
    they resolve to, not on their spelling.

    Args:
        judge_model: The judge, as configured.
        source_model: The source arm, as configured or as ``--from``.
        target_model: The target arm, as configured or as ``--to``.

    Returns:
        ``["source"]``, ``["target"]``, ``["source", "target"]`` or ``[]``.
        Provider ``"other"`` never matches.
    """
    judge_provider = resolve_model(judge_model).provider
    if judge_provider == "other":
        return []
    arms = {"source": source_model, "target": target_model}
    return [role for role in _ROLES if resolve_model(arms[role]).provider == judge_provider]


def judge_family_overlaps(
    *,
    judge_models: Iterable[str],
    source_model: str,
    target_model: str,
) -> list[JudgeFamilyOverlap]:
    """Overlaps for every distinct judge in ``judge_models``, first-seen order.

    A judge configured under several criteria is reported once.
    """
    out: list[JudgeFamilyOverlap] = []
    seen: set[str] = set()
    for judge in judge_models:
        if judge in seen:
            continue
        seen.add(judge)
        roles = shared_judge_family(
            judge_model=judge,
            source_model=source_model,
            target_model=target_model,
        )
        if roles:
            out.append(
                JudgeFamilyOverlap(
                    judge_model=judge,
                    provider=resolve_model(judge).provider,
                    roles=tuple(roles),
                ),
            )
    return out


def configured_judge_models(cfg: EvalShiftConfig) -> list[str]:
    """Every ``llm_judge[*].judge_model`` the config can score with, deduped.

    Covers the top-level ``evaluators:`` block and each ``suites:`` entry's
    override, resolved through
    :meth:`~evalshift_cli.config.models.EvalShiftConfig.evaluators_for` so a
    suite that replaces the judge family is read the same way scoring reads
    it. ``defaults.judge_model`` is *not* included: it seeds only the
    run-narrative model (``insights_model``), never a pairwise verdict.
    """
    out: list[str] = []
    for suite_name in (None, *cfg.suites):
        for judge in cfg.evaluators_for(suite_name).llm_judge:
            if judge.judge_model not in out:
                out.append(judge.judge_model)
    return out


def _compared_entries(
    cfg: EvalShiftConfig,
) -> Iterator[tuple[str | None, SuiteModels, str, str, list[str]]]:
    """Each entry whose judges can be compared with a pair: the top level, then each suite.

    Yields ``(suite_name, models, source, target, judges)`` for every entry that
    has both a complete pair and at least one ``llm_judge`` evaluator, resolved
    the way a run resolves them (``models_for`` / ``evaluators_for``).
    """
    for suite_name in (None, *cfg.suites):
        models = cfg.models_for(suite_name)
        judges = [judge.judge_model for judge in cfg.evaluators_for(suite_name).llm_judge]
        if models.source is None or models.target is None or not judges:
            continue
        yield suite_name, models, models.source, models.target, judges


def compared_judge_models(cfg: EvalShiftConfig) -> list[str]:
    """The distinct judges :func:`configured_judge_overlaps` actually compared.

    A judge that scores only an entry with no complete pair is left out: nothing
    was checked about it, so it must not be counted as "from a third family".

    Args:
        cfg: The loaded configuration.

    Returns:
        Judge model ids, first-seen order. Equal to
        :func:`configured_judge_models` when every entry has a complete pair.
    """
    out: list[str] = []
    for _, _, _, _, judges in _compared_entries(cfg):
        for judge in judges:
            if judge not in out:
                out.append(judge)
    return out


def configured_judge_overlaps(cfg: EvalShiftConfig) -> list[JudgeFamilyOverlap] | None:
    """Every judge/arm family overlap the config can produce, across its suites.

    Walks the top level and then each ``suites:`` entry, pairing the judges
    that score it (:meth:`~evalshift_cli.config.models.EvalShiftConfig.evaluators_for`)
    with the pair it is compared on
    (:meth:`~evalshift_cli.config.models.EvalShiftConfig.models_for`) — so a
    suite on its own models is checked against those, not the project-wide
    pair, and a judge a suite replaced is not held against that suite.

    One overlap is returned per judge and set of overlapping arms. Where it
    holds for an arm that comes from ``defaults`` it is project-wide and names
    no suite, however many suites inherit that arm. Otherwise it names *every*
    suite whose own ``source_model`` / ``target_model`` is an overlapping arm,
    so fixing the first suite listed is not what reveals the second.

    Args:
        cfg: The loaded configuration.

    Returns:
        The overlaps, first-seen order; ``[]`` when judges and a complete pair
        exist and none overlaps; ``None`` when nothing is comparable — no
        entry has both a complete pair and an ``llm_judge`` evaluator.
    """
    found: dict[tuple[str, tuple[str, ...]], JudgeFamilyOverlap] = {}
    scopes: dict[tuple[str, tuple[str, ...]], list[str | None]] = {}
    comparable = False
    for suite_name, models, source, target, judges in _compared_entries(cfg):
        comparable = True
        own_arm = {
            "source": models.source_key != DEFAULT_SOURCE_MODEL_KEY,
            "target": models.target_key != DEFAULT_TARGET_MODEL_KEY,
        }
        for overlap in judge_family_overlaps(
            judge_models=judges, source_model=source, target_model=target
        ):
            key = (overlap.judge_model, overlap.roles)
            found.setdefault(key, overlap)
            # Specific to the suite only when the arm that overlaps is the suite's own.
            specific = suite_name is not None and any(own_arm[role] for role in overlap.roles)
            scopes.setdefault(key, []).append(suite_name if specific else None)
    if not comparable:
        return None
    out: list[JudgeFamilyOverlap] = []
    for key, overlap in found.items():
        names = scopes[key]
        if None in names:
            out.append(overlap)
        else:
            out.append(replace(overlap, suites=tuple(name for name in names if name is not None)))
    return out


def describe_overlap(overlap: JudgeFamilyOverlap) -> str:
    """The one sentence ``doctor``, ``validate`` and the report all print.

    An overlap specific to some suites' own pairs is prefixed with their names.
    """
    roles = " and ".join(overlap.roles)
    where = ""
    if overlap.suites:
        where = f"suite{'s' if len(overlap.suites) > 1 else ''} {', '.join(overlap.suites)}: "
    return (
        f"{where}judge `{overlap.judge_model}` shares a model family ({overlap.provider}) with the "
        f"{roles} model — LLM judges tend to prefer their own relatives' output "
        f"(self-preference bias), so llm_judge verdicts may lean toward that arm; prefer a "
        f"judge from a third family."
    )


__all__ = [
    "JudgeFamilyOverlap",
    "compared_judge_models",
    "configured_judge_models",
    "configured_judge_overlaps",
    "describe_overlap",
    "judge_family_overlaps",
    "shared_judge_family",
]
