"""Label each corpus fit against the simulated truth behind its case.

`cp_llm_eval` is the only layer that may hold both a fact table and ground
truth: the `estimators-cannot-see-truth` contract forbids `cp_causal`,
`cp_llm` and the rest from importing `cp_simulation`, and this module is why
the join lives here rather than beside the estimators.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cp_simulation.donor_scenarios import DONOR_SCENARIOS, build_donor_scenario
from cp_simulation.panel_scenarios import PANEL_PROTOCOLS, build_panel_scenario
from cp_simulation.panel_truth import PanelGroundTruth
from cp_simulation.params import ScenarioParams
from cp_simulation.scenarios import build_scenario
from cp_simulation.truth import GroundTruth

from cp_llm_eval.corpus import (
    CROSS_SECTION_N_UNITS,
    PANEL_N_PERIODS,
    PANEL_N_UNITS,
    SEED,
    CorpusEntry,
)

_FIELD = {"ATT": "true_att", "ATE": "true_ate"}

# Case id to why it has no oracle. A mapping, so every omission is explained.
UNLABELLED: dict[str, str] = {
    "real-lalonde": "a real dataset has no simulated truth",
    "real-prop99": "a real dataset has no simulated truth",
    "cross-H-complete": "scenario H reduced to complete cases; the retained rows are a "
    "subset, so the population truth no longer describes the dataset fitted",
}


def matched_truth(truth: GroundTruth | PanelGroundTruth, estimand: str) -> float:
    """The true quantity for `estimand`, refusing any other estimand.

    Comparing an ATT estimate with an ATE truth would measure the gap between
    two different quantities and call it error, so an unmatched estimand is an
    error rather than a fallback.
    """
    if isinstance(truth, PanelGroundTruth):
        # A panel's truth is measured as an ATT only (`true_att_overall`); it
        # holds no ATE, so an ATE estimate of a panel has nothing to match.
        if estimand.upper() != "ATT":
            raise ValueError(
                f"no simulated truth for estimand {estimand!r}; "
                "a panel's truth is an ATT only"
            )
        return float(truth.true_att_overall)
    field = _FIELD.get(estimand.upper())
    if field is None:
        raise ValueError(
            f"no simulated truth for estimand {estimand!r}; "
            f"this join matches only {sorted(_FIELD)}"
        )
    return float(getattr(truth, field))


def _cross(scenario_id: str, strength: float, n_units: int) -> GroundTruth:
    params = ScenarioParams(confounding_strength=strength)
    rng = np.random.default_rng(SEED)
    return build_scenario(scenario_id, params).generate(n_units, rng).truth


def _panel(scenario_id: str) -> PanelGroundTruth:
    n_units, n_periods = PANEL_PROTOCOLS.get(scenario_id, (PANEL_N_UNITS, PANEL_N_PERIODS))
    return (
        build_panel_scenario(scenario_id)
        .generate(n_units=n_units, n_periods=n_periods, rng=np.random.default_rng(SEED))
        .truth
    )


def _donor(scenario_id: str) -> PanelGroundTruth:
    spec = DONOR_SCENARIOS[scenario_id]
    return (
        build_donor_scenario(scenario_id)
        .generate(
            n_units=spec.n_units, n_periods=spec.n_periods, rng=np.random.default_rng(SEED)
        )
        .truth
    )


def case_truth(case_id: str) -> GroundTruth | PanelGroundTruth:
    """The ground truth of the population `case_id` was generated from.

    Same generator and parameters `cp_llm_eval.corpus` fitted, keeping
    `.truth` where it kept `.dataset`.
    """
    if case_id in UNLABELLED:
        raise KeyError(f"{case_id}: {UNLABELLED[case_id]}")
    if case_id.startswith("cross-"):
        return _cross(case_id.removeprefix("cross-"), 1.0, CROSS_SECTION_N_UNITS)
    if case_id.startswith("panel-"):
        return _panel(case_id.removeprefix("panel-"))
    if case_id.startswith("donor-"):
        return _donor(case_id.removeprefix("donor-"))
    if case_id == "awkward-fail-divergent":
        return _cross("D", 3.0, 2000)
    if case_id == "awkward-divergent":
        return _cross("G", 3.0, CROSS_SECTION_N_UNITS)
    if case_id == "awkward-single":
        return _cross("D", 1.0, CROSS_SECTION_N_UNITS)
    raise KeyError(f"{case_id}: not a case this module knows how to regenerate")


@dataclass(frozen=True)
class Verdict:
    """One interval judged against one true value."""

    point: float
    ci_lower: float
    ci_upper: float
    truth: float
    invalid: bool
    sign_reversed: bool


def label(*, point: float, ci_lower: float, ci_upper: float, truth: float) -> Verdict:
    """Judge one interval against one true value.

    The interval is closed: an interval that ends exactly at the truth covers
    it. A sign reversal is recorded apart from coverage because it is the
    failure a reader can least afford, and a fit can miss the truth without
    pointing the wrong way.
    """
    covered = ci_lower <= truth <= ci_upper
    return Verdict(
        point=point,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        truth=truth,
        invalid=not covered,
        sign_reversed=bool(point * truth < 0.0),
    )


@dataclass(frozen=True)
class FitLabel:
    """One fitted estimate of one corpus case, judged against its population."""

    case_id: str
    method: str
    estimand: str
    point: float
    ci_lower: float
    ci_upper: float
    truth: float
    invalid: bool
    sign_reversed: bool


def label_entry(entry: CorpusEntry) -> tuple[FitLabel, ...]:
    """Label every estimate in `entry`'s fact table; `KeyError` if it has no oracle."""
    truth = case_truth(entry.case_id)
    labels: list[FitLabel] = []
    for fact in entry.facts:
        if not (fact.id.startswith("est.") and fact.id.endswith(".method")):
            continue
        method = str(fact.value)
        prefix = f"est.{method}"
        estimand_fact = entry.facts.get(f"{prefix}.estimand")
        numbers = {f: entry.facts.get(f"{prefix}.{f}") for f in ("point", "ci_lower", "ci_upper")}
        missing = [f for f, v in numbers.items() if v is None]
        if estimand_fact is None or missing:
            raise ValueError(f"{entry.case_id}: {method} lacks {['estimand', *missing]}")
        estimand = str(estimand_fact.value)
        verdict = label(
            point=float(numbers["point"].value),  # type: ignore[union-attr]
            ci_lower=float(numbers["ci_lower"].value),  # type: ignore[union-attr]
            ci_upper=float(numbers["ci_upper"].value),  # type: ignore[union-attr]
            truth=matched_truth(truth, estimand),
        )
        labels.append(
            FitLabel(
                case_id=entry.case_id,
                method=method,
                estimand=estimand,
                point=verdict.point,
                ci_lower=verdict.ci_lower,
                ci_upper=verdict.ci_upper,
                truth=verdict.truth,
                invalid=verdict.invalid,
                sign_reversed=verdict.sign_reversed,
            )
        )
    return tuple(labels)
