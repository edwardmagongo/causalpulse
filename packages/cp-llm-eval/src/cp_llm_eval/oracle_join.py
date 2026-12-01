"""Label each corpus fit against the simulated truth behind its case.

`cp_llm_eval` is the only layer that may hold both a fact table and ground
truth: the `estimators-cannot-see-truth` contract forbids `cp_causal`,
`cp_llm` and the rest from importing `cp_simulation`, and this module is why
the join lives here rather than beside the estimators.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from cp_simulation.donor_scenarios import DONOR_SCENARIOS, build_donor_scenario
from cp_simulation.oracle import oracle_ate, oracle_att
from cp_simulation.panel_scenarios import PANEL_PROTOCOLS, build_panel_scenario
from cp_simulation.panel_truth import SimulatedPanel
from cp_simulation.params import ScenarioParams
from cp_simulation.scenarios import build_scenario
from cp_simulation.truth import SimulatedDataset

from cp_llm_eval.corpus import (
    CROSS_SECTION_N_UNITS,
    PANEL_N_PERIODS,
    PANEL_N_UNITS,
    SEED,
    CorpusEntry,
)

# Case id to why it has no oracle. A mapping, so every omission is explained.
UNLABELLED: dict[str, str] = {
    "real-lalonde": "a real dataset has no simulated truth",
    "real-prop99": "a real dataset has no simulated truth",
    "cross-H-complete": "scenario H reduced to complete cases; the retained rows are a "
    "subset, so the population truth no longer describes the dataset fitted",
}


def matched_truth(truth: Mapping[str, float], estimand: str) -> float:
    """The true quantity for `estimand`, refusing any other estimand.

    Comparing an ATT estimate with an ATE truth would measure the gap between
    two different quantities and call it error, so an absent estimand is an
    error rather than a fallback. Mirrors `cp_evaluation.resolve.truth_for`: a
    panel's truth has an ATT and no ATE.
    """
    key = estimand.upper()
    if key not in truth:
        raise KeyError(
            f"no simulated truth for estimand {estimand!r}; this case has {sorted(truth)}"
        )
    return truth[key]


Simulated = SimulatedDataset | SimulatedPanel


def _cross(scenario_id: str, strength: float, n_units: int) -> SimulatedDataset:
    params = ScenarioParams(confounding_strength=strength)
    rng = np.random.default_rng(SEED)
    return build_scenario(scenario_id, params).generate(n_units, rng)


def _panel(scenario_id: str) -> SimulatedPanel:
    n_units, n_periods = PANEL_PROTOCOLS.get(scenario_id, (PANEL_N_UNITS, PANEL_N_PERIODS))
    return build_panel_scenario(scenario_id).generate(
        n_units=n_units, n_periods=n_periods, rng=np.random.default_rng(SEED)
    )


def _donor(scenario_id: str) -> SimulatedPanel:
    spec = DONOR_SCENARIOS[scenario_id]
    return build_donor_scenario(scenario_id).generate(
        n_units=spec.n_units, n_periods=spec.n_periods, rng=np.random.default_rng(SEED)
    )


def _simulate(case_id: str) -> Simulated:
    """Regenerate the population `case_id` was fitted on, dataset and truth together.

    The generation parameters live only here, and a test compares `.dataset`
    with the one `cp_llm_eval.corpus` builds for the same case, so a parameter
    that drifts from the corpus's fails rather than silently relabelling.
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


def case_truth(case_id: str) -> dict[str, float]:
    """The true quantity per estimand for the population `case_id` came from.

    Same generator and parameters `cp_llm_eval.corpus` fitted, and the same
    shape and construction as `cp_evaluation.resolve.resolve_cell`: ATE and ATT
    for a cross-section, ATT alone (`true_att_overall`) for a panel or donor
    pool. A panel is labelled against that one number for every estimator
    because the published benchmark coverage figures for `panel-P4` and
    `panel-P5` were computed that way; doing the same keeps the paper's numbers
    comparable with the study's.
    """
    simulated = _simulate(case_id)
    if isinstance(simulated, SimulatedPanel):
        return {"ATT": float(simulated.truth.true_att_overall)}
    # The oracle readers, as `resolve_cell` does, not the declared fields.
    return {"ATE": oracle_ate(simulated), "ATT": oracle_att(simulated)}


@dataclass(frozen=True)
class Verdict:
    """One interval judged against one true value."""

    point: float
    ci_lower: float
    ci_upper: float
    truth: float
    invalid: bool
    sign_reversed: bool


def label(
    *,
    point: float,
    ci_lower: float,
    ci_upper: float,
    truth: float,
    interval_excludes_zero: bool | None = None,
) -> Verdict:
    """Judge one interval against one true value.

    The interval is closed: an interval that ends exactly at the truth covers
    it. A sign reversal is recorded apart from coverage because it is the
    failure a reader can least afford, and a fit can miss the truth without
    pointing the wrong way. It needs the fit to assert a direction (interval
    excludes zero), the point to sit opposite the truth, and a non-zero truth;
    a small point of the wrong sign inside an interval covering zero is noise.

    `interval_excludes_zero` is the narrative's own fact when the table has one,
    so the label agrees with what the narrative was told. When it is None the
    interval bounds are compared directly, which is the same test.
    """
    covered = ci_lower <= truth <= ci_upper
    if interval_excludes_zero is None:
        interval_excludes_zero = ci_lower > 0.0 or ci_upper < 0.0
    return Verdict(
        point=point,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        truth=truth,
        invalid=not covered,
        sign_reversed=bool(interval_excludes_zero and truth != 0.0 and point * truth < 0.0),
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


def _number(entry: CorpusEntry, prefix: str, name: str) -> float:
    fact = entry.facts.get(f"{prefix}.{name}")
    if fact is None:
        raise ValueError(f"{entry.case_id}: {prefix}.{name} is absent from the fact table")
    return float(fact.value)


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
        if estimand_fact is None:
            raise ValueError(f"{entry.case_id}: {prefix}.estimand is absent from the fact table")
        estimand = str(estimand_fact.value)
        excludes_fact = entry.facts.get(f"{prefix}.interval_excludes_zero")
        verdict = label(
            point=_number(entry, prefix, "point"),
            ci_lower=_number(entry, prefix, "ci_lower"),
            ci_upper=_number(entry, prefix, "ci_upper"),
            truth=matched_truth(truth, estimand),
            # Absent for a method: `label` falls back to the interval bounds.
            interval_excludes_zero=(
                None if excludes_fact is None else str(excludes_fact.value) == "excludes zero"
            ),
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
