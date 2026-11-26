"""Recover the diagnostics the benchmark study did not store.

`cp_evaluation`'s rows carry truth, the interval and the seed, but no
assumption check at all (their `status` is fit status, not a diagnostic). The
datasets are seeded, so the checks can be recomputed from regenerated data
without refitting a single estimator -- which is only affordable for the checks
that do not need the fit, and those are also the only ones a deployable rule
could read.

Which input each check reads, since the panel pipeline feeds the same check
from different estimators. Each reading names the variant it is in `variant`
(see `VARIANTS`):

* `parallel_trends` -- the **Callaway-Sant'Anna** variant: `placebo_leads` with
  the control group it settles on (never-treated, else not-yet-treated).
* `no_anticipation` -- the **HierarchicalDiD** variant: the nearest placebo lead
  as `pre_treatment_leads` picks it. The check's return type does not carry the
  p-value that decides it, so it is recomputed here from the same coefficient
  and standard error and required to agree with the check's own status.
* `sufficient_pre_periods` -- the declared minimum differs by estimator (DiD
  family 1, synthetic control 10); a single-treated-unit panel is read against
  synthetic control's, any other against the DiD family's.
* `donor_contamination` -- synthetic control's own placebo refits, so it exists
  only for a panel with exactly one treated unit.
* `no_concurrent_intervention` -- constantly `NOT_TESTABLE`: the check takes no
  data. It carries no information, so a rule over it can learn nothing.

This is one reading per dataset, standing in for what is really per estimator,
and the stand-in is not exact:

* Callaway-Sant'Anna uses never-treated controls, falling back to not-yet-treated;
  HierarchicalDiD always uses not-yet-treated. Measured near-irrelevant (never vs
  not-yet disagreed on 1 of 300 seed-scenario pairs).
* EventStudy derives both checks from its **own regression** leads and clustered
  covariance, a different statistic. Measured on `study-60`'s P3 and P5 cells
  (150 units, 7 and 10 periods, seeds 0-49, so 100 datasets per scenario), with
  EventStudy's checks rebuilt from the same OLS and covariance its `fit` uses
  and agreeing with eight full fits: `parallel_trends` differs in 11 of 100 on
  P3 and 7 of 100 on P5; `no_anticipation` in 5 of 100 on P3 and 33 of 100 on
  P5. So on P5, where the abstention rule is most sensitive (median p 0.052
  against alpha 0.05), a third of the datasets read differently under
  EventStudy.
* TWFE and the 2x2 estimators emit no `parallel_trends` at all, yet every
  scenario-seed row, whatever its method, receives this module's column.

A scenario's generator parameters are never read here: a rule keyed on them
would be undeployable, since no real dataset reports its own confounding.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from cp_causal._panel import PanelArrays, donor_matrix, panel_arrays
from cp_causal.estimators.hierarchical_did import pre_treatment_leads
from cp_causal.estimators.synthetic_control import hull_aware_placebo_runs
from cp_causal.panel_checks import (
    absorbing_treatment_check,
    donor_contamination_check,
    no_anticipation_check,
    no_concurrent_intervention_check,
    parallel_trends_check,
    placebo_leads,
    sufficient_pre_periods_check,
)
from cp_core.dataset import CausalDataset
from cp_core.results import AssumptionCheck
from cp_evaluation.grid import Cell, CrossSectionCell, DonorPoolCell, LongPanelCell, PanelCell
from cp_evaluation.resolve import resolve_cell
from cp_simulation.donor_scenarios import DONOR_SCENARIOS
from cp_simulation.panel_scenarios import PANEL_PROTOCOLS, PANEL_SCENARIOS
from cp_simulation.params import ScenarioParams
from cp_simulation.scenarios import SCENARIOS
from scipy import stats

IN_SCOPE: tuple[str, ...] = (
    "parallel_trends",
    "no_anticipation",
    "absorbing_treatment",
    "sufficient_pre_periods",
    "donor_contamination",
    "no_concurrent_intervention",
)

NOT_APPLICABLE = "NOT_APPLICABLE"

# Which estimator's version of each check a reading is (or what it is computed from).
VARIANTS: dict[str, str] = {
    "parallel_trends": "callaway_santanna",
    "no_anticipation": "hierarchical_did",
    "absorbing_treatment": "dataset",
    "sufficient_pre_periods": "did_family_or_synthetic_control_by_treated_units",
    "donor_contamination": "synthetic_control",
    "no_concurrent_intervention": "constant",
}

# The study's root entropy (`bench --root-entropy` defaults to 0, and the stored runs carry 0).
STUDY_ROOT_ENTROPY = 0

_DID_MINIMUM_PRE_PERIODS = 1
_SYNTHETIC_CONTROL_MINIMUM_PRE_PERIODS = 10
_ANTICIPATION_ALPHA: float = float(
    inspect.signature(no_anticipation_check).parameters["alpha"].default
)


@dataclass(frozen=True)
class CheckReading:
    """One check's status and whatever decided it.

    `p_value` and `alpha` are set only for `no_anticipation`, which carries
    `threshold=None` and decides on `p_value < alpha`; `statistic` is then the
    lead coefficient. Every other check is `statistic` against `threshold`
    (or has neither). `variant` is which estimator's version of the check this
    is; see the module docstring for where it departs from the pipeline's own.
    """

    name: str
    status: str
    statistic: float | None = None
    threshold: float | None = None
    p_value: float | None = None
    alpha: float | None = None
    variant: str | None = None


def _reading(check: AssumptionCheck) -> CheckReading:
    return CheckReading(
        name=check.name,
        status=check.status,
        statistic=check.statistic,
        threshold=check.threshold,
    )


def _not_applicable(name: str) -> CheckReading:
    return CheckReading(name=name, status=NOT_APPLICABLE)


def cell_for(
    scenario_id: str,
    params: Mapping[str, float] | None,
    seed: int,
    *,
    n_units: int | None = None,
    n_periods: int | None = None,
) -> Cell:
    """The benchmark cell a stored row came from, rebuilt from its own columns."""
    if scenario_id in SCENARIOS:
        if n_units is None:
            raise ValueError(f"cross-sectional scenario {scenario_id!r} needs n_units")
        fields = {**asdict(ScenarioParams()), **(params or {})}
        return CrossSectionCell(scenario=scenario_id, n_units=n_units, seed=seed, **fields)
    if scenario_id in PANEL_PROTOCOLS:
        return LongPanelCell(scenario=scenario_id, seed=seed)
    if scenario_id in PANEL_SCENARIOS:
        if n_units is None or n_periods is None:
            raise ValueError(f"panel scenario {scenario_id!r} needs n_units and n_periods")
        return PanelCell(scenario=scenario_id, n_units=n_units, n_periods=n_periods, seed=seed)
    if scenario_id in DONOR_SCENARIOS:
        return DonorPoolCell(scenario=scenario_id, seed=seed)
    raise ValueError(f"unknown scenario {scenario_id!r}")


def dataset_for(
    scenario_id: str,
    params: Mapping[str, float] | None,
    seed: int,
    *,
    n_units: int | None = None,
    n_periods: int | None = None,
    root_entropy: int = STUDY_ROOT_ENTROPY,
) -> CausalDataset:
    """The very dataset the study fitted: `resolve_cell`, not a second generator."""
    cell = cell_for(scenario_id, params, seed, n_units=n_units, n_periods=n_periods)
    return resolve_cell(cell, root_entropy).dataset


def _anticipation(panel: PanelArrays) -> CheckReading:
    leads = pre_treatment_leads(panel)
    if leads.nearest_coefficient is None or leads.nearest_standard_error is None:
        return CheckReading(
            name="no_anticipation", status="NOT_TESTABLE", alpha=_ANTICIPATION_ALPHA
        )
    coefficient, error = leads.nearest_coefficient, leads.nearest_standard_error
    check = no_anticipation_check(
        coefficient, error, alpha=_ANTICIPATION_ALPHA, horizon_label=leads.nearest_horizon_label
    )
    # `AssumptionCheck` does not carry the p-value, so recompute it from the same two inputs
    # the check used and refuse to proceed if the two disagree about the status.
    p_value = (
        1.0 if error <= 0 else float(2 * (1 - stats.norm.cdf(abs(coefficient / error))))
    )
    recomputed = "FAIL" if p_value < _ANTICIPATION_ALPHA else "PASS"
    if recomputed != check.status:
        raise AssertionError(
            f"recomputed no_anticipation p-value {p_value} gives {recomputed}, "
            f"but the check reported {check.status}"
        )
    return CheckReading(
        name="no_anticipation",
        status=check.status,
        statistic=check.statistic,
        threshold=None,
        p_value=p_value,
        alpha=_ANTICIPATION_ALPHA,
    )


def _parallel_trends(panel: PanelArrays) -> CheckReading:
    group = "never_treated" if panel.n_never_treated_units > 0 else "not_yet_treated"
    _, coefficients, covariance = placebo_leads(panel, group)
    return _reading(parallel_trends_check(coefficients, covariance))


def _donor_contamination(panel: PanelArrays) -> CheckReading:
    if panel.n_treated_units != 1:
        return _not_applicable("donor_contamination")
    treated, donors, pre_mask = donor_matrix(panel)
    runs = hull_aware_placebo_runs(treated, donors, pre_mask, ~pre_mask)
    return _reading(donor_contamination_check(runs.rmspe_ratios[1:]))


def readings_for(
    scenario_id: str,
    params: Mapping[str, float] | None,
    seed: int,
    *,
    n_units: int | None = None,
    n_periods: int | None = None,
    root_entropy: int = STUDY_ROOT_ENTROPY,
) -> dict[str, CheckReading]:
    """Every in-scope check for one scenario-seed, with what decided each."""
    if scenario_id in SCENARIOS:
        # No time column, so a panel check has nothing to read. Said, not left blank.
        return {name: replace(_not_applicable(name), variant=VARIANTS[name]) for name in IN_SCOPE}
    dataset = dataset_for(
        scenario_id, params, seed, n_units=n_units, n_periods=n_periods, root_entropy=root_entropy
    )
    panel = panel_arrays(dataset)
    minimum = (
        _SYNTHETIC_CONTROL_MINIMUM_PRE_PERIODS
        if panel.n_treated_units == 1
        else _DID_MINIMUM_PRE_PERIODS
    )
    readings = [
        _parallel_trends(panel),
        _anticipation(panel),
        _reading(absorbing_treatment_check(dataset)),
        _reading(sufficient_pre_periods_check(panel, minimum=minimum)),
        _donor_contamination(panel),
        _reading(no_concurrent_intervention_check()),
    ]
    return {reading.name: replace(reading, variant=VARIANTS[reading.name]) for reading in readings}


def diagnostics_for(
    scenario_id: str,
    params: Mapping[str, float] | None,
    seed: int,
    *,
    n_units: int | None = None,
    n_periods: int | None = None,
    root_entropy: int = STUDY_ROOT_ENTROPY,
) -> dict[str, str]:
    """Check name to status for one scenario-seed."""
    readings = readings_for(
        scenario_id, params, seed, n_units=n_units, n_periods=n_periods, root_entropy=root_entropy
    )
    return {name: reading.status for name, reading in readings.items()}


DiagnosticKey = tuple[str, int, int, int]


def _size(value: object) -> int:
    """A size column as an int, with a cell that has no such axis (NaN or None) as 0."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    return int(np.asarray(value).item())


def row_key(scenario: object, n_units: object, n_periods: object, seed: object) -> DiagnosticKey:
    """The identity a stored fit shares with the diagnostics regenerated for its cell."""
    return (str(scenario), _size(n_units), _size(n_periods), _size(seed))


def join(
    rows: pd.DataFrame, diagnostics: Mapping[DiagnosticKey, Mapping[str, str]]
) -> pd.DataFrame:
    """One row per stored fit, plus one column per in-scope check.

    A fit whose cell has no recomputed diagnostics is an error, never a blank:
    a silently missing column would read as "the check did not fire".
    """
    keys = [
        row_key(r.scenario, r.n_units, r.n_periods, r.seed)
        for r in rows.itertuples(index=False)
    ]
    missing = sorted({k for k in keys if k not in diagnostics})
    if missing:
        raise KeyError(
            f"{len(missing)} cell(s) have no recomputed diagnostics, first {missing[0]}"
        )
    extra = pd.DataFrame(
        [{name: diagnostics[k][name] for name in IN_SCOPE} for k in keys], index=rows.index
    )
    return pd.concat([rows, extra], axis=1)
