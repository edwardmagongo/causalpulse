"""Recover the diagnostics the benchmark study did not store, one reading per estimator.

`cp_evaluation`'s rows carry truth, the interval and the seed, but no
assumption check at all (their `status` is fit status, not a diagnostic). The
datasets are seeded, so the checks can be recomputed from regenerated data
without refitting a single estimator -- which is only affordable for the checks
that do not need the fit, and those are also the only ones a deployable rule
could read.

The reading is per (scenario, seed, **estimator**), because that is what the
deployed system offers: the abstention rule reads the fact table at narration
time, and a fact table carries `check.{estimator}.{check}` only for the checks
that estimator's own pipeline emits. `ESTIMATOR_CHECKS` is that table, taken
from the built corpus (not the pipeline source): it says, for instance, that
TWFE and the 2x2 estimators carry no `parallel_trends` and no
`no_anticipation`, so a reading for them is `ABSENT`, never a value borrowed
from a sibling. Each reading names the variant it is in `variant`
(see `VARIANTS`):

* `parallel_trends` -- three estimators, three statistics. **Callaway-Sant'Anna**:
  `placebo_leads` with its control group (never-treated, else not-yet-treated).
  **HierarchicalDiD**: the same joint test, always against not-yet-treated.
  **EventStudy**: its own regression leads and unit-clustered covariance.
* `no_anticipation` -- **HierarchicalDiD**: the nearest placebo lead as
  `pre_treatment_leads` picks it. **EventStudy**: the nearest estimated lead of
  its own regression. Neither check's return type carries the p-value that
  decides it, so it is recomputed from the same coefficient and standard error
  and required to agree with the check's own status.
* `absorbing_treatment` -- a property of the dataset, identical for every
  estimator that emits it.
* `sufficient_pre_periods` -- the minimum each estimator declares (DiD family 1,
  EventStudy 2, synthetic control and BSTS 10).
* `donor_contamination` -- synthetic control's own placebo refits, so it exists
  only for a panel with exactly one treated unit (`NOT_APPLICABLE` otherwise).
* `no_concurrent_intervention` -- constantly `NOT_TESTABLE`: the check takes no
  data. It carries no information, so a rule over it can learn nothing.

EventStudy's two checks are rebuilt from the same design matrix, OLS fit and
clustered covariance its `fit` uses (bootstrap is the only part skipped, and it
feeds neither check), because a full fit costs seconds and the grid has hundreds
of cells. The rebuild is held to the real `EventStudy().fit` in the tests.

A scenario's generator parameters are never read here: a rule keyed on them
would be undeployable, since no real dataset reports its own confounding.
"""

from __future__ import annotations

import inspect
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from cp_causal._panel import PanelArrays, donor_matrix, panel_arrays
from cp_causal._support import coefficient_se
from cp_causal.estimators.event_study import REFERENCE_HORIZON, _event_design, _horizons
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
from cp_evaluation.store import RunStore
from cp_simulation.donor_scenarios import DONOR_SCENARIOS
from cp_simulation.panel_scenarios import PANEL_PROTOCOLS, PANEL_SCENARIOS
from cp_simulation.params import ScenarioParams
from cp_simulation.scenarios import SCENARIOS
from cp_statistics.covariance import cluster_robust_covariance, ols_fit
from scipy import stats

from cp_llm_eval.stats import Rate, clustered_rate

IN_SCOPE: tuple[str, ...] = (
    "parallel_trends",
    "no_anticipation",
    "absorbing_treatment",
    "sufficient_pre_periods",
    "donor_contamination",
    "no_concurrent_intervention",
)

NOT_APPLICABLE = "NOT_APPLICABLE"
# This estimator's pipeline does not emit the check at all (see `ESTIMATOR_CHECKS`).
ABSENT = "ABSENT"
# No fit happened for this row (`ineligible` or `refused`), so no pipeline ran and nothing was read.
# Distinct from `ABSENT`: that one is a fitted row whose estimator never emits the check.
NOT_FITTED = "NOT_FITTED"

# Which in-scope checks each estimator's fact table carries, as `check.{estimator}.{check}`
# facts in the built corpus (every case, 26 of them, was read; see the Task 5 report).
ESTIMATOR_CHECKS: dict[str, frozenset[str]] = {
    "callaway_santanna": frozenset(
        {
            "parallel_trends",
            "absorbing_treatment",
            "sufficient_pre_periods",
            "no_concurrent_intervention",
        }
    ),
    "event_study": frozenset(IN_SCOPE) - {"donor_contamination"},
    "hierarchical_did": frozenset({"parallel_trends", "no_anticipation", "absorbing_treatment"}),
    "twfe": frozenset(
        {"absorbing_treatment", "sufficient_pre_periods", "no_concurrent_intervention"}
    ),
    "did_2x2": frozenset(
        {"absorbing_treatment", "sufficient_pre_periods", "no_concurrent_intervention"}
    ),
    "synthetic_control": frozenset({"donor_contamination", "sufficient_pre_periods"}),
    "bsts": frozenset({"sufficient_pre_periods"}),
}
# Estimators in the corpus that emit none of the in-scope checks (cross-sectional ones).
NO_PANEL_CHECKS: frozenset[str] = frozenset(
    {"aipw", "causal_forest", "difference_in_means", "ipw", "lin_regression"}
)

# The minimum pre-treatment periods each estimator declares to `sufficient_pre_periods_check`.
_MINIMUM_PRE_PERIODS: dict[str, int] = {
    "callaway_santanna": 1,
    "twfe": 1,
    "did_2x2": 1,
    "event_study": 2,
    "synthetic_control": 10,
    "bsts": 10,
}

# Which version of each check a reading is, per estimator that emits it. Where several
# estimators compute a check differently the variant is that estimator's name; where they
# share one computation it names the computation.
VARIANTS: dict[str, dict[str, str]] = {
    estimator: {
        check: (
            estimator
            if check in ("parallel_trends", "no_anticipation")
            else {
                "absorbing_treatment": "dataset",
                "sufficient_pre_periods": f"minimum_{_MINIMUM_PRE_PERIODS.get(estimator, 0)}",
                "donor_contamination": "synthetic_control",
                "no_concurrent_intervention": "constant",
            }[check]
        )
        for check in IN_SCOPE
        if check in checks
    }
    for estimator, checks in ESTIMATOR_CHECKS.items()
}

# The study's root entropy (`bench --root-entropy` defaults to 0, and the stored runs carry 0).
STUDY_ROOT_ENTROPY = 0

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


def _anticipation_reading(
    coefficient: float | None, error: float | None, horizon_label: str
) -> CheckReading:
    """`no_anticipation` from one lead's coefficient and standard error (None: nothing to test)."""
    if coefficient is None or error is None:
        return CheckReading(
            name="no_anticipation", status="NOT_TESTABLE", alpha=_ANTICIPATION_ALPHA
        )
    check = no_anticipation_check(
        coefficient, error, alpha=_ANTICIPATION_ALPHA, horizon_label=horizon_label
    )
    # `AssumptionCheck` does not carry the p-value, so recompute it from the same two inputs
    # the check used and refuse to proceed if the two disagree about the status.
    p_value = 1.0 if error <= 0 else float(2 * (1 - stats.norm.cdf(abs(coefficient / error))))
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


def _callaway_santanna_parallel_trends(panel: PanelArrays) -> CheckReading:
    group = "never_treated" if panel.n_never_treated_units > 0 else "not_yet_treated"
    _, coefficients, covariance = placebo_leads(panel, group)
    return _reading(parallel_trends_check(coefficients, covariance))


def _hierarchical_readings(panel: PanelArrays) -> dict[str, CheckReading]:
    leads = pre_treatment_leads(panel)
    return {
        "parallel_trends": _reading(parallel_trends_check(leads.coefficients, leads.covariance)),
        "no_anticipation": _anticipation_reading(
            leads.nearest_coefficient, leads.nearest_standard_error, leads.nearest_horizon_label
        ),
    }


def _event_study_readings(panel: PanelArrays) -> dict[str, CheckReading]:
    """EventStudy's two checks from its own regression, the way its `fit` builds them."""
    horizons = _horizons(panel)
    design, estimated = _event_design(panel, horizons)
    fit = ols_fit(design, panel.outcome)
    covariance = cluster_robust_covariance(fit, panel.unit_index)
    column_of = {int(h): 1 + i for i, h in enumerate(estimated)}
    pre = horizons < REFERENCE_HORIZON
    pre_columns = [column_of[int(h)] for h in horizons[pre] if int(h) in column_of]
    lead_coefficients = np.asarray([float(fit.beta[c]) for c in pre_columns])
    lead_covariance = covariance[np.ix_(pre_columns, pre_columns)]
    pre_horizons = horizons[pre]
    if pre_horizons.size:
        nearest = int(pre_horizons.max())
        column = column_of.get(nearest)
        # `fit` leaves a horizon it did not estimate at coefficient 0, standard error 0.
        coefficient = 0.0 if column is None else float(fit.beta[column])
        error = 0.0 if column is None else float(coefficient_se(covariance, column))
        anticipation = _anticipation_reading(coefficient, error, f"t{nearest}")
    else:
        anticipation = _anticipation_reading(None, None, "")
    return {
        "parallel_trends": _reading(parallel_trends_check(lead_coefficients, lead_covariance)),
        "no_anticipation": anticipation,
    }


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
) -> dict[str, dict[str, CheckReading]]:
    """Estimator to check to reading, for one scenario-seed.

    Every estimator in `ESTIMATOR_CHECKS` gets every in-scope check: its own variant where its
    pipeline emits the check, `ABSENT` (no variant, no value) where it does not. A
    cross-sectional scenario has no time column, so each emitted check is `NOT_APPLICABLE`.
    """
    if scenario_id in SCENARIOS:
        return {
            estimator: {
                name: (
                    replace(_not_applicable(name), variant=VARIANTS[estimator][name])
                    if name in checks
                    else CheckReading(name=name, status=ABSENT)
                )
                for name in IN_SCOPE
            }
            for estimator, checks in ESTIMATOR_CHECKS.items()
        }
    dataset = dataset_for(
        scenario_id, params, seed, n_units=n_units, n_periods=n_periods, root_entropy=root_entropy
    )
    panel = panel_arrays(dataset)
    hierarchical = _hierarchical_readings(panel)
    event_study = _event_study_readings(panel)
    absorbing = _reading(absorbing_treatment_check(dataset))
    concurrent = _reading(no_concurrent_intervention_check())
    donor = _donor_contamination(panel)
    computed: dict[str, dict[str, CheckReading]] = {
        "callaway_santanna": {"parallel_trends": _callaway_santanna_parallel_trends(panel)},
        "hierarchical_did": hierarchical,
        "event_study": event_study,
        "synthetic_control": {"donor_contamination": donor},
    }
    out: dict[str, dict[str, CheckReading]] = {}
    for estimator, checks in ESTIMATOR_CHECKS.items():
        own = dict(computed.get(estimator, {}))
        if "absorbing_treatment" in checks:
            own["absorbing_treatment"] = absorbing
        if "no_concurrent_intervention" in checks:
            own["no_concurrent_intervention"] = concurrent
        if "sufficient_pre_periods" in checks:
            own["sufficient_pre_periods"] = _reading(
                sufficient_pre_periods_check(panel, minimum=_MINIMUM_PRE_PERIODS[estimator])
            )
        out[estimator] = {
            name: (
                replace(own[name], variant=VARIANTS[estimator][name])
                if name in checks
                else CheckReading(name=name, status=ABSENT)
            )
            for name in IN_SCOPE
        }
    return out


def diagnostics_for(
    scenario_id: str,
    params: Mapping[str, float] | None,
    seed: int,
    *,
    n_units: int | None = None,
    n_periods: int | None = None,
    root_entropy: int = STUDY_ROOT_ENTROPY,
) -> dict[str, dict[str, str]]:
    """Estimator to check name to status for one scenario-seed."""
    readings = readings_for(
        scenario_id, params, seed, n_units=n_units, n_periods=n_periods, root_entropy=root_entropy
    )
    return {
        estimator: {name: reading.status for name, reading in by_check.items()}
        for estimator, by_check in readings.items()
    }


DiagnosticKey = tuple[str, int, int, int]


def _size(value: object) -> int:
    """A size column as an int, with a cell that has no such axis (NaN or None) as 0."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    return int(np.asarray(value).item())


def row_key(scenario: object, n_units: object, n_periods: object, seed: object) -> DiagnosticKey:
    """The identity a stored fit shares with the diagnostics regenerated for its cell."""
    return (str(scenario), _size(n_units), _size(n_periods), _size(seed))


FITTED = "fitted"


def join(
    rows: pd.DataFrame, diagnostics: Mapping[DiagnosticKey, Mapping[str, Mapping[str, str]]]
) -> pd.DataFrame:
    """One row per stored fit, plus one column per in-scope check, read for that row's method.

    The row's own `method` picks the estimator's reading, so a fit is judged on the check its
    own pipeline emits. An estimator that emits no panel check (`NO_PANEL_CHECKS`) is `ABSENT`
    throughout, and so is a check the fitted estimator's pipeline does not emit.

    Only a `fitted` row carries readings. The store keeps a row for every estimator on every
    cell, most of them `ineligible` or `refused` (study-60: 4,000 `did_2x2`, 4,050
    `synthetic_control`, 3,700 `event_study`, 3,500 `hierarchical_did` rows that never ran), and
    the readings are computed for every estimator on every panel regardless. A row whose fit did
    not happen would have produced no fact table and no check in the deployed pipeline, so it
    gets `NOT_FITTED` throughout, a token no fitted row can carry, so that "this estimator does
    not emit the check" (`ABSENT`) and "nothing was fitted" cannot be conflated. A fit whose
    cell has no recomputed diagnostics, or whose method is in neither table, is an error, never
    a blank: a silently missing column would read as "the check did not fire". The cell
    requirement applies to fitted rows only.
    """
    if "status" not in rows.columns:
        raise KeyError("join needs the store's `status` column to tell fitted rows from the rest")
    keys = [
        row_key(r.scenario, r.n_units, r.n_periods, r.seed)
        for r in rows.itertuples(index=False)
    ]
    fitted = [str(s) == FITTED for s in rows["status"]]
    missing = sorted({k for k, f in zip(keys, fitted, strict=True) if f and k not in diagnostics})
    if missing:
        raise KeyError(
            f"{len(missing)} cell(s) have no recomputed diagnostics, first {missing[0]}"
        )
    methods = [str(m) for m in rows["method"]]
    unknown = sorted({m for m in methods if m not in ESTIMATOR_CHECKS and m not in NO_PANEL_CHECKS})
    if unknown:
        raise KeyError(f"method(s) with no known check table: {unknown}")
    # Every in-scope check must have a reading for every fitted estimator that emits checks.
    # A name missing from the recomputed dict is refused here, by name, because the only other
    # ways to handle it both corrupt the analysis: defaulting it reads as "the check did not
    # fire", and letting the lookup fail reads as a bug in the join.
    gaps = sorted(
        {
            (m, name)
            for k, m, ok in zip(keys, methods, fitted, strict=True)
            if ok and m in ESTIMATOR_CHECKS
            for name in IN_SCOPE
            if name not in diagnostics[k][m]
        }
    )
    if gaps:
        raise KeyError(
            f"{len(gaps)} estimator/check pair(s) have no recomputed reading, first {gaps[0]}; "
            "a check with no reading is not a check that passed"
        )
    extra = pd.DataFrame(
        [
            {
                name: (
                    NOT_FITTED
                    if not ok
                    else diagnostics[k][m][name]
                    if m in ESTIMATOR_CHECKS
                    else ABSENT
                )
                for name in IN_SCOPE
            }
            for k, m, ok in zip(keys, methods, fitted, strict=True)
        ],
        index=rows.index,
    )
    return pd.concat([rows, extra], axis=1)


# --- The scenario split, fixed 2026-11-27 and not to be revisited ---------------------------
#
# Enumerated from the two layers (manifests and the built corpus, no stored row read):
#   corpus (25 cases): A B C D F G H, P1-P7, S0-S5 (E is not built), plus two real datasets;
#   benchmark (study-60 and p7-50): A B C D F G H, P1-P6, S0-S5 and P7, i.e. 20 scenarios
#   (the CATE run's NOISY/NULL/RICH are a different estimand with none of the six checks, and
#   no corpus case, so they derive nothing here).
# The spec's two rules therefore fire for no scenario: every corpus scenario is in the benchmark.
# They also do not place P3, which is in both layers and absent from the spec's intended table.
# P3 goes to confirmation: nothing is derived from it, so the derivation half is exactly the
# eight scenarios the spec's table and the pre-registered condition were written against.
# A, B and D are cross-sectional and carry none of the six checks, so the derivation that can
# read a check is P1, P2, P4, S0 and S1.
DERIVATION: tuple[str, ...] = ("A", "B", "D", "P1", "P2", "P4", "S0", "S1")
CONFIRMATION: tuple[str, ...] = (
    "C", "F", "G", "H", "P3", "P5", "P6", "P7", "S2", "S3", "S4", "S5",
)  # fmt: skip

DERIVATION_RUN = "study-60"
# The clean panel scenario on the derivation side: the false-positive floor beside every figure.
CLEAN_SCENARIO = "P1"


def split_of(scenario_id: str) -> str:
    """`"derivation"` or `"confirmation"`; a scenario in neither is an error, never a default."""
    if scenario_id in DERIVATION:
        return "derivation"
    if scenario_id in CONFIRMATION:
        return "confirmation"
    raise ValueError(f"scenario {scenario_id!r} is in neither half of the split")


def _case_id(row: object) -> str:
    """The dataset a fit was fitted on: estimators on one dataset share it, so it is the cluster."""
    key = row_key(row.scenario, row.n_units, row.n_periods, row.seed)  # type: ignore[attr-defined]
    share = row.realised_treated_share  # type: ignore[attr-defined]
    return "|".join(map(str, (*key, share)))


def derivation_table(
    store_path: Path | str, *, run: str = DERIVATION_RUN, rows: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per fitted derivation-scenario fit, with its readings, error and case.

    Reads the stored run, drops every row outside `DERIVATION` before anything else touches it
    (nothing downstream sees a confirmation scenario), keeps only `fitted` rows, regenerates the
    diagnostics for the distinct cells and joins them. `error` is the target: the interval
    missed the truth, computed from the row's own `truth`, `ci_lower` and `ci_upper`.
    """
    frame = rows if rows is not None else RunStore.open(Path(store_path) / run).read_frame(
        partial=True
    )
    frame = frame[frame["scenario"].isin(DERIVATION)]
    fitted = frame[frame["status"] == FITTED].reset_index(drop=True)
    bad = fitted[["truth", "ci_lower", "ci_upper", "point"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} fitted row(s) lack truth, a point or an interval")
    cells = fitted.drop_duplicates(["scenario", "n_units", "n_periods", "seed"])
    diagnostics: dict[DiagnosticKey, dict[str, dict[str, str]]] = {}
    for r in cells.itertuples(index=False):
        key = row_key(r.scenario, r.n_units, r.n_periods, r.seed)
        size = {n: v for n, v in (("n_units", key[1]), ("n_periods", key[2])) if v}
        diagnostics[key] = diagnostics_for(str(r.scenario), None, key[3], **size)
    table = join(fitted, diagnostics)
    table["covered"] = (table["ci_lower"] <= table["truth"]) & (table["truth"] <= table["ci_upper"])
    table["error"] = ~table["covered"]
    # The narrowed predicate `oracle_join.label` uses, and for the same reason: a point
    # of the wrong sign inside an interval covering zero asserts no direction, so it is
    # noise rather than a reversal (plan erratum E3). Opposite signs alone flagged five
    # `cross-F` methods at a point of -0.01 against a truth of 0.04.
    asserts_direction = (table["ci_lower"] > 0) | (table["ci_upper"] < 0)
    table["sign_reversed"] = (
        asserts_direction
        & (table["truth"] != 0)
        & (np.sign(table["point"]) != np.sign(table["truth"]))
    )
    table["case"] = [_case_id(r) for r in table.itertuples(index=False)]
    return table


# Statuses that mean the check said nothing about this fit.
_NOT_READ = (ABSENT, NOT_FITTED, NOT_APPLICABLE)


@dataclass(frozen=True)
class Separation:
    """One reading's flag against the error target, clustered by dataset."""

    method: str
    check: str
    status: str
    recall: Rate  # error fits flagged, over error fits the reading applies to
    cost_of_safety: Rate  # covered fits flagged, over covered fits it applies to
    fired_datasets: int  # datasets on which the reading flags at least one fit
    flagged_error_datasets: int  # datasets where a flagged fit is also an error
    error_datasets: int  # datasets where the reading applies and some fit is an error


def _applicable_flag(table: pd.DataFrame, method: str, check: str, status: str) -> pd.DataFrame:
    """The fits a reading applies to, with a `flag` column (`*` pools estimators or checks)."""
    sub = table if method == "*" else table[table["method"] == method]
    if check == "*any*":
        sub = sub[(~sub[list(IN_SCOPE)].isin(_NOT_READ)).any(axis=1)]
        flag = (sub[list(IN_SCOPE)] == status).any(axis=1)
    else:
        sub = sub[~sub[check].isin(_NOT_READ)]
        flag = sub[check] == status
    return sub.assign(flag=flag)


def separation(
    table: pd.DataFrame,
    method: str,
    check: str,
    status: str,
    *,
    scenarios: Sequence[str] | None = None,
) -> Separation | None:
    """Recall and cost of safety of "this fit's `check` reads `status`" against `error`."""
    sub = _applicable_flag(table, method, check, status)
    if scenarios is not None:
        sub = sub[sub["scenario"].isin(scenarios)]
    if sub.empty:
        return None
    errors: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    safe: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case, flag, error in zip(sub["case"], sub["flag"], sub["error"], strict=True):
        target = errors if error else safe
        target[case][0] += int(flag)
        target[case][1] += 1
    fired = {c for c, f in zip(sub["case"], sub["flag"], strict=True) if f}
    return Separation(
        method=method,
        check=check,
        status=status,
        recall=clustered_rate([(n, d) for n, d in errors.values()]) if errors else None,  # type: ignore[arg-type]
        cost_of_safety=clustered_rate([(n, d) for n, d in safe.values()]) if safe else None,  # type: ignore[arg-type]
        fired_datasets=len(fired),
        flagged_error_datasets=sum(1 for c, (n, _) in errors.items() if n > 0),
        error_datasets=len(errors),
    )


def candidate_readings(table: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Every (method, check, non-PASS status) the derivation table actually shows, plus pools."""
    found: set[tuple[str, str, str]] = set()
    for check in IN_SCOPE:
        for method, values in table.groupby("method")[check]:
            for status in set(values) - set(_NOT_READ) - {"PASS"}:
                found.add((str(method), check, str(status)))
                found.add(("*", check, str(status)))
    found.add(("*", "*any*", "FAIL"))
    return sorted(found)


def meets_give_up_condition(s: Separation) -> bool:
    """The pre-registered bar: recall >= 50%, cost of safety <= 25%, >= 10 FAIL datasets.

    Fixed in the plan before any derivation figure existed. Counting the datasets behind the
    figure uses the stricter of "datasets the reading fires on" and "datasets where it caught an
    error", so a reading cannot clear the bar on a handful of datasets.

    The condition's wording is "at least 10 independent **FAIL** datasets", which scopes it
    to readings of a check that failed. A `NOT_TESTABLE` reading is outside it, and reading
    it in would be the post-hoc widening the condition exists to prevent: measured
    2026-11-28, `hierarchical_did`'s `NOT_TESTABLE` identification checks score recall 75.7%
    at a cost of 13.5% and would otherwise clear the bar, while flagging 100 of 100 fits
    within the design they apply to. The status test is therefore part of the condition, not
    a filter applied to its result.
    """
    return bool(
        s.status == "FAIL"
        and s.recall is not None
        and s.cost_of_safety is not None
        and s.recall.rate >= 0.5
        and s.cost_of_safety.rate <= 0.25
        and min(s.fired_datasets, s.flagged_error_datasets) >= 10
    )
