"""Recomputing the assumption checks the benchmark store never kept."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PANEL = {"n_units": 60, "n_periods": 7}


def test_only_the_checks_that_need_no_fit_are_in_scope():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE

    assert set(IN_SCOPE) == {
        "parallel_trends",
        "no_anticipation",
        "absorbing_treatment",
        "sufficient_pre_periods",
        "donor_contamination",
        "no_concurrent_intervention",
    }
    for fit_dependent in (
        "pre_treatment_fit",
        "convex_hull",
        "covariate_balance",
        "r_hat",
        "effective_sample_size",
        "divergent_transitions",
        "calibration_test",
    ):
        assert fit_dependent not in IN_SCOPE


def _knobs() -> set[str]:
    from dataclasses import fields

    from cp_simulation.params import ScenarioParams

    names = {f.name for f in fields(ScenarioParams)}
    # If a knob were renamed away, this guard would silently check nothing.
    assert {
        "confounding_strength",
        "treatment_intercept",
        "effect_scale",
        "heterogeneity_scale",
        "noise_scale",
    } <= names
    return names


def _knob_mentions(source: str, knobs: set[str]) -> list[str]:
    """Every attribute, name, keyword, argument or string in `source` that spells a knob."""
    import ast

    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        spellings: list[str] = []
        if isinstance(node, ast.Attribute):
            spellings.append(node.attr)
        elif isinstance(node, ast.Name):
            spellings.append(node.id)
        elif isinstance(node, ast.arg | ast.keyword) and node.arg is not None:
            spellings.append(node.arg)
        elif isinstance(node, ast.alias):
            spellings.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            spellings.append(node.value)
        found.extend(f"{k} in {sp!r}" for sp in spellings for k in knobs if k in sp)
    return found


def test_no_scenario_parameter_is_named_anywhere_in_the_module():
    # Spelling-proof: attribute, name, keyword, argument and any string, whatever the quoting.
    import inspect

    from cp_llm_eval import benchmark_diagnostics

    mentions = _knob_mentions(inspect.getsource(benchmark_diagnostics), _knobs())
    assert not mentions, (
        f"{mentions}: a generator parameter; a rule that reads it could not be deployed "
        "on real data"
    )


def test_the_knob_scan_catches_every_spelling_it_claims_to():
    knobs = _knobs()
    for line in (
        "params.confounding_strength",
        "p.noise_scale",
        "x = 'effect_scale'",
        'x = "heterogeneity_scale"',
        "f(treatment_intercept=1)",
        "noise_scale = 1",
    ):
        assert _knob_mentions(line, knobs), line
    assert not _knob_mentions("params.something_else", knobs)


def test_changing_the_generator_knobs_cannot_move_a_reading():
    # The property, not the spelling: a knob that reached a reading by any route (a runtime-built
    # name, getattr, asdict) would move it. Same scenario and seed, knobs changed between calls.
    from cp_llm_eval.benchmark_diagnostics import readings_for

    low = {
        "confounding_strength": 0.0,
        "treatment_intercept": -2.0,
        "noise_scale": 0.0,
        "effect_scale": 0.1,
        "heterogeneity_scale": 0.0,
    }
    high = {
        "confounding_strength": 9.0,
        "treatment_intercept": 3.0,
        "noise_scale": 5.0,
        "effect_scale": 40.0,
        "heterogeneity_scale": 7.0,
    }
    cases = [
        ("P1", {"n_units": 60, "n_periods": 7}),
        ("P5", {"n_units": 150, "n_periods": 10}),
        ("S0", {}),
        ("D", {"n_units": 50}),
    ]
    for scenario, size in cases:
        assert readings_for(scenario, low, 2, **size) == readings_for(scenario, high, 2, **size), (
            scenario
        )
        assert readings_for(scenario, None, 2, **size) == readings_for(scenario, low, 2, **size)


def test_a_panel_scenario_yields_a_status_for_every_check():
    from cp_llm_eval.benchmark_diagnostics import ESTIMATOR_CHECKS, IN_SCOPE, diagnostics_for

    result = diagnostics_for("P1", None, 0, **PANEL)
    assert set(result) == set(ESTIMATOR_CHECKS)
    for by_check in result.values():
        assert set(by_check) == set(IN_SCOPE)
    cs = result["callaway_santanna"]
    assert cs["absorbing_treatment"] == "PASS"
    assert cs["no_concurrent_intervention"] == "NOT_TESTABLE"
    # no single treated unit
    assert result["synthetic_control"]["donor_contamination"] == "NOT_APPLICABLE"


def test_a_violated_scenario_fails_parallel_trends_and_a_clean_one_does_not():
    from cp_llm_eval.benchmark_diagnostics import diagnostics_for

    p5 = [diagnostics_for("P5", None, seed, n_units=150, n_periods=10) for seed in range(3)]
    assert [d["callaway_santanna"]["parallel_trends"] for d in p5] == ["FAIL"] * 3
    p1 = diagnostics_for("P1", None, 0, n_units=150, n_periods=10)
    assert p1["callaway_santanna"]["parallel_trends"] == "PASS"


def test_a_cross_section_has_no_panel_checks_to_recompute():
    from cp_llm_eval.benchmark_diagnostics import ESTIMATOR_CHECKS, IN_SCOPE, diagnostics_for

    result = diagnostics_for("D", None, 0, n_units=50)
    for estimator, by_check in result.items():
        assert by_check == {
            name: "NOT_APPLICABLE" if name in ESTIMATOR_CHECKS[estimator] else "ABSENT"
            for name in IN_SCOPE
        }


def _runs_dir() -> Path | None:
    """The study's stored runs (gitignored, so only on a machine that ran them)."""
    import os
    import subprocess

    candidates = []
    if os.environ.get("CP_BENCHMARK_RUNS"):
        candidates.append(Path(os.environ["CP_BENCHMARK_RUNS"]))
    candidates.append(Path.cwd() / "benchmarks" / "runs")
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
        candidates.append((Path(__file__).parent / common).resolve().parent / "benchmarks" / "runs")
    except (OSError, subprocess.CalledProcessError):
        pass
    return next((c for c in candidates if (c / "study-60" / "manifest.json").exists()), None)


# (run, scenario, size, seed, method): at least one panel, one donor and one P7 cell.
STORED_CELLS = [
    ("study-60", "P1", {"n_units": 150, "n_periods": 7}, 0, "callaway_santanna"),
    ("study-60", "P5", {"n_units": 150, "n_periods": 10}, 3, "callaway_santanna"),
    ("study-60", "S0", {}, 0, "synthetic_control"),
    ("p7-50", "P7", {}, 0, "callaway_santanna"),
]


@pytest.mark.parametrize(("run", "scenario", "size", "seed", "method"), STORED_CELLS)
def test_regeneration_reproduces_the_stored_study_rows(run, scenario, size, seed, method):
    # Compared with what the study STORED, not with another call into the same code: the row's
    # `truth` fixes the cell (and root entropy), and its `point` -- fitted by the study on the
    # original frame -- fixes the frame itself: it is reproduced here from `dataset_for`'s output.
    from cp_causal.estimators.callaway_santanna import CallawaySantAnna
    from cp_causal.estimators.synthetic_control import SyntheticControl
    from cp_core.values import EstimatorConfig
    from cp_evaluation.resolve import resolve_cell
    from cp_evaluation.store import RunStore
    from cp_llm_eval.benchmark_diagnostics import STUDY_ROOT_ENTROPY, cell_for, dataset_for

    runs = _runs_dir()
    if runs is None:
        pytest.skip(
            "no benchmarks/runs/study-60/manifest.json under $CP_BENCHMARK_RUNS, "
            f"{Path.cwd() / 'benchmarks' / 'runs'} or the git common dir's benchmarks/runs"
        )
    frame = RunStore.open(runs / run).read_frame(partial=True)
    rows = frame[
        (frame.scenario == scenario)
        & (frame.seed == seed)
        & (frame.method == method)
        & (frame.status == "fitted")
    ]
    for axis, value in size.items():
        rows = rows[rows[axis] == value]
    assert len(rows) == 1, f"expected one stored row, found {len(rows)}"
    row = rows.iloc[0]

    truth = resolve_cell(cell_for(scenario, None, seed, **size), STUDY_ROOT_ENTROPY).truth["ATT"]
    assert truth == pytest.approx(row.truth)

    dataset = dataset_for(scenario, None, seed, **size)
    estimator = {"callaway_santanna": CallawaySantAnna, "synthetic_control": SyntheticControl}[
        method
    ]()
    refit = estimator.fit(dataset, EstimatorConfig(bootstrap_reps=2, random_seed=0))
    assert refit.point == pytest.approx(row.point, abs=1e-6)


def test_a_different_root_entropy_is_a_different_dataset():
    from cp_llm_eval.benchmark_diagnostics import dataset_for

    first = dataset_for("P1", None, 3, n_units=60, n_periods=7, root_entropy=0).frame
    other = dataset_for("P1", None, 3, n_units=60, n_periods=7, root_entropy=1).frame
    assert not first.equals(other)


def test_the_anticipation_reading_exposes_what_decides_it():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("P5", None, 0, n_units=150, n_periods=10)["hierarchical_did"][
        "no_anticipation"
    ]
    assert reading.p_value is not None and reading.alpha == pytest.approx(0.05)
    assert (reading.status == "FAIL") == (reading.p_value < reading.alpha)
    assert reading.statistic is not None  # the lead coefficient


def test_a_threshold_check_reports_its_statistic_and_threshold():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("P1", None, 0, **PANEL)["callaway_santanna"]["parallel_trends"]
    assert reading.statistic is not None and reading.threshold is not None
    assert (reading.status == "FAIL") == (reading.statistic > reading.threshold)


def test_the_donor_pool_scenario_runs_the_contamination_check():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("S0", None, 0)["synthetic_control"]["donor_contamination"]
    assert reading.status in {"PASS", "FAIL"}
    assert reading.statistic is not None and reading.threshold == pytest.approx(7.0)


def test_join_keeps_one_row_per_fit_and_adds_one_column_per_check():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, join

    rows = pd.DataFrame(
        {
            "scenario": ["P1", "P1", "P1"],
            "n_units": [60, 60, 60],
            "n_periods": [7, 7, 7],
            "seed": [0, 0, 1],
            "method": ["twfe", "did_2x2", "twfe"],
            "status": ["fitted"] * 3,
        }
    )
    diagnostics = {
        ("P1", 60, 7, 0): {"twfe": dict.fromkeys(IN_SCOPE, "PASS")},
        ("P1", 60, 7, 1): {"twfe": dict.fromkeys(IN_SCOPE, "FAIL")},
    }
    rows.loc[1, "method"] = "twfe"
    joined = join(rows, diagnostics)
    assert len(joined) == 3
    assert set(IN_SCOPE) <= set(joined.columns)
    assert list(joined["absorbing_treatment"]) == ["PASS", "PASS", "FAIL"]


def test_join_refuses_a_fit_with_no_recomputed_diagnostics():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, join

    rows = pd.DataFrame(
        {
            "scenario": ["P1"],
            "n_units": [60],
            "n_periods": [7],
            "seed": [9],
            "method": ["twfe"],
            "status": ["fitted"],
        }
    )
    with pytest.raises(KeyError, match="no recomputed diagnostics, first \\('P1'"):
        join(rows, {("P1", 60, 7, 0): {"twfe": dict.fromkeys(IN_SCOPE, "PASS")}})


def test_each_reading_names_the_estimator_variant_it_is():
    from cp_llm_eval.benchmark_diagnostics import (
        ABSENT,
        ESTIMATOR_CHECKS,
        IN_SCOPE,
        VARIANTS,
        readings_for,
    )

    assert set(VARIANTS) == set(ESTIMATOR_CHECKS)
    for scenario, size in (("P1", PANEL), ("D", {"n_units": 50})):
        readings = readings_for(scenario, None, 0, **size)
        for estimator, by_check in readings.items():
            assert {n: r.variant for n, r in by_check.items() if r.status != ABSENT} == (
                VARIANTS[estimator]
            )
            assert set(by_check) == set(IN_SCOPE)
    panel = readings_for("P1", None, 0, **PANEL)
    assert panel["callaway_santanna"]["parallel_trends"].variant == "callaway_santanna"
    assert panel["hierarchical_did"]["parallel_trends"].variant == "hierarchical_did"
    assert panel["event_study"]["parallel_trends"].variant == "event_study"
    assert panel["event_study"]["no_anticipation"].variant == "event_study"
    assert panel["hierarchical_did"]["no_anticipation"].variant == "hierarchical_did"


def test_an_estimator_is_given_only_the_checks_its_own_pipeline_emits():
    from cp_llm_eval.benchmark_diagnostics import ABSENT, IN_SCOPE, readings_for

    panel = readings_for("P1", None, 0, **PANEL)
    for estimator in ("twfe", "did_2x2"):
        for check in ("parallel_trends", "no_anticipation", "donor_contamination"):
            reading = panel[estimator][check]
            assert reading.status == ABSENT and reading.variant is None
            assert reading.statistic is None and reading.p_value is None
    assert panel["callaway_santanna"]["no_anticipation"].status == ABSENT
    assert panel["hierarchical_did"]["sufficient_pre_periods"].status == ABSENT
    assert panel["hierarchical_did"]["no_concurrent_intervention"].status == ABSENT
    assert panel["bsts"]["parallel_trends"].status == ABSENT
    present = {
        e: {n for n, r in by.items() if r.status != ABSENT} for e, by in panel.items()
    }
    assert present["event_study"] == set(IN_SCOPE) - {"donor_contamination"}


def test_each_estimator_declares_its_own_minimum_of_pre_periods():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    panel = readings_for("P1", None, 0, **PANEL)
    thresholds = {
        e: panel[e]["sufficient_pre_periods"].threshold
        for e in ("callaway_santanna", "twfe", "did_2x2", "event_study", "synthetic_control", "bsts")  # noqa: E501
    }
    assert thresholds == {
        "callaway_santanna": 1.0,
        "twfe": 1.0,
        "did_2x2": 1.0,
        "event_study": 2.0,
        "synthetic_control": 10.0,
        "bsts": 10.0,
    }


def _corpus_dir() -> Path | None:
    import os

    candidates = [Path(__file__).resolve().parents[2] / ".claude" / "grounded-but-wrong" / "corpus"]
    if os.environ.get("CP_GBW_CORPUS"):
        candidates.insert(0, Path(os.environ["CP_GBW_CORPUS"]))
    return next((c for c in candidates if (c / "corpus.json").exists()), None)


def test_the_estimator_check_table_is_what_the_built_corpus_carries():
    import json

    from cp_llm_eval.benchmark_diagnostics import ESTIMATOR_CHECKS, IN_SCOPE, NO_PANEL_CHECKS

    corpus = _corpus_dir()
    if corpus is None:
        pytest.skip(
            "no corpus.json under $CP_GBW_CORPUS or "
            f"{Path(__file__).resolve().parents[2] / '.claude' / 'grounded-but-wrong' / 'corpus'}"
        )
    carried: dict[str, set[str]] = {}
    for facts in corpus.glob("*/facts.json"):
        for fact in json.loads(facts.read_text())["facts"]:
            parts = fact["id"].split(".")
            if parts[0] == "est" and parts[2] == "method":
                carried.setdefault(parts[1], set())
            if parts[0] == "check" and parts[2] in IN_SCOPE:
                carried.setdefault(parts[1], set()).add(parts[2])
    assert set(carried) == set(ESTIMATOR_CHECKS) | NO_PANEL_CHECKS
    for estimator, checks in carried.items():
        assert checks == set(ESTIMATOR_CHECKS.get(estimator, ())), estimator


@pytest.mark.parametrize(("scenario", "seed"), [("P5", 0), ("P5", 1), ("P3", 0), ("P1", 2)])
def test_the_event_study_reading_is_what_the_real_fit_reports(scenario, seed):
    # The rebuild skips the bootstrap, which feeds neither check; everything else is the fit's
    # own design, OLS and clustered covariance. Held to the real estimator, not to itself.
    from cp_causal.estimators.event_study import EventStudy
    from cp_core.values import EstimatorConfig
    from cp_llm_eval.benchmark_diagnostics import dataset_for, readings_for

    size = {"n_units": 60, "n_periods": 7}

    fit = EventStudy().fit(
        dataset_for(scenario, None, seed, **size), EstimatorConfig(bootstrap_reps=2, random_seed=0)
    )
    real = {a.name: a.status for a in fit.assumptions}
    mine = readings_for(scenario, None, seed, **size)["event_study"]
    for check in ("parallel_trends", "no_anticipation"):
        assert mine[check].status == real[check], check


def test_estimators_read_their_own_statistic_not_a_siblings():
    # On P5 (150 x 10) EventStudy's lead regression and HierarchicalDiD's placebo cells give
    # different no_anticipation statuses on some seeds; a shared per-dataset column could not.
    from cp_llm_eval.benchmark_diagnostics import readings_for

    seen = set()
    for seed in range(12):
        r = readings_for("P5", None, seed, n_units=150, n_periods=10)
        seen.add(
            (
                r["hierarchical_did"]["no_anticipation"].status,
                r["event_study"]["no_anticipation"].status,
            )
        )
    assert any(h != e for h, e in seen), seen


def test_join_reads_the_row_s_own_estimator():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, join

    rows = pd.DataFrame(
        {
            "scenario": ["P1"] * 4,
            "n_units": [60] * 4,
            "n_periods": [7] * 4,
            "seed": [0] * 4,
            "method": ["twfe", "event_study", "hierarchical_did", "callaway_santanna"],
            "status": ["fitted"] * 4,
        }
    )
    by_estimator = {
        "twfe": dict.fromkeys(IN_SCOPE, "ABSENT"),
        "event_study": dict.fromkeys(IN_SCOPE, "FAIL"),
        "hierarchical_did": dict.fromkeys(IN_SCOPE, "PASS"),
        "callaway_santanna": dict.fromkeys(IN_SCOPE, "NOT_TESTABLE"),
    }
    joined = join(rows, {("P1", 60, 7, 0): by_estimator})
    assert list(joined["parallel_trends"]) == ["ABSENT", "FAIL", "PASS", "NOT_TESTABLE"]
    # a method the table does not know is an error, never a blank
    bad = rows.assign(method=["twfee"] * 4)
    with pytest.raises(KeyError, match="no known check table"):
        join(bad, {("P1", 60, 7, 0): by_estimator})


def test_the_anticipation_guard_refuses_a_check_that_disagrees_with_the_recomputed_p_value(
    monkeypatch,
):
    from dataclasses import replace

    from cp_llm_eval import benchmark_diagnostics as module

    real = module.no_anticipation_check

    def flipped(*args, **kwargs):
        check = real(*args, **kwargs)
        return replace(check, status="PASS" if check.status == "FAIL" else "FAIL")

    monkeypatch.setattr(module, "no_anticipation_check", flipped)
    with pytest.raises(AssertionError, match="recomputed no_anticipation p-value"):
        module.readings_for("P1", None, 0, **PANEL)


def test_a_size_that_is_nan_or_missing_counts_as_zero():
    from cp_llm_eval.benchmark_diagnostics import _size, row_key

    assert _size(float("nan")) == 0
    assert _size(np.float64("nan")) == 0
    assert _size(None) == 0
    assert _size(np.float64(7.0)) == 7
    assert row_key("D", np.float64(50.0), np.float64("nan"), np.int64(3)) == ("D", 50, 0, 3)


def test_join_matches_a_cross_section_whose_n_periods_is_nan_in_the_store():
    from cp_llm_eval.benchmark_diagnostics import join

    rows = pd.DataFrame(
        {
            "scenario": ["D"],
            "n_units": [50.0],
            "n_periods": [np.nan],  # the real store: float64 NaN for a cross-section
            "seed": [1],
            "method": ["ipw"],
            "status": ["fitted"],
        }
    )
    joined = join(rows, {("D", 50, 0, 1): {}})  # ipw emits none of the panel checks
    assert list(joined["parallel_trends"]) == ["ABSENT"]


def test_join_hands_no_reading_to_a_fit_that_never_ran():
    from cp_llm_eval.benchmark_diagnostics import ABSENT, IN_SCOPE, join

    rows = pd.DataFrame(
        {
            "scenario": ["P1"] * 3,
            "n_units": [60] * 3,
            "n_periods": [7] * 3,
            "seed": [0] * 3,
            "method": ["event_study"] * 3,
            "status": ["fitted", "ineligible", "refused"],
        }
    )
    joined = join(rows, {("P1", 60, 7, 0): {"event_study": dict.fromkeys(IN_SCOPE, "FAIL")}})
    assert list(joined["parallel_trends"]) == ["FAIL", ABSENT, ABSENT]
    for name in IN_SCOPE:
        assert joined.loc[1:, name].eq(ABSENT).all(), name
    # a non-fitted row needs no diagnostics of its own cell; a fitted one still does
    only_unfitted = rows.iloc[1:]
    assert join(only_unfitted, {})["parallel_trends"].eq(ABSENT).all()
    with pytest.raises(KeyError, match="no recomputed diagnostics"):
        join(rows.iloc[:1], {})
    with pytest.raises(KeyError, match="status"):
        join(rows.drop(columns="status"), {})


# P5 150 x 10, seed 1: EventStudy reads no_anticipation FAIL where HierarchicalDiD reads PASS.
# Picked once from a scan of seeds 0-11 (they disagree on 1, 2, 4, 7, 8; 1 is the first). Any
# seed would do while the two variants differ, and the test asserts that they still do.
DIFFERING_SEED = 1


def test_the_event_study_reading_is_the_real_fit_where_borrowing_a_sibling_would_be_wrong():
    from cp_causal.estimators.event_study import EventStudy
    from cp_core.values import EstimatorConfig
    from cp_llm_eval.benchmark_diagnostics import dataset_for, readings_for

    size = {"n_units": 150, "n_periods": 10}
    fit = EventStudy().fit(
        dataset_for("P5", None, DIFFERING_SEED, **size),
        EstimatorConfig(bootstrap_reps=2, random_seed=0),
    )
    real = {a.name: a.status for a in fit.assumptions}["no_anticipation"]
    readings = readings_for("P5", None, DIFFERING_SEED, **size)
    # The rebuild must equal the real EventStudy fit ...
    assert readings["event_study"]["no_anticipation"].status == real
    # ... at a point where HierarchicalDiD's reading is the other answer.
    assert readings["hierarchical_did"]["no_anticipation"].status != real, (
        "the pinned seed no longer separates the two variants"
    )


@pytest.mark.parametrize(("scenario", "seed"), [("P5", 0), ("P1", 0), ("P3", 0)])
def test_the_callaway_santanna_reading_is_what_the_real_fit_reports(scenario, seed):
    from cp_causal.estimators.callaway_santanna import CallawaySantAnna
    from cp_core.values import EstimatorConfig
    from cp_llm_eval.benchmark_diagnostics import dataset_for, readings_for

    size = {"n_units": 150, "n_periods": 10}
    fit = CallawaySantAnna().fit(
        dataset_for(scenario, None, seed, **size), EstimatorConfig(bootstrap_reps=2, random_seed=0)
    )
    real = {a.name: a.status for a in fit.assumptions}
    mine = readings_for(scenario, None, seed, **size)["callaway_santanna"]["parallel_trends"]
    assert mine.status == real["parallel_trends"]


# A real synthetic-control fit on a donor cell takes about 0.1 s (timed S0-S5, seeds 0-3), so
# this compares status and statistic with no sampling. S0 passes; S3/1 and S4/0 fail.
@pytest.mark.parametrize(("scenario", "seed"), [("S0", 0), ("S3", 1), ("S4", 0)])
def test_the_donor_contamination_reading_is_what_the_real_fit_reports(scenario, seed):
    from cp_causal.estimators.synthetic_control import SyntheticControl
    from cp_core.values import EstimatorConfig
    from cp_llm_eval.benchmark_diagnostics import dataset_for, readings_for

    fit = SyntheticControl().fit(
        dataset_for(scenario, None, seed), EstimatorConfig(bootstrap_reps=2, random_seed=0)
    )
    real = {a.name: a for a in fit.assumptions}["donor_contamination"]
    mine = readings_for(scenario, None, seed)["synthetic_control"]["donor_contamination"]
    assert mine.status == real.status
    assert mine.statistic == pytest.approx(real.statistic)
    assert mine.threshold == pytest.approx(real.threshold)
