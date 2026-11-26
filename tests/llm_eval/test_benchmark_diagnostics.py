"""Recomputing the assumption checks the benchmark store never kept."""

from __future__ import annotations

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


def test_no_scenario_parameter_can_reach_the_diagnostics():
    import inspect

    from cp_llm_eval import benchmark_diagnostics

    source = inspect.getsource(benchmark_diagnostics)
    for forbidden in (
        "confounding_strength",
        "treatment_intercept",
        "effect_scale",
        "heterogeneity_scale",
        "noise_scale",
    ):
        assert f'"{forbidden}"' not in source, (
            f"{forbidden} is a generator parameter; a rule that reads it could not "
            "be deployed on real data"
        )


def test_a_panel_scenario_yields_a_status_for_every_check():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, diagnostics_for

    result = diagnostics_for("P1", None, 0, **PANEL)
    assert set(result) == set(IN_SCOPE)
    assert result["absorbing_treatment"] == "PASS"
    assert result["no_concurrent_intervention"] == "NOT_TESTABLE"
    assert result["donor_contamination"] == "NOT_APPLICABLE"  # no single treated unit


def test_a_violated_scenario_fails_parallel_trends_and_a_clean_one_does_not():
    from cp_llm_eval.benchmark_diagnostics import diagnostics_for

    p5 = [diagnostics_for("P5", None, seed, n_units=150, n_periods=10) for seed in range(3)]
    assert [d["parallel_trends"] for d in p5] == ["FAIL"] * 3
    p1 = diagnostics_for("P1", None, 0, n_units=150, n_periods=10)
    assert p1["parallel_trends"] == "PASS"


def test_a_cross_section_has_no_panel_checks_to_recompute():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, diagnostics_for

    result = diagnostics_for("D", None, 0, n_units=50)
    assert result == dict.fromkeys(IN_SCOPE, "NOT_APPLICABLE")


def test_regeneration_is_the_data_the_study_fitted():
    # The study resolves a cell through `resolve_cell`; the diagnostics must read that very
    # dataset, or a recomputed check describes data nobody fitted.
    from cp_evaluation.grid import PanelCell
    from cp_evaluation.resolve import resolve_cell
    from cp_llm_eval.benchmark_diagnostics import dataset_for

    cell = PanelCell(scenario="P1", n_units=60, n_periods=7, seed=3)
    expected = resolve_cell(cell, 0).dataset.frame
    got = dataset_for("P1", None, 3, n_units=60, n_periods=7, root_entropy=0).frame
    pd.testing.assert_frame_equal(got, expected)
    other = dataset_for("P1", None, 3, n_units=60, n_periods=7, root_entropy=1).frame
    assert not got.equals(other)


def test_the_anticipation_reading_exposes_what_decides_it():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("P5", None, 0, n_units=150, n_periods=10)["no_anticipation"]
    assert reading.p_value is not None and reading.alpha == pytest.approx(0.05)
    assert (reading.status == "FAIL") == (reading.p_value < reading.alpha)
    assert reading.statistic is not None  # the lead coefficient


def test_a_threshold_check_reports_its_statistic_and_threshold():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("P1", None, 0, **PANEL)["parallel_trends"]
    assert reading.statistic is not None and reading.threshold is not None
    assert (reading.status == "FAIL") == (reading.statistic > reading.threshold)


def test_the_donor_pool_scenario_runs_the_contamination_check():
    from cp_llm_eval.benchmark_diagnostics import readings_for

    reading = readings_for("S0", None, 0)["donor_contamination"]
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
        }
    )
    diagnostics = {
        ("P1", 60, 7, 0): dict.fromkeys(IN_SCOPE, "PASS"),
        ("P1", 60, 7, 1): dict.fromkeys(IN_SCOPE, "FAIL"),
    }
    joined = join(rows, diagnostics)
    assert len(joined) == 3
    assert set(IN_SCOPE) <= set(joined.columns)
    assert list(joined["parallel_trends"]) == ["PASS", "PASS", "FAIL"]


def test_join_refuses_a_fit_with_no_recomputed_diagnostics():
    from cp_llm_eval.benchmark_diagnostics import IN_SCOPE, join

    rows = pd.DataFrame(
        {"scenario": ["P1"], "n_units": [60], "n_periods": [7], "seed": [9], "method": ["twfe"]}
    )
    with pytest.raises(KeyError, match="no recomputed diagnostics, first \\('P1'"):
        join(rows, {("P1", 60, 7, 0): dict.fromkeys(IN_SCOPE, "PASS")})
