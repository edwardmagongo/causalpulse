import numpy as np
import pytest
from cp_llm_eval.oracle_join import matched_truth
from cp_simulation.truth import GroundTruth


def _truth() -> GroundTruth:
    return GroundTruth(
        true_ate=0.5,
        true_att=0.8,
        true_cate=np.zeros(3),
        true_propensity=np.full(3, 0.5),
        true_confounders=("x1",),
        scenario_id="D",
        config_hash="0" * 16,
    )


def test_matched_truth_reads_the_estimand_it_is_given():
    assert matched_truth(_truth(), "ATT") == 0.8
    assert matched_truth(_truth(), "ATE") == 0.5


def test_matched_truth_refuses_an_estimand_it_cannot_match():
    with pytest.raises(ValueError, match="CATE"):
        matched_truth(_truth(), "CATE")


def test_truth_regenerates_identically_for_the_same_case():
    from cp_llm_eval.oracle_join import case_truth

    first = case_truth("panel-P5")
    second = case_truth("panel-P5")
    assert first.true_att_overall == second.true_att_overall  # type: ignore[union-attr]
    assert first.scenario_id == second.scenario_id


def test_a_case_without_an_oracle_is_named_not_guessed():
    from cp_llm_eval.oracle_join import UNLABELLED, case_truth

    assert "real-lalonde" in UNLABELLED
    assert "real-prop99" in UNLABELLED
    with pytest.raises(KeyError, match="real-lalonde"):
        case_truth("real-lalonde")


def test_a_fit_whose_interval_excludes_the_truth_is_invalid():
    from cp_llm_eval.oracle_join import label

    assert label(point=2.0, ci_lower=1.5, ci_upper=2.5, truth=1.0).invalid is True
    assert label(point=1.1, ci_lower=0.9, ci_upper=1.3, truth=1.0).invalid is False


def test_the_interval_is_closed_at_its_ends():
    from cp_llm_eval.oracle_join import label

    assert label(point=1.2, ci_lower=1.0, ci_upper=1.4, truth=1.0).invalid is False


def test_a_reversed_sign_is_recorded_separately_from_coverage():
    from cp_llm_eval.oracle_join import label

    reversed_ = label(point=-1.06, ci_lower=-1.5, ci_upper=-0.6, truth=1.0)
    assert reversed_.invalid is True
    assert reversed_.sign_reversed is True

    missed = label(point=2.19, ci_lower=1.9, ci_upper=2.5, truth=1.0)
    assert missed.invalid is True
    assert missed.sign_reversed is False


def _entry(case_id: str, estimand: str, point: float, lo: float, hi: float):
    from cp_llm.facts import Fact, FactTable
    from cp_llm_eval.corpus import CorpusEntry

    subject = "est.m.method"
    facts = FactTable(
        (
            Fact(subject, "name", "m", None),
            Fact("est.m.estimand", "label", estimand, subject),
            Fact("est.m.point", "number", point, subject),
            Fact("est.m.ci_lower", "number", lo, subject),
            Fact("est.m.ci_upper", "number", hi, subject),
        )
    )
    return CorpusEntry(case_id, "panel", "scenario", "", None, (), "0" * 64, facts)


def test_label_entry_judges_each_estimate_against_its_own_cases_truth():
    from cp_llm_eval.oracle_join import case_truth, label_entry

    att = matched_truth(case_truth("panel-P5"), "ATT")
    (fit,) = label_entry(_entry("panel-P5", "ATT", att + 0.01, att - 0.1, att + 0.1))
    assert (fit.case_id, fit.method, fit.estimand, fit.truth) == ("panel-P5", "m", "ATT", att)
    assert fit.invalid is False
    (bad,) = label_entry(_entry("panel-P5", "ATT", att + 5, att + 4, att + 6))
    assert bad.invalid is True


def test_label_entry_refuses_a_case_with_no_oracle():
    from cp_llm_eval.oracle_join import label_entry

    with pytest.raises(KeyError, match="real-lalonde"):
        label_entry(_entry("real-lalonde", "ATE", 1.0, 0.0, 2.0))


def test_a_panels_truth_is_an_att_and_refuses_an_ate():
    from cp_llm_eval.oracle_join import case_truth

    truth = case_truth("panel-P5")
    assert matched_truth(truth, "ATT") == truth.true_att_overall  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="ATE"):
        matched_truth(truth, "ATE")


def test_every_oracle_case_regenerates_a_truth_and_the_rest_are_named():
    from cp_llm_eval.corpus import default_cases
    from cp_llm_eval.oracle_join import UNLABELLED, case_truth

    for case in default_cases():
        if case.case_id in UNLABELLED:
            with pytest.raises(KeyError):
                case_truth(case.case_id)
        else:
            assert case_truth(case.case_id).scenario_id
