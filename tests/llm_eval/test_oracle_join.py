import pytest
from cp_llm_eval.oracle_join import matched_truth


def _truth() -> dict[str, float]:
    return {"ATE": 0.5, "ATT": 0.8}


def test_matched_truth_reads_the_estimand_it_is_given():
    assert matched_truth(_truth(), "ATT") == 0.8
    assert matched_truth(_truth(), "ATE") == 0.5


def test_matched_truth_refuses_an_estimand_it_cannot_match():
    with pytest.raises(KeyError, match="CATE"):
        matched_truth(_truth(), "CATE")


def test_truth_regenerates_identically_for_the_same_case():
    from cp_llm_eval.oracle_join import case_truth

    first = case_truth("panel-P5")
    second = case_truth("panel-P5")
    assert first == second
    assert set(first) == {"ATT"}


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
    assert set(truth) == {"ATT"}
    assert matched_truth(truth, "ATT") == truth["ATT"]
    with pytest.raises(KeyError, match="ATE"):
        matched_truth(truth, "ATE")


def test_a_cross_sections_truth_carries_both_estimands():
    from cp_llm_eval.oracle_join import case_truth

    assert set(case_truth("cross-D")) == {"ATE", "ATT"}


def test_every_oracle_case_regenerates_a_truth_and_the_rest_are_named():
    from cp_llm_eval.corpus import default_cases
    from cp_llm_eval.oracle_join import UNLABELLED, case_truth

    for case in default_cases():
        if case.case_id in UNLABELLED:
            with pytest.raises(KeyError):
                case_truth(case.case_id)
        else:
            assert case_truth(case.case_id)


def test_noise_around_a_near_zero_truth_is_not_a_reversal():
    from cp_llm_eval.oracle_join import label

    # Shaped like cross-F: point -0.01 against truth 0.04, interval covers both
    # zero and the truth. The fit asserts no direction, so nothing is reversed.
    fit = label(point=-0.01, ci_lower=-0.1, ci_upper=0.1, truth=0.04)
    assert fit.invalid is False
    assert fit.sign_reversed is False


def test_a_confident_wrong_direction_is_a_reversal():
    from cp_llm_eval.oracle_join import label

    # Shaped like panel-P4's twfe.
    fit = label(point=-1.06, ci_lower=-1.5, ci_upper=-0.6, truth=1.0)
    assert fit.invalid is True
    assert fit.sign_reversed is True


def test_a_zero_truth_is_never_a_reversal():
    from cp_llm_eval.oracle_join import label

    assert label(point=-2.0, ci_lower=-3.0, ci_upper=-1.0, truth=0.0).sign_reversed is False
    assert label(point=2.0, ci_lower=1.0, ci_upper=3.0, truth=0.0).sign_reversed is False


def test_the_narratives_own_fact_decides_whether_a_direction_was_claimed():
    from cp_llm_eval.oracle_join import label

    # Bounds say the interval excludes zero, the fact the narrative saw says it
    # does not: the label follows the fact.
    told = label(
        point=-1.0,
        ci_lower=-1.5,
        ci_upper=-0.5,
        truth=1.0,
        interval_excludes_zero=False,
    )
    assert told.sign_reversed is False


def test_label_entry_reads_interval_excludes_zero_from_the_fact_table():
    from cp_llm.facts import Fact, FactTable
    from cp_llm_eval.corpus import CorpusEntry
    from cp_llm_eval.oracle_join import case_truth, label_entry

    att = case_truth("panel-P5")["ATT"]
    subject = "est.m.method"

    def entry(extra: tuple[Fact, ...]) -> CorpusEntry:
        facts = FactTable(
            (
                Fact(subject, "name", "m", None),
                Fact("est.m.estimand", "label", "ATT", subject),
                Fact("est.m.point", "number", -att, subject),
                Fact("est.m.ci_lower", "number", -att - 0.5, subject),
                Fact("est.m.ci_upper", "number", -att + 0.5, subject),
                *extra,
            )
        )
        return CorpusEntry("panel-P5", "panel", "scenario", "", None, (), "0" * 64, facts)

    excluding = Fact("est.m.interval_excludes_zero", "label", "excludes zero", subject)
    including = Fact("est.m.interval_excludes_zero", "label", "includes zero", subject)
    (told_excludes,) = label_entry(entry((excluding,)))
    (told_includes,) = label_entry(entry((including,)))
    assert told_excludes.sign_reversed is (att != 0.0)
    assert told_includes.sign_reversed is False


def test_an_absent_estimand_is_named_in_the_error():
    with pytest.raises(KeyError, match="'ATE'"):
        matched_truth({"ATT": 1.0}, "ATE")


@pytest.mark.parametrize(
    "case_id",
    [
        "awkward-fail-divergent",  # scenario D at strength 3.0 and n_units 2000
        "awkward-divergent",
        "panel-P7",  # its own entry in PANEL_PROTOCOLS
        "panel-P5",
        "donor-*",  # sizes come from DONOR_SCENARIOS, not a default
        "cross-D",
    ],
)
def test_truth_describes_the_dataset_the_corpus_fitted(case_id, tmp_path):
    from cp_llm_eval.corpus import default_cases
    from cp_llm_eval.oracle_join import _simulate
    from pandas.testing import assert_frame_equal

    cases = {case.case_id: case for case in default_cases()}
    if case_id == "donor-*":
        case_id = next(c for c in cases if c.startswith("donor-"))
    corpus_dataset = cases[case_id].make(tmp_path)
    assert_frame_equal(_simulate(case_id).dataset.frame, corpus_dataset.frame)
