from types import SimpleNamespace

import pytest


def _entry(case_id, sha):
    return SimpleNamespace(case_id=case_id, facts_sha256=sha)


def _record(case_id, sha):
    return {"key": {"case_id": case_id, "facts_sha256": sha}}


def test_divergence_separates_matched_from_mismatched():
    from cp_llm_eval.divergence import divergence

    entries = [_entry("b", "1" * 64), _entry("a", "2" * 64), _entry("c", "3" * 64)]
    records = [_record("c", "9" * 64), _record("a", "2" * 64), _record("b", "1" * 64)]
    result = divergence(entries, records)
    assert result.matched == ("a", "b")
    assert result.mismatched == ("c",)
    assert result.n_records == 3


def test_divergence_raises_on_a_record_for_a_case_not_in_the_entries():
    from cp_llm_eval.divergence import divergence

    with pytest.raises(ValueError, match="not in this corpus"):
        divergence([_entry("a", "1" * 64)], [_record("ghost", "1" * 64)])


def test_label_margin_is_the_distance_to_the_nearer_end():
    from cp_llm_eval.divergence import label_margin

    # inside: nearer end is the upper one (0.5 away, not 1.5)
    assert label_margin(truth=1.5, ci_lower=0.0, ci_upper=2.0) == pytest.approx(0.5)
    # inside: nearer end is the lower one
    assert label_margin(truth=0.25, ci_lower=0.0, ci_upper=2.0) == pytest.approx(0.25)
    # outside, below the interval
    assert label_margin(truth=-0.75, ci_lower=0.0, ci_upper=2.0) == pytest.approx(0.75)
    # outside, above the interval
    assert label_margin(truth=3.0, ci_lower=0.0, ci_upper=2.0) == pytest.approx(1.0)


def test_labels_survive_is_false_below_the_required_margin():
    from cp_llm_eval.divergence import labels_survive

    r = labels_survive([(0.004, "a", "m1"), (0.002, "b", "m2")], bound=5e-4, factor=5.0)
    assert r.holds is False
    assert r.smallest == pytest.approx(0.002)
    assert r.where == ("b", "m2")
    assert r.bound == 5e-4
    assert r.factor_achieved == pytest.approx(4.0)


def test_labels_survive_is_true_above_the_required_margin():
    from cp_llm_eval.divergence import labels_survive

    r = labels_survive([(0.01, "a", "m1"), (0.005, "b", "m2")], bound=5e-4, factor=5.0)
    assert r.holds is True
    assert r.where == ("b", "m2")
    assert r.factor_achieved == pytest.approx(10.0)


def test_labels_survive_raises_on_empty_input():
    from cp_llm_eval.divergence import labels_survive

    with pytest.raises(ValueError, match="no margins"):
        labels_survive([], bound=5e-4)


def test_the_measured_cross_g_margin_is_4_96_times_the_bound_not_5():
    from cp_llm_eval.divergence import labels_survive

    # cross-G / causal_forest: the smallest margin measured across the corpus.
    # 0.00248 / 5e-4 = 4.96, which is just UNDER a factor of 5; the brief
    # for this task said "holds at factor 5", and the arithmetic says it does not.
    measured = [(0.00248, "cross-G", "causal_forest")]
    at_five = labels_survive(measured, bound=5e-4, factor=5.0)
    assert at_five.holds is False
    assert at_five.factor_achieved == pytest.approx(4.96)
    assert at_five.where == ("cross-G", "causal_forest")
    assert labels_survive(measured, bound=5e-4, factor=4.0).holds is True
    assert labels_survive(measured, bound=5e-4, factor=10.0).holds is False
