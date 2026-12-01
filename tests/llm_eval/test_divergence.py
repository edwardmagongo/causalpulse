import math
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


def test_display_bound_is_half_the_last_printed_digit():
    from cp_llm_eval.divergence import display_bound

    assert display_bound(0.157) == pytest.approx(5e-5)
    assert display_bound(2.64) == pytest.approx(5e-4)
    assert display_bound(26.4) == pytest.approx(5e-3)
    assert display_bound(-26.4) == pytest.approx(5e-3)


@pytest.mark.parametrize("bad", [0.0, float("inf"), float("nan")])
def test_display_bound_raises_on_zero_and_non_finite(bad):
    from cp_llm_eval.divergence import display_bound

    with pytest.raises(ValueError, match="no display bound"):
        display_bound(bad)


def _printed_digits(text):
    """Significant digits in a rendered positional number."""
    return len(text.lstrip("-").replace(".", "").lstrip("0"))


def _rendered(value):
    from cp_llm.facts import Fact
    from cp_llm.render import format_fact

    return format_fact(Fact("est.aipw.ci_lower", "number", value, None))


def test_display_digits_pinned_to_what_the_renderer_prints():
    # Four significant figures: distinguishable from three (0.123) and five (0.12346).
    assert _rendered(0.123456789) == "0.1235"
    assert _rendered(1234.56789) == "1235"


@pytest.mark.parametrize("value", [0.123456789, 0.0012345678, 12.3456789, 1234.56789, -26.4378])
def test_display_digits_equal_what_the_renderer_prints(value):
    from cp_llm_eval.divergence import _DISPLAY_DIGITS, display_bound

    assert _printed_digits(_rendered(value)) == _DISPLAY_DIGITS
    # And the bound is half a unit in that last printed place.
    rendered = float(_rendered(value))
    assert display_bound(value) == pytest.approx(
        0.5 * 10 ** (math.floor(math.log10(abs(rendered))) - (_DISPLAY_DIGITS - 1))
    )


def test_a_case_with_matching_and_mismatching_records_is_mismatched():
    from cp_llm_eval.divergence import divergence

    result = divergence(
        [_entry("a", "1" * 64)], [_record("a", "1" * 64), _record("a", "9" * 64)]
    )
    assert result.mismatched == ("a",)
    assert result.matched == ()
    assert result.n_records == 2


def test_labels_survive_picks_the_smallest_factor_not_the_smallest_margin():
    from cp_llm_eval.divergence import labels_survive

    # a: margin 0.001 on a value near 0.157 (bound 5e-5) -> factor 20
    # b: margin 0.002 on a value near 2.64  (bound 5e-4) -> factor 4
    # The smaller margin (a) is the safer fit; b is the one nearer flipping.
    r = labels_survive(
        [(0.001, 0.157, "a", "m1"), (0.002, 2.64, "b", "m2")], factor=5.0
    )
    assert r.where == ("b", "m2")
    assert r.smallest_factor == pytest.approx(4.0)
    assert r.margin == pytest.approx(0.002)
    assert r.bound == pytest.approx(5e-4)
    assert r.holds is False


def test_labels_survive_holds_flips_at_the_required_factor():
    from cp_llm_eval.divergence import labels_survive

    # bound for 2.64 is 5e-4, so margin 0.0025 is factor 5.
    below = labels_survive([(0.0025 * 0.99, 2.64, "a", "m")], factor=5.0)
    above = labels_survive([(0.0025 * 1.01, 2.64, "a", "m")], factor=5.0)
    assert below.holds is False
    assert above.holds is True
    assert above.required_factor == 5.0


def test_labels_survive_raises_on_empty_input():
    from cp_llm_eval.divergence import labels_survive

    with pytest.raises(ValueError, match="no margins"):
        labels_survive([], factor=5.0)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_labels_survive_raises_on_a_non_positive_factor(bad):
    from cp_llm_eval.divergence import labels_survive

    with pytest.raises(ValueError, match="factor must be positive"):
        labels_survive([(0.1, 1.0, "a", "m")], factor=bad)


def test_cross_g_causal_forest_is_about_50_times_its_own_bound():
    from cp_llm_eval.divergence import labels_survive

    # cross-G / causal_forest: margin 0.00248. At an end near 0.157 the display
    # bound is 5e-5 (not the 5e-4 of a panel value near 2.64): factor 49.6. The
    # corpus's actual end is 0.0475 (bound 5e-6, factor 496), asserted below.
    measured = [(0.00248, 0.157, "cross-G", "causal_forest")]
    r = labels_survive(measured, factor=10.0)
    assert r.where == ("cross-G", "causal_forest")
    assert r.bound == pytest.approx(5e-5)
    assert r.smallest_factor == pytest.approx(49.6)
    assert r.holds is True
    assert labels_survive(measured, factor=40.0).holds is True
    assert labels_survive(measured, factor=100.0).holds is False
    actual = labels_survive(
        [(0.002481872, 0.04751812771, "cross-G", "causal_forest")], factor=10.0
    )
    assert actual.bound == pytest.approx(5e-6)
    assert actual.smallest_factor == pytest.approx(496.4, rel=1e-3)
