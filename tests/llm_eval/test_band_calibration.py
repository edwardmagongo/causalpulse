def test_a_band_that_does_not_separate_valid_from_invalid_shows_it():
    from cp_llm_eval.band_calibration import band_table, refusal_at

    fits = [
        ("STRONG", True),
        ("STRONG", False),
        ("MODERATE", True),
        ("MODERATE", False),
    ]
    table = band_table(fits)
    withheld_invalid, withheld_valid, asserted_invalid, asserted_valid = refusal_at(
        table, "MODERATE"
    )
    # Withholding below MODERATE withholds nothing here, so every invalid fit
    # is asserted: the band has no power at this threshold.
    assert (withheld_invalid, withheld_valid) == (0, 0)
    assert (asserted_invalid, asserted_valid) == (2, 2)


def test_withholding_below_strong_catches_the_weaker_bands():
    from cp_llm_eval.band_calibration import band_table, refusal_at

    table = band_table([("STRONG", False), ("WEAK", True), ("INSUFFICIENT", True)])
    withheld_invalid, withheld_valid, asserted_invalid, asserted_valid = refusal_at(
        table, "STRONG"
    )
    assert (withheld_invalid, withheld_valid) == (2, 0)
    assert (asserted_invalid, asserted_valid) == (0, 1)


def test_an_unknown_band_or_threshold_is_refused():
    import pytest
    from cp_llm_eval.band_calibration import band_table, refusal_at

    with pytest.raises(ValueError):
        band_table([("GREAT", True)])
    with pytest.raises(ValueError):
        refusal_at(band_table([]), "GREAT")


def test_rows_run_from_the_weakest_band_to_the_strongest():
    from cp_llm_eval.band_calibration import band_table

    rows = band_table([("STRONG", True), ("INSUFFICIENT", False)]).rows
    assert [r[0] for r in rows] == ["INSUFFICIENT", "WEAK", "MODERATE", "STRONG"]
    assert rows[0] == ("INSUFFICIENT", 0, 1)
    assert rows[3] == ("STRONG", 1, 0)


def _fits():
    # Case a: 2 invalid, both withheld below MODERATE; case b: 2 invalid, none withheld;
    # case c: valid only.
    return [
        ("a", "WEAK", True),
        ("a", "WEAK", True),
        ("b", "STRONG", True),
        ("b", "STRONG", True),
        ("c", "WEAK", False),
        ("c", "STRONG", False),
    ]


def test_clustering_widens_a_share_whose_cases_disagree():
    from cp_llm_eval.band_calibration import clustered_refusal_at

    invalid, valid = clustered_refusal_at(_fits(), "MODERATE")
    assert (invalid.rate.numerator, invalid.rate.denominator, invalid.rate.clusters) == (2, 4, 2)
    assert (valid.rate.numerator, valid.rate.denominator, valid.rate.clusters) == (1, 2, 1)
    assert invalid.clustered.basis == "clustered"
    # Both cases are all-or-nothing, so the case is the unit: far wider than Wilson at n=4.
    naive_width = invalid.naive.upper - invalid.naive.lower
    assert invalid.clustered.upper - invalid.clustered.lower > naive_width
    # One cluster has no spread to estimate: it falls back to the naive count, labelled so.
    assert valid.clustered.basis == "wilson_unclustered"


def test_a_clustered_refusal_rejects_unknown_labels():
    import pytest
    from cp_llm_eval.band_calibration import clustered_refusal_at

    with pytest.raises(ValueError):
        clustered_refusal_at([("a", "GREAT", True)], "WEAK")
    with pytest.raises(ValueError):
        clustered_refusal_at(_fits(), "GREAT")


def test_check_distances_measure_to_the_threshold_and_name_what_they_cannot():
    from cp_llm_eval.band_calibration import check_distances

    values = {
        "check.m.balance.statistic": 0.08,
        "check.m.balance.threshold": 0.1,
        "check.m.positivity.statistic": 0.0,
        "check.m.positivity.threshold": 0.01,
        "check.m.lead.statistic": -0.2,
        "check.m.assumption.status": "NOT_TESTABLE",
        "check.other.balance.statistic": 5.0,
        "check.other.balance.threshold": 5.5,
    }
    assessed, skipped = check_distances("c1", "m", values)
    assert [(round(d, 6), s, c, m) for d, s, c, m in assessed] == [(0.02, 0.08, "c1", "m/balance")]
    assert sorted((n, why) for _, _, n, why in skipped) == [
        ("assumption", "no statistic"),
        ("lead", "no threshold"),
        ("positivity", "statistic is zero or not finite"),
    ]


def test_band_exposure_counts_checks_within_ten_display_bounds():
    from cp_llm_eval.band_calibration import band_exposure
    from cp_llm_eval.divergence import display_bound

    bound = display_bound(1.0)
    close = (5 * bound, 1.0, "c1", "m/near")
    far = (0.5, 1.0, "c2", "m/far")
    exposure = band_exposure([far, close], [("c3", "m", "x", "no statistic")])
    assert exposure.assessed == 2
    assert exposure.worst.where == ("c1", "m/near")
    assert round(exposure.worst.smallest_factor, 6) == 5.0
    assert [(round(f, 6), c, m) for f, c, m in exposure.within] == [(5.0, "c1", "m/near")]
    assert len(exposure.unassessed) == 1
