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
