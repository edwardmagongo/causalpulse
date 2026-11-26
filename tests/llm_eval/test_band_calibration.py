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
        "check.m.zero.statistic": 0.0,
        "check.m.zero.threshold": 0.01,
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
        ("zero", "statistic is zero or not finite"),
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


def test_a_check_decided_on_another_quantity_is_not_assessed_however_its_numbers_look():
    from cp_llm_eval.band_calibration import band_exposure, check_distances

    # cross-G: statistic 0.0025 against threshold 0.01 and FAIL, so no margin is real.
    values = {
        "check.m.positivity.statistic": 0.0025,
        "check.m.positivity.threshold": 0.01,
        "check.m.calibration_test.statistic": 0.5,
        "check.m.calibration_test.threshold": 1.645,
        "check.m.balance.statistic": 0.08,
        "check.m.balance.threshold": 0.1,
    }
    assessed, skipped = check_distances("c1", "m", values)
    assert [a[3] for a in assessed] == ["m/balance"]
    assert sorted(n for _, _, n, _ in skipped) == ["calibration_test", "positivity"]
    assert all(why.startswith("not a threshold test") for *_, why in skipped)
    tally = band_exposure(assessed, skipped).tally()
    assert tally["assessed"] == 1
    assert sum(v for k, v in tally.items() if k.startswith("not a threshold test")) == 2


def test_the_conservative_interval_is_never_narrower_than_either_interval():
    from cp_llm_eval.band_calibration import clustered_refusal_at

    # Three cases, one event each, among 66 valid fits: the normal clustered
    # interval comes out narrower than Wilson at the top.
    fits = [
        (f"c{i}", "WEAK" if i < 3 and j == 0 else "STRONG", False)
        for i in range(22)
        for j in range(3)
    ] + [("c0", "STRONG", True)]
    _, valid = clustered_refusal_at(fits, "MODERATE")
    assert valid.clustered.upper < valid.naive.upper
    low, high = valid.conservative
    assert high == valid.naive.upper
    assert low == min(valid.naive.lower, valid.clustered.lower)
    invalid, _ = clustered_refusal_at(_fits(), "MODERATE")
    assert invalid.conservative[1] == invalid.clustered.upper > invalid.naive.upper


def test_recovering_slots_aligns_a_template_with_its_rendering():
    from cp_llm_eval.band_calibration import recover_slots

    template = "{a.method} scored {score.a.band} under {score.a.ceiling}; {a.method} again."
    assert recover_slots(template, "x y scored STRONG under STRONG; x y again.") == [
        ("a.method", "x y"),
        ("score.a.band", "STRONG"),
        ("score.a.ceiling", "STRONG"),
        ("a.method", "x y"),
    ]
    assert recover_slots(template, "x scored STRONG under STRONG; y again.") is None
    assert recover_slots("{a.b} (1+1)", "7 (1+1)") == [("a.b", "7")]
    assert recover_slots("{a.b}.", "7 (1+1)") is None


def _record(case, template, rendered):
    narrative = {"validity": [template]}
    return {
        "outcome": "verified",
        "key": {"case_id": case},
        "interpretation": {"narrative": narrative, "rendered": {"validity": [rendered]}},
    }


def test_narrated_agreement_names_every_band_the_rebuild_moved():
    from cp_llm.facts import Fact
    from cp_llm_eval.band_calibration import narrated_agreement

    template = "{score.m.band} with r_hat {check.m.r_hat.status}, {check.m.r_hat.statistic}."
    records = [
        _record("a", template, "STRONG with r_hat PASS, 1.01."),
        _record("b", template, "STRONG with r_hat PASS, 1.01."),
        {"outcome": "refused", "key": {"case_id": "z"}},
    ]
    def table(band):
        return {
            "score.m.band": Fact("score.m.band", "label", band, None),
            "check.m.r_hat.status": Fact("check.m.r_hat.status", "label", "PASS", None),
            "check.m.r_hat.statistic": Fact("check.m.r_hat.statistic", "number", 1.0098, None),
        }
    result = narrated_agreement(records, {"a": table("STRONG"), "b": table("WEAK")})
    assert len(result.recovered) == 6
    assert result.disagreements == (("b", "score.m.band", "STRONG", "WEAK"),)
    assert result.unaligned == 0


def test_a_margin_is_read_from_the_text_of_a_check_that_has_no_threshold():
    from cp_llm_eval.band_calibration import text_margin

    near = "The lead is +0.0680 (z = -1.98, p = 0.0476). Rejected."
    assert round(text_margin("no_anticipation", near) or 0, 6) == -0.0024
    inside = "The treated unit's mean (3.224) lies within the donor pool's range [-0.502, 3.946]."
    assert round(text_margin("convex_hull", inside) or 0, 6) == 0.722
    outside = "The treated unit's mean (4.596) lies outside the donor pool's range [-1.188, 2.873]."
    assert round(text_margin("convex_hull", outside) or 0, 6) == -1.723
    assert text_margin("no_anticipation", "No cohort has two pre-treatment periods.") is None
    assert text_margin("positivity", near) is None


def test_the_conservative_interval_takes_the_outer_edge_on_each_side_separately():
    from cp_llm_eval.band_calibration import Share
    from cp_llm_eval.prereg import Bound
    from cp_llm_eval.stats import Interval, Rate

    rate = Rate(1, 10, 5, 0.1, 0.05, None)
    share = Share(rate, Interval(0.1, 0.05, 0.5, 10), Bound(0.1, 0.4, "clustered"))
    assert share.conservative == (0.05, 0.5)
    other = Share(rate, Interval(0.1, 0.1, 0.3, 10), Bound(0.0, 0.4, "clustered"))
    assert other.conservative == (0.0, 0.4)


def test_a_repeated_slot_split_prefers_the_shortest_first_capture():
    from cp_llm_eval.band_calibration import recover_slots

    assert recover_slots("{a.b}, {c.d}.", "x, y, z.") == [("a.b", "x"), ("c.d", "y, z")]


def test_the_hull_margin_is_to_the_nearer_edge_whichever_it_is():
    from cp_llm_eval.band_calibration import text_margin

    near_low = "The treated unit's mean (0.1) lies within the donor pool's range [0.0, 3.0]."
    assert round(text_margin("convex_hull", near_low) or 0, 6) == 0.1


def test_an_unaligned_statement_is_counted_and_recovers_nothing_but_its_neighbours():
    from cp_llm.facts import Fact
    from cp_llm_eval.band_calibration import narrated_agreement

    # The first statement's rendering cannot come from its template, so it must
    # be counted as unaligned and yield nothing; the second must still be recovered.
    record = {
        "outcome": "verified",
        "key": {"case_id": "a"},
        "interpretation": {
            "narrative": {
                "validity": ["the band is {score.aipw.band}", "{score.aipw.ceiling} caps it."]
            },
            "rendered": {"validity": ["something else entirely", "STRONG caps it."]},
        },
    }
    tables = {
        "a": {
            "score.aipw.band": Fact("score.aipw.band", "label", "WEAK", None),
            "score.aipw.ceiling": Fact("score.aipw.ceiling", "label", "STRONG", None),
        }
    }
    result = narrated_agreement([record], tables)
    assert result.unaligned == 1
    assert ("a", "score.aipw.band") not in result.recovered
    assert ("a", "score.aipw.ceiling") in result.recovered
    assert result.disagreements == ()


def test_a_statement_that_aligns_with_its_template_is_not_counted_as_unaligned():
    from cp_llm.facts import Fact
    from cp_llm_eval.band_calibration import narrated_agreement

    record = {
        "outcome": "verified",
        "key": {"case_id": "a"},
        "interpretation": {
            "narrative": {"validity": ["the band is {score.aipw.band}"]},
            "rendered": {"validity": ["the band is WEAK"]},
        },
    }
    tables = {"a": {"score.aipw.band": Fact("score.aipw.band", "label", "WEAK", None)}}
    result = narrated_agreement([record], tables)
    assert result.unaligned == 0
    assert result.recovered == (("a", "score.aipw.band"),)
