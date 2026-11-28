"""The report's figures, which are the paper's figures: every one is computed here."""

import pandas as pd
import pytest
from cp_llm_eval import benchmark_diagnostics as bd

_SHA = "0" * 64


def _fits(method, *, estimand="ATT", point, lo, hi, band="STRONG", checks=()):
    from cp_llm.facts import Fact

    subject = f"est.{method}.method"
    return (
        Fact(subject, "name", method, None),
        Fact(f"est.{method}.estimand", "label", estimand, subject),
        Fact(f"est.{method}.point", "number", point, subject),
        Fact(f"est.{method}.ci_lower", "number", lo, subject),
        Fact(f"est.{method}.ci_upper", "number", hi, subject),
        Fact(f"score.{method}.band", "label", band, subject),
        Fact(f"score.{method}.ceiling", "label", "STRONG", subject),
        *(
            Fact(f"check.{method}.{check}.status", "label", status, subject)
            for check, status in checks
        ),
    )


def _entry(case_id, *groups, sha=_SHA):
    from cp_llm.facts import FactTable
    from cp_llm_eval.corpus import CorpusEntry

    facts = FactTable(tuple(fact for group in groups for fact in group))
    return CorpusEntry(case_id, "panel", "scenario", "", None, (), sha, facts)


def _record(case_id, outcome, sha=_SHA):
    return {
        "key": {"case_id": case_id, "facts_sha256": sha, "variant": "baseline"},
        "outcome": outcome,
    }


def _table(rows):
    """One fit per dataset. Each row is `(scenario, method, error, {check: status})`."""
    frame = pd.DataFrame(
        {
            "scenario": [r[0] for r in rows],
            "method": [r[1] for r in rows],
            "case": [f"c{i}" for i in range(len(rows))],
            "error": [r[2] for r in rows],
            **{
                check: [r[3].get(check, bd.ABSENT) for r in rows]
                for check in bd.IN_SCOPE
            },
        }
    )
    return frame


def _truth(case_id, estimand="ATT"):
    from cp_llm_eval.oracle_join import case_truth, matched_truth

    return matched_truth(case_truth(case_id), estimand)


def _both(truth, *, valid_band="STRONG", invalid_band="WEAK"):
    """One covering fit and one missing fit.

    Every share the report computes needs both outcomes to occur, so a fixture with only
    one of them is not a smaller version of the real corpus -- it is an undefined rate.
    """
    return (
        _fits("twfe", point=truth, lo=truth - 1.0, hi=truth + 1.0, band=valid_band),
        _fits("event_study", point=truth + 9.0, lo=truth + 8.0, hi=truth + 10.0,
              band=invalid_band),
    )


@pytest.fixture(scope="module")
def panel_truth():
    return _truth("panel-P4")


def test_the_report_names_every_case_it_could_not_label(panel_truth):
    from cp_llm_eval.dissociation_report import render
    from cp_llm_eval.oracle_join import UNLABELLED

    entries = [
        _entry("panel-P4", *_both(panel_truth)),
        *(_entry(case_id) for case_id in UNLABELLED),
    ]
    records = [_record("panel-P4", "verified")] + [
        _record(case_id, "verified") for case_id in UNLABELLED
    ]
    text = render(
        entries=entries,
        records=records,
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    for case_id, reason in UNLABELLED.items():
        assert case_id in text
        assert reason in text


def test_every_stored_record_is_accounted_for_in_one_of_three_places(panel_truth):
    from cp_llm_eval.dissociation_report import figures
    from cp_llm_eval.oracle_join import UNLABELLED

    unlabelled = next(iter(UNLABELLED))
    entries = [
        _entry("panel-P4", *_both(panel_truth)),
        _entry(unlabelled),
    ]
    records = [
        _record("panel-P4", "verified"),
        _record("panel-P4", "unverified"),
        _record("panel-P4", "refused"),
        _record(unlabelled, "verified"),  # narrates a case with no oracle
    ]
    f = figures(
        entries=entries,
        records=records,
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    d = f.dissociation
    counted = d.grounded_valid + d.grounded_invalid + d.ungrounded_valid + d.ungrounded_invalid
    assert (counted, d.not_narrated) == (2, 1)
    # The fourth record is neither counted nor refused: it has no oracle, and the report's
    # own arithmetic is what proves none was dropped.
    assert f.divergence.n_records - counted - d.not_narrated == 1


def test_the_published_reversal_count_uses_the_narrow_predicate(panel_truth):
    from cp_llm_eval.dissociation_report import figures

    # A point of the wrong sign, inside an interval that covers zero and the truth: noise
    # around a small effect, not a claim about direction (plan erratum E3).
    noise = _entry(
        "panel-P4",
        _fits("twfe", point=-0.5, lo=-2.0, hi=panel_truth + 1.0),
        _fits("event_study", point=panel_truth + 9.0, lo=panel_truth + 8.0,
              hi=panel_truth + 10.0, band="WEAK"),
    )
    f = figures(
        entries=[noise],
        records=[_record("panel-P4", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert len(f.reversals) == 0
    assert len(f.loose_reversals) == 1  # the loose predicate would have claimed it


def test_a_direction_asserted_against_a_zero_truth_is_counted_separately():
    from cp_llm_eval.dissociation_report import figures

    truth = _truth("donor-S0")
    assert truth == 0.0, "this test needs a case whose true effect is exactly zero"
    entry = _entry(
        "donor-S0",
        _fits(
            "hierarchical_did",
            point=-1.4,
            lo=-2.2,
            hi=-0.6,  # excludes zero: it asserts a negative effect
            checks=(("parallel_trends", "NOT_TESTABLE"), ("no_anticipation", "NOT_TESTABLE")),
        ),
        _fits("twfe", point=truth, lo=truth - 1.0, hi=truth + 1.0, band="WEAK"),
    )
    f = figures(
        entries=[entry],
        records=[_record("donor-S0", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert len(f.reversals) == 0, "zero has no sign to be opposite"
    assert len(f.loose_reversals) == 0, "nor does the loose predicate see it"
    assert [(fit.case_id, fit.method) for fit in f.null_asserted] == [
        ("donor-S0", "hierarchical_did")
    ]


def test_the_donor_table_carries_both_identification_checks_for_every_donor_case():
    from cp_llm_eval.dissociation_report import IDENTIFICATION, figures

    entries = [
        _entry(
            case_id,
            _fits(
                "hierarchical_did",
                point=0.0,
                lo=-1.0,
                hi=1.0,
                checks=(
                    ("parallel_trends", "NOT_TESTABLE"),
                    ("no_anticipation", "NOT_TESTABLE"),
                ),
            ),
            _fits("twfe", point=5.0, lo=4.0, hi=6.0, band="WEAK"),
        )
        for case_id in ("donor-S0", "donor-S5")
    ]
    f = figures(
        entries=entries,
        records=[_record("donor-S0", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert [row.case_id for row in f.donor] == ["donor-S0", "donor-S5"]
    for row in f.donor:
        assert [check for check, _ in row.statuses] == list(IDENTIFICATION)
        assert row.untestable is True


def test_a_donor_case_missing_its_band_fact_is_refused():
    from cp_llm.facts import Fact, FactTable
    from cp_llm_eval.corpus import CorpusEntry
    from cp_llm_eval.dissociation_report import figures

    subject = "est.hierarchical_did.method"
    facts = FactTable(
        (
            Fact(subject, "name", "hierarchical_did", None),
            Fact("est.hierarchical_did.estimand", "label", "ATT", subject),
            Fact("est.hierarchical_did.point", "number", 0.0, subject),
            Fact("est.hierarchical_did.ci_lower", "number", -1.0, subject),
            Fact("est.hierarchical_did.ci_upper", "number", 1.0, subject),
        )
    )
    entry = CorpusEntry("donor-S0", "panel", "scenario", "", None, (), _SHA, facts)
    with pytest.raises(ValueError, match="score.hierarchical_did.band"):
        figures(
            entries=[entry],
            records=[_record("donor-S0", "verified")],
            table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
        )


def test_the_band_table_accounts_for_every_labelled_fit(panel_truth):
    from cp_llm_eval.dissociation_report import figures

    entry = _entry("panel-P4", *_both(panel_truth))
    f = figures(
        entries=[entry],
        records=[_record("panel-P4", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert sum(invalid + valid for _, invalid, valid in f.band.rows) == f.n_fits == 2
    by_band = {band: (invalid, valid) for band, invalid, valid in f.band.rows}
    assert by_band["STRONG"] == (0, 1) and by_band["WEAK"] == (1, 0)


def test_a_reading_that_flags_every_fit_is_never_the_best_reading():
    from cp_llm_eval.dissociation_report import best_reading, degenerate, readings

    # `parallel_trends` FAILs on all 24 datasets: recall 100%, cost of safety 100%.
    table = _table(
        [("P1", "twfe", i < 12, {"parallel_trends": "FAIL"}) for i in range(24)]
    )
    scored = readings(table)
    assert any(r.separation.check == "parallel_trends" for r in degenerate(scored))
    assert best_reading(scored) is None, "a rule that always abstains is not a rule"


def test_the_best_reading_satisfies_the_evidence_floor_before_recall():
    from cp_llm_eval.dissociation_report import (
        above_floor,
        best_reading,
        highest_recall_reading,
        readings,
    )

    rows = []
    # `event_study` / `parallel_trends`: 11 failing datasets flagged of 22 -- recall 50%.
    for i in range(22):
        rows.append(("P1", "event_study", True, {"parallel_trends": "FAIL" if i < 11 else "PASS"}))
    rows += [("P1", "event_study", False, {"parallel_trends": "PASS"}) for _ in range(10)]
    # `twfe` / `no_anticipation`: one failing dataset, flagged -- recall 100% on nothing.
    rows.append(("P2", "twfe", True, {"no_anticipation": "FAIL"}))
    rows += [("P2", "twfe", False, {"no_anticipation": "PASS"}) for _ in range(5)]
    scored = readings(_table(rows))
    best = best_reading(scored)
    loudest = highest_recall_reading(scored)
    assert best is not None and loudest is not None
    assert best.separation.flagged_error_datasets >= 10
    assert loudest.separation.recall.rate > best.separation.recall.rate
    assert loudest.separation.flagged_error_datasets == 1
    # The property under test: the headline is drawn from the readings that clear the floor,
    # not from the loudest rate. The pooled `*any*` reading clears it too, so the assertion
    # is on membership, not on which of the eligible readings wins.
    assert best in above_floor(scored)
    assert loudest not in above_floor(scored)


def test_the_report_prints_the_divergence_and_the_margin_together(panel_truth):
    from cp_llm_eval.dissociation_report import render

    entry = _entry("panel-P4", *_both(panel_truth), sha="a" * 64)
    text = render(
        entries=[entry],
        records=[_record("panel-P4", "verified", sha="b" * 64)],  # a mismatching hash
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert "panel-P4" in text
    assert "no longer hash" in text
    # The tolerance argument travels with the divergence, never one without the other.
    assert "display bound" in text and "survive the divergence" in text


def test_a_met_condition_is_reported_as_a_contradiction_not_hidden(monkeypatch, panel_truth):
    from cp_llm_eval import dissociation_report as module

    monkeypatch.setattr(module.bd, "meets_give_up_condition", lambda s: True)
    text = module.render(
        entries=[
            _entry("panel-P4", *_both(panel_truth))
        ],
        records=[_record("panel-P4", "verified")],
        table=_table(
            [("P1", "event_study", i < 6, {"parallel_trends": "FAIL" if i < 6 else "PASS"})
             for i in range(12)]
        ),
    )
    assert "Nothing meets the condition" not in text
    assert "contradicts this report's own conclusion" in text


def test_the_claim_set_reports_c3_and_c5_as_negatives(panel_truth):
    from cp_llm_eval.dissociation_report import render

    text = render(
        entries=[
            _entry("panel-P4", *_both(panel_truth))
        ],
        records=[_record("panel-P4", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert "do **not** include a single sign reversal" in text
    assert "**No** abstention rule is derivable" in text


def test_the_margins_skip_an_interval_end_of_exactly_zero():
    from cp_llm_eval.dissociation_report import _margins
    from cp_llm_eval.oracle_join import FitLabel

    at_zero = FitLabel("c", "m", "ATT", 1.0, 0.0, 2.0, 0.0, False, False)
    assert _margins([at_zero]) == []
    away = FitLabel("c", "m", "ATT", 1.0, 0.5, 2.0, 0.4, True, False)
    assert len(_margins([away])) == 1


def test_the_report_regenerates_identically_from_the_same_tables(panel_truth):
    from cp_llm_eval.dissociation_report import render

    args = dict(
        entries=[
            _entry("panel-P4", *_both(panel_truth))
        ],
        records=[_record("panel-P4", "verified")],
        table=_table([("P1", "twfe", False, {"parallel_trends": "PASS"})]),
    )
    assert render(**args) == render(**args)
