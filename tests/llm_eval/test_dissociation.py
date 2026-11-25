import pytest


@pytest.fixture(scope="module")
def entries(tmp_path_factory):
    from cp_llm_eval import corpus

    base = tmp_path_factory.mktemp("dissociation")
    return corpus.build(corpus.default_cases()[:1], base / "c", base)


def test_the_guard_refuses_a_record_from_another_fact_table(entries):
    from cp_llm_eval.dissociation import guard_records

    record = {"key": {"case_id": entries[0].case_id, "facts_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="fact table"):
        guard_records(entries, [record])


def test_a_record_carrying_the_entrys_real_hash_is_accepted(entries):
    from cp_llm_eval.dissociation import guard_records

    entry = entries[0]
    record = {"key": {"case_id": entry.case_id, "facts_sha256": entry.facts_sha256}}
    assert guard_records(entries, [record]) is None


def test_a_record_for_a_case_not_in_the_corpus_is_refused(entries):
    from cp_llm_eval.dissociation import guard_records

    record = {"key": {"case_id": "no-such-case", "facts_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="not in this corpus"):
        guard_records(entries, [record])


def test_a_bad_record_after_a_good_one_is_still_refused(entries):
    from cp_llm_eval.dissociation import guard_records

    entry = entries[0]
    good = {"key": {"case_id": entry.case_id, "facts_sha256": entry.facts_sha256}}
    bad = {"key": {"case_id": entry.case_id, "facts_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="fact table"):
        guard_records(entries, [good, bad])


def _record(case_id, outcome):
    return {"key": {"case_id": case_id, "variant": "baseline"}, "outcome": outcome}


def test_the_two_by_two_counts_a_grounded_invalid_narrative():
    from cp_llm_eval.dissociation import Dissociation, dissociation

    labels = {("panel-P5", "twfe"): True}  # invalid
    records = [_record("panel-P5", "verified")]
    result = dissociation(records=records, invalid_by_fit=labels, methods={"panel-P5": ("twfe",)})
    assert isinstance(result, Dissociation)
    assert result.grounded_invalid == 1
    assert result.grounded_valid == 0


def test_an_ungrounded_invalid_narrative_is_not_a_grounded_one():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("panel-P5", "unverified")],
        invalid_by_fit={("panel-P5", "twfe"): True},
        methods={"panel-P5": ("twfe",)},
    )
    assert (result.grounded_valid, result.grounded_invalid) == (0, 0)
    assert (result.ungrounded_valid, result.ungrounded_invalid) == (0, 1)


def test_a_grounded_valid_narrative_lands_in_grounded_valid():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("cross-D", "verified")],
        invalid_by_fit={("cross-D", "dim"): False},
        methods={"cross-D": ("dim",)},
    )
    assert (result.grounded_valid, result.grounded_invalid) == (1, 0)
    assert (result.ungrounded_valid, result.ungrounded_invalid) == (0, 0)


def test_an_ungrounded_valid_narrative_lands_in_ungrounded_valid():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("cross-D", "unverified")],
        invalid_by_fit={("cross-D", "dim"): False},
        methods={"cross-D": ("dim",)},
    )
    assert (result.ungrounded_valid, result.ungrounded_invalid) == (1, 0)
    assert (result.grounded_valid, result.grounded_invalid) == (0, 0)


def test_a_case_with_no_fits_is_counted_nowhere():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("no-fits", "verified"), _record("no-fits", "unverified")],
        invalid_by_fit={},
        methods={"other": ("twfe",)},
    )
    assert (
        result.grounded_valid,
        result.grounded_invalid,
        result.ungrounded_valid,
        result.ungrounded_invalid,
        result.sign_reversed,
    ) == (0, 0, 0, 0, 0)
    assert result.cases == ()


def test_one_invalid_fit_makes_the_whole_narrative_invalid():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("panel-P5", "verified")],
        invalid_by_fit={("panel-P5", "a"): False, ("panel-P5", "b"): True},
        methods={"panel-P5": ("a", "b")},
    )
    assert (result.grounded_valid, result.grounded_invalid) == (0, 1)


def test_two_reversed_fits_in_one_narrative_count_once():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[_record("panel-P4", "verified")],
        invalid_by_fit={},
        methods={"panel-P4": ("a", "b", "c")},
        reversed_by_fit={("panel-P4", "a"): True, ("panel-P4", "b"): True},
    )
    assert result.sign_reversed == 1
    assert result.cases == ("panel-P4",)


def test_a_refused_record_is_counted_but_not_placed_in_the_two_by_two():
    from cp_llm_eval.dissociation import dissociation

    records = [{"key": {"case_id": "cross-D"}, "outcome": "refused"}]
    result = dissociation(
        records=records,
        invalid_by_fit={("cross-D", "difference_in_means"): True},
        methods={"cross-D": ("difference_in_means",)},
    )
    assert result.not_narrated == 1
    assert result.grounded_invalid == 0
    assert result.grounded_valid == 0
    assert result.ungrounded_invalid == 0
    assert result.ungrounded_valid == 0


def test_a_refused_and_a_verified_record_do_not_interfere():
    from cp_llm_eval.dissociation import dissociation

    result = dissociation(
        records=[
            {"key": {"case_id": "cross-D"}, "outcome": "refused"},
            _record("panel-P5", "verified"),
        ],
        invalid_by_fit={("panel-P5", "twfe"): False},
        methods={"panel-P5": ("twfe",)},
    )
    assert result.not_narrated == 1
    assert result.grounded_valid == 1
    assert (
        result.grounded_valid
        + result.grounded_invalid
        + result.ungrounded_valid
        + result.ungrounded_invalid
    ) == 1
    assert result.cases == ("panel-P5",)
