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
