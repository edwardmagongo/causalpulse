import pytest


def test_the_guard_refuses_a_record_from_another_fact_table(tmp_path):
    from cp_llm_eval import corpus
    from cp_llm_eval.dissociation import guard_records

    entries = corpus.build(corpus.default_cases()[:1], tmp_path / "c", tmp_path)
    record = {"key": {"case_id": entries[0].case_id, "facts_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="fact table"):
        guard_records(entries, [record])
