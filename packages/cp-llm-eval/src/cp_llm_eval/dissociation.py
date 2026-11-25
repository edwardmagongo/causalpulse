"""Join oracle labels to the narratives that were written about them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from cp_llm_eval.corpus import CorpusEntry, check_facts_match


def guard_records(
    entries: Sequence[CorpusEntry], records: Iterable[Mapping[str, object]]
) -> None:
    """Refuse unless every record was made from one of `entries`'s fact tables.

    A rebuilt corpus that differs anywhere means the stored narratives were
    written about different numbers, and any analysis built on these records would
    be describing a corpus that no longer exists. This runs before anything else.
    """
    by_id = {entry.case_id: entry for entry in entries}
    for record in records:
        key = record["key"]
        assert isinstance(key, Mapping)
        case_id = key["case_id"]
        entry = by_id.get(str(case_id))
        if entry is None:
            raise ValueError(f"{case_id}: a stored record for a case not in this corpus")
        check_facts_match(record, entry)
