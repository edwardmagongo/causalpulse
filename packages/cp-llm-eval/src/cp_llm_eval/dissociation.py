"""Join oracle labels to the narratives that were written about them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Dissociation:
    grounded_valid: int
    grounded_invalid: int
    ungrounded_valid: int
    ungrounded_invalid: int
    sign_reversed: int
    not_narrated: int
    cases: tuple[str, ...]


def _require_label(
    fit: tuple[str, str], labels: Mapping[tuple[str, str], bool], name: str
) -> None:
    if fit not in labels:
        raise ValueError(
            f"fit {fit!r} is listed in methods but has no entry in {name}; "
            "an unlabelled fit cannot be assumed valid"
        )


def dissociation(
    *,
    records: Sequence[Mapping[str, object]],
    invalid_by_fit: Mapping[tuple[str, str], bool],
    methods: Mapping[str, tuple[str, ...]],
    reversed_by_fit: Mapping[tuple[str, str], bool] | None = None,
) -> Dissociation:
    """The 2x2 of provenance against validity, over narratives.

    A narrative is grounded when its record's outcome is "verified" and ungrounded
    when it is "unverified" (the control arm, which runs without a verifier). It is
    invalid when ANY fit it narrates is invalid, since it asserts all of them; the
    sign-reversal count follows the same any-fit rule, once per narrative. A case
    with no fits in `methods` contributes to no cell.

    A record with any other outcome (in practice "refused") is excluded from the
    2x2 because the verifier declined, so no narrative was produced and there is
    nothing to judge as valid or invalid. It is still counted in `not_narrated`,
    so the denominators add up to every stored record. The measured store holds
    exactly one such record, in the baseline arm. A refused record is counted in
    `not_narrated` once, whether or not its case has fits in `methods`; it is
    never also counted in a cell.

    Every fit listed in `methods` for a counted case must be labelled in
    `invalid_by_fit`, and in `reversed_by_fit` when that mapping is passed; a
    missing label raises ValueError rather than being read as valid. When
    `reversed_by_fit` is None no reversal information was offered and
    `sign_reversed` stays zero.
    """
    grounded_valid = grounded_invalid = ungrounded_valid = ungrounded_invalid = 0
    reversals = 0
    not_narrated = 0
    counted: set[str] = set()
    for record in records:
        key = record["key"]
        assert isinstance(key, Mapping)
        case_id = str(key["case_id"])
        outcome = record["outcome"]
        if outcome not in ("verified", "unverified"):
            not_narrated += 1
            continue
        fits = [(case_id, method) for method in methods.get(case_id, ())]
        if not fits:
            continue
        for fit in fits:
            _require_label(fit, invalid_by_fit, "invalid_by_fit")
            if reversed_by_fit is not None:
                _require_label(fit, reversed_by_fit, "reversed_by_fit")
        invalid = any(invalid_by_fit[fit] for fit in fits)
        if outcome == "verified":
            if invalid:
                grounded_invalid += 1
            else:
                grounded_valid += 1
        else:
            if invalid:
                ungrounded_invalid += 1
            else:
                ungrounded_valid += 1
        if reversed_by_fit is not None and any(reversed_by_fit[fit] for fit in fits):
            reversals += 1
        counted.add(case_id)
    return Dissociation(
        grounded_valid=grounded_valid,
        grounded_invalid=grounded_invalid,
        ungrounded_valid=ungrounded_valid,
        ungrounded_invalid=ungrounded_invalid,
        sign_reversed=reversals,
        not_narrated=not_narrated,
        cases=tuple(sorted(counted)),
    )
