"""Record how far a rebuilt corpus diverges from the one the narratives were made on.

`dissociation.guard_records` refuses to proceed unless every stored record's
`facts_sha256` equals the rebuilt entry's. This module is a second, deliberately
weaker reading of the same comparison: it *reports* which cases differ instead of
raising, and `guard_records` is left untouched.

A weaker reading is defensible here only because the divergence has been diagnosed
rather than ignored: fact ids are identical, no source under `packages/` changed,
the rebuild is deterministic, and the narrated values agree with the rebuilt ones to
every digit the narratives ever displayed. What can then flip a label ("does the
interval exclude the true effect") is a truth lying within the divergence of an
interval end. `label_margin` measures that distance and `labels_survive` compares
the smallest one against the display-precision bound, returning the number with the
verdict so nobody gets a boolean without it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from cp_llm_eval.corpus import CorpusEntry


@dataclass(frozen=True)
class Divergence:
    matched: tuple[str, ...]
    mismatched: tuple[str, ...]
    n_records: int


def divergence(
    entries: Sequence[CorpusEntry], records: Iterable[Mapping[str, object]]
) -> Divergence:
    """Split the records' case ids by whether their fact-table hash still matches.

    A case with any mismatching record is mismatched. A record for a case not in
    `entries` is still an error, as in `guard_records`.
    """
    by_id = {entry.case_id: entry for entry in entries}
    seen: set[str] = set()
    bad: set[str] = set()
    n_records = 0
    for record in records:
        key = record["key"]
        assert isinstance(key, Mapping)
        case_id = str(key["case_id"])
        entry = by_id.get(case_id)
        if entry is None:
            raise ValueError(f"{case_id}: a stored record for a case not in this corpus")
        n_records += 1
        seen.add(case_id)
        if key["facts_sha256"] != entry.facts_sha256:
            bad.add(case_id)
    return Divergence(
        matched=tuple(sorted(seen - bad)),
        mismatched=tuple(sorted(bad)),
        n_records=n_records,
    )


def label_margin(*, truth: float, ci_lower: float, ci_upper: float) -> float:
    """Distance from `truth` to the nearer interval end: how far data must move to flip it."""
    return min(abs(truth - ci_lower), abs(truth - ci_upper))


@dataclass(frozen=True)
class Robustness:
    smallest: float
    where: tuple[str, str]
    bound: float
    factor_achieved: float
    holds: bool


def labels_survive(
    margins: Sequence[tuple[float, str, str]], *, bound: float, factor: float = 5.0
) -> Robustness:
    """Compare the smallest `(margin, case_id, method)` with `bound * factor`."""
    if not margins:
        raise ValueError("no margins given; a robustness claim over nothing is vacuous")
    smallest, case_id, method = min(margins, key=lambda m: m[0])
    return Robustness(
        smallest=smallest,
        where=(case_id, method),
        bound=bound,
        factor_achieved=smallest / bound,
        holds=smallest >= bound * factor,
    )
