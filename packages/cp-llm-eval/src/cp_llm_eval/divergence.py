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
the smallest one, in units of its own value's display bound, returning the number with the
verdict so nobody gets a boolean without it.
"""

from __future__ import annotations

import math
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

    A case with both matching and mismatching records is classed as mismatched, the
    conservative reading. A record for a case not in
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


# `cp_llm.render.format_fact` prints a "number" fact as `_significant(value, 4)`.
# Kept in step with that call by `test_display_digits_match_the_renderer`.
_DISPLAY_DIGITS = 4


def display_bound(value: float) -> float:
    """Half the last significant digit the renderer prints for `value`.

    `cp_llm.render.format_fact` renders a number as `_significant(value, 4)`,
    four significant figures, so a narrated value pins the true one only to
    within half of its last printed digit -- a bound proportional to the
    value's magnitude, not a constant.
    """
    if not math.isfinite(value) or value == 0.0:
        raise ValueError(f"no display bound for {value!r}: need a finite, non-zero value")
    # Just below a decade (9.99996) the renderer rounds up to "10", one digit wider
    # than this bound assumes: the bound is then tighter than the printed precision,
    # which errs on the safe side.
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - (_DISPLAY_DIGITS - 1))


@dataclass(frozen=True)
class Robustness:
    """The fit closest to flipping, by margin measured in its own display bounds."""

    smallest_factor: float
    where: tuple[str, str]
    margin: float
    bound: float
    required_factor: float
    holds: bool


def labels_survive(
    margins: Sequence[tuple[float, float, str, str]], *, factor: float
) -> Robustness:
    """Find the fit with the smallest `margin / display_bound(value)`.

    Each item is `(margin, value, case_id, method)`, `value` being the interval end
    the margin was measured to. The worst fit is the one with the smallest factor,
    which is not necessarily the one with the smallest margin.
    """
    if not margins:
        raise ValueError("no margins given; a robustness claim over nothing is vacuous")
    if not factor > 0:
        raise ValueError(f"factor must be positive, got {factor!r}")
    worst: tuple[float, float, float, str, str] | None = None
    for margin, value, case_id, method in margins:
        bound = display_bound(value)
        achieved = margin / bound
        if worst is None or achieved < worst[0]:
            worst = (achieved, margin, bound, case_id, method)
    assert worst is not None
    achieved, margin, bound, case_id, method = worst
    return Robustness(
        smallest_factor=achieved,
        where=(case_id, method),
        margin=margin,
        bound=bound,
        required_factor=factor,
        holds=achieved >= factor,
    )
