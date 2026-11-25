"""Score the shipped Causal Validity Score against the simulated truth.

The band's own rendered note says it "scores observable diagnostics, not
truth". This module is the first measurement of how far apart those are.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cp_core.results import BAND_ORDER


@dataclass(frozen=True)
class BandTable:
    rows: tuple[tuple[str, int, int], ...]


def band_table(fits: Sequence[tuple[str, bool]]) -> BandTable:
    """Count invalid and valid fits in each band."""
    counts: dict[str, list[int]] = {band: [0, 0] for band in BAND_ORDER}
    for band, invalid in fits:
        if band not in counts:
            raise ValueError(f"{band!r} is not one of {sorted(BAND_ORDER)}")
        counts[band][0 if invalid else 1] += 1
    ordered = sorted(counts, key=lambda b: BAND_ORDER[b])
    return BandTable(rows=tuple((b, counts[b][0], counts[b][1]) for b in ordered))


def refusal_at(table: BandTable, threshold: str) -> tuple[int, int, int, int]:
    """Treat "withhold anything below `threshold`" as a refusal rule."""
    if threshold not in BAND_ORDER:
        raise ValueError(f"{threshold!r} is not one of {sorted(BAND_ORDER)}")
    cut = BAND_ORDER[threshold]
    withheld = [0, 0]
    asserted = [0, 0]
    for band, invalid, valid in table.rows:
        bucket = withheld if BAND_ORDER[band] < cut else asserted
        bucket[0] += invalid
        bucket[1] += valid
    return withheld[0], withheld[1], asserted[0], asserted[1]
