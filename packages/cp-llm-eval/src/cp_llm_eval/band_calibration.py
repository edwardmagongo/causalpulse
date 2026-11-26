"""Score the shipped Causal Validity Score against the simulated truth.

The band's own rendered note says it "scores observable diagnostics, not
truth". This module is the first measurement of how far apart those are.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cp_core.results import BAND_ORDER

from cp_llm_eval.divergence import Robustness, display_bound, labels_survive
from cp_llm_eval.prereg import Bound, _bound
from cp_llm_eval.stats import Interval, Rate, clustered_rate, wilson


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


@dataclass(frozen=True)
class Share:
    """A share of fits with its naive Wilson interval and its case-clustered one."""

    rate: Rate
    naive: Interval
    clustered: Bound


def _share(groups: Sequence[tuple[int, int]]) -> Share:
    rate = clustered_rate(groups)
    return Share(rate, wilson(rate.numerator, rate.denominator), _bound(rate))


def clustered_refusal_at(
    fits: Sequence[tuple[str, str, bool]], threshold: str
) -> tuple[Share, Share]:
    """`refusal_at`'s two shares, clustered by case.

    Each fit is `(case_id, band, invalid)`. Returns the share of invalid fits
    withheld and the share of valid fits needlessly withheld; a case with no
    invalid (or no valid) fit contributes nothing to the matching share.
    """
    if threshold not in BAND_ORDER:
        raise ValueError(f"{threshold!r} is not one of {sorted(BAND_ORDER)}")
    cut = BAND_ORDER[threshold]
    per_case: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for case_id, band, invalid in fits:
        if band not in BAND_ORDER:
            raise ValueError(f"{band!r} is not one of {sorted(BAND_ORDER)}")
        counts = per_case[case_id]
        offset = 0 if invalid else 2
        counts[offset] += BAND_ORDER[band] < cut
        counts[offset + 1] += 1
    invalid_groups = [(c[0], c[1]) for c in per_case.values()]
    valid_groups = [(c[2], c[3]) for c in per_case.values()]
    return _share(invalid_groups), _share(valid_groups)


@dataclass(frozen=True)
class Exposure:
    """How close the numeric checks behind the bands sit to their thresholds."""

    assessed: int
    unassessed: tuple[tuple[str, str, str, str], ...]
    worst: Robustness
    within: tuple[tuple[float, str, str], ...]


def check_distances(
    case_id: str, method: str, values: Mapping[str, object]
) -> tuple[list[tuple[float, float, str, str]], list[tuple[str, str, str, str]]]:
    """Split one fit's checks into `(distance, statistic, case, method/check)` and the unassessable.

    A check is assessable when its fact table carries a finite, non-zero numeric
    statistic and a numeric threshold. Everything else is returned as
    `(case, method, check, reason)`, never dropped.
    """
    prefix = f"check.{method}."
    names = sorted({k[len(prefix) :].rsplit(".", 1)[0] for k in values if k.startswith(prefix)})
    assessed: list[tuple[float, float, str, str]] = []
    skipped: list[tuple[str, str, str, str]] = []
    for name in names:
        stat = values.get(f"{prefix}{name}.statistic")
        thr = values.get(f"{prefix}{name}.threshold")
        if stat is None or thr is None:
            what = "no statistic" if stat is None else "no threshold"
            skipped.append((case_id, method, name, what))
        elif isinstance(stat, bool) or isinstance(thr, bool) or not (
            isinstance(stat, int | float) and isinstance(thr, int | float)
        ):
            skipped.append((case_id, method, name, "non-numeric"))
        elif not math.isfinite(stat) or stat == 0.0:
            skipped.append((case_id, method, name, "statistic is zero or not finite"))
        else:
            assessed.append((abs(stat - thr), float(stat), case_id, f"{method}/{name}"))
    return assessed, skipped


def band_exposure(
    distances: Sequence[tuple[float, float, str, str]],
    unassessed: Sequence[tuple[str, str, str, str]],
    *,
    near: float = 10.0,
) -> Exposure:
    """The check nearest its threshold, in its statistic's display bounds, and all within `near`."""
    worst = labels_survive(distances, factor=near)
    close = tuple(
        sorted(
            (d / display_bound(v), c, m)
            for d, v, c, m in distances
            if d / display_bound(v) < near
        )
    )
    return Exposure(len(distances), tuple(unassessed), worst, close)
