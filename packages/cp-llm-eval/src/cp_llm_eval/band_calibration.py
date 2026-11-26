"""Score the shipped Causal Validity Score against the simulated truth.

The band's own rendered note says it "scores observable diagnostics, not
truth". This module is the first measurement of how far apart those are.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cp_core.results import BAND_ORDER
from cp_llm.facts import Fact
from cp_llm.render import PLACEHOLDER, format_fact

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
    """A share of fits with its naive Wilson interval and its case-clustered one.

    Both intervals are evidence and both are kept. Neither is uniformly the
    better one: with few events (2 or 3 cases) the normal clustered interval
    can be *narrower* than Wilson (valid-withheld 3/66 gives an upper bound of
    0.094 clustered against 0.125 Wilson). Quote `conservative`, never
    `clustered` alone, unless the clustered interval is the one being studied.
    """

    rate: Rate
    naive: Interval
    clustered: Bound

    @property
    def conservative(self) -> tuple[float, float]:
        """The wider of the two bounds on each side: lower of the lowers, higher of the uppers.

        Wilson ignores that fits within a case are correlated, so it is too
        narrow when cases disagree; the normal clustered interval is too
        narrow when events are few. Taking the outer edge of both is the only
        reading that is not overconfident in either regime.
        """
        return (
            min(self.naive.lower, self.clustered.lower),
            max(self.naive.upper, self.clustered.upper),
        )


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


# Checks whose status is not decided by comparing their emitted statistic with
# their emitted threshold, so a distance between the two is not a decision margin.
NOT_A_THRESHOLD_TEST: Mapping[str, str] = {
    # propensity.py: FAIL on `extreme > 0.10` or `outside > 0.10`, WARN on
    # `extreme > 0.01` or `outside > 0.02`; `outside` is not in the fact table
    # (cross-G: statistic 0.0025 against threshold 0.01, yet FAIL).
    "positivity": "decided on a quantity (share outside common support) the fact table omits",
    # heterogeneity_checks.py: a one-sided test whose WARN means "no
    # heterogeneity detected"; the statistic sits below the threshold by design.
    "calibration_test": "a one-sided detection test, WARN by design when nothing is detected",
}


@dataclass(frozen=True)
class Exposure:
    """How close the numeric checks behind the bands sit to their thresholds."""

    assessed: int
    unassessed: tuple[tuple[str, str, str, str], ...]
    worst: Robustness
    within: tuple[tuple[float, str, str], ...]

    def tally(self) -> dict[str, int]:
        """Assessed, and the unassessed split by reason: nothing is left uncounted."""
        counts: dict[str, int] = {"assessed": self.assessed}
        counts.update(Counter(reason for *_, reason in self.unassessed))
        return counts


def check_distances(
    case_id: str, method: str, values: Mapping[str, object]
) -> tuple[list[tuple[float, float, str, str]], list[tuple[str, str, str, str]]]:
    """Split one fit's checks into `(distance, statistic, case, method/check)` and the unassessable.

    SECONDARY evidence. For a band or status the narratives displayed,
    `narrated_agreement` compares what was narrated with what was rebuilt, which
    is a measurement; this is a bound, and the only tool for facts no narrative
    displayed.

    A check is assessable when its fact table carries a finite, non-zero numeric
    statistic and a numeric threshold, and its status is decided by comparing the
    two (`NOT_A_THRESHOLD_TEST` names the checks that are not). Everything else
    is returned as `(case, method, check, reason)`, never dropped.
    """
    prefix = f"check.{method}."
    names = sorted({k[len(prefix) :].rsplit(".", 1)[0] for k in values if k.startswith(prefix)})
    assessed: list[tuple[float, float, str, str]] = []
    skipped: list[tuple[str, str, str, str]] = []
    for name in names:
        stat = values.get(f"{prefix}{name}.statistic")
        thr = values.get(f"{prefix}{name}.threshold")
        if name in NOT_A_THRESHOLD_TEST:
            why = f"not a threshold test: {NOT_A_THRESHOLD_TEST[name]}"
            skipped.append((case_id, method, name, why))
        elif stat is None or thr is None:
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


def recover_slots(template: str, rendered: str) -> list[tuple[str, str]] | None:
    """The text each `{fact.id}` placeholder held in `rendered`, in order; `None` if misaligned.

    The template's literal text is escaped, each placeholder becomes a lazy
    capture group, and the whole is `re.fullmatch`ed against the rendered
    statement. A repeated placeholder must have captured the same text each time.
    """
    pieces: list[str] = []
    ids: list[str] = []
    last = 0
    for match in PLACEHOLDER.finditer(template):
        pieces.append(re.escape(template[last : match.start()]))
        pieces.append("(.+?)")
        ids.append(match.group(1))
        last = match.end()
    pieces.append(re.escape(template[last:]))
    found = re.fullmatch("".join(pieces), rendered, flags=re.DOTALL)
    if found is None:
        return None
    slots = list(zip(ids, found.groups(), strict=True))
    seen: dict[str, str] = {}
    for fact_id, text in slots:
        if seen.setdefault(fact_id, text) != text:
            return None
    return slots


NARRATED = re.compile(
    r"score\.[a-z0-9_]+\.(?:band|ceiling)|check\.[a-z0-9_]+\.[a-z0-9_]+\.(?:status|statistic|threshold)"
)


@dataclass(frozen=True)
class Agreement:
    """Narrated-versus-rebuilt comparison over every recoverable band, ceiling and check slot."""

    recovered: tuple[tuple[str, str], ...]  # (case_id, fact id), distinct
    disagreements: tuple[tuple[str, str, str, str], ...]  # (case_id, fact id, narrated, rebuilt)
    unaligned: int  # statements whose template did not align with their rendering


def narrated_agreement(
    records: Sequence[Mapping[str, object]], tables: Mapping[str, Mapping[str, Fact]]
) -> Agreement:
    """Compare the value each stored narrative displayed with the rebuilt fact table's.

    `tables` maps case id to `{fact id: Fact}` of the rebuilt corpus. Only
    `verified` records carry an interpretation. A narrated value agrees when it
    equals the rebuilt fact formatted as the renderer formats it, so agreement is
    to the digits the narrative displayed.
    """
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    unaligned = 0
    for record in records:
        interp = record.get("interpretation")
        if record.get("outcome") != "verified" or not isinstance(interp, Mapping):
            continue
        case_id = str(record["key"]["case_id"])  # type: ignore[index]
        narrative, rendered = interp["narrative"], interp["rendered"]
        for section, templates in narrative.items():
            for template, text in zip(templates, rendered[section], strict=True):
                slots = recover_slots(template, text)
                if slots is None:
                    unaligned += 1
                    continue
                for fact_id, shown in slots:
                    if NARRATED.fullmatch(fact_id):
                        seen[(case_id, fact_id)].add(shown)
    bad: list[tuple[str, str, str, str]] = []
    for (case_id, fact_id), shown_values in sorted(seen.items()):
        fact = tables[case_id].get(fact_id)
        rebuilt = format_fact(fact) if fact is not None else "<absent>"
        for shown in sorted(shown_values - {rebuilt}):
            bad.append((case_id, fact_id, shown, rebuilt))
    return Agreement(tuple(sorted(seen)), tuple(bad), unaligned)


_ALPHA = 0.05  # panel_checks._ALPHA, private there; no_anticipation FAILs on p < alpha
_P_TEXT = re.compile(r"\bp = ([0-9.]+)\)")
_HULL_TEXT = re.compile(
    r"\(([-0-9.]+)\) lies (within|outside) .*? range \[([-0-9.]+), ([-0-9.]+)\]"
)


def text_margin(check: str, interpretation: str) -> float | None:
    """The decision margin of a check with no threshold fact, read from its interpretation text.

    `no_anticipation`: `p - 0.05` (negative would be a rejection; printed to 4
    places). `convex_hull`: distance from the treated pre-period mean to the
    nearer edge of the donor range, negative when outside (printed to 3 places).
    `None` when the text carries nothing to read.
    """
    if check == "no_anticipation":
        found = _P_TEXT.search(interpretation)
        return float(found.group(1)) - _ALPHA if found else None
    if check == "convex_hull":
        hull = _HULL_TEXT.search(interpretation)
        if hull is None:
            return None
        value, low, high = float(hull.group(1)), float(hull.group(3)), float(hull.group(4))
        return min(value - low, high - value)
    return None
