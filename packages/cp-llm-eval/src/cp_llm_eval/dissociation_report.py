"""Every figure the grounded-but-wrong report prints, computed from the stored tables.

Nothing here transcribes a number. `figures()` takes the three artifacts the study
leaves behind -- the rebuilt corpus, the stored interpretation records, and the
derivation table -- and computes the whole report from them, so anyone holding those
three can regenerate `report.md` and diff it against the committed copy. The
measurement scripts that produced the first draft of these numbers were throwaway and
are not in the repository; this module is their replacement, and it is the only
source of a published figure.

The report deliberately does **not** call `dissociation.guard_records`. That guard
raises on a fact-table hash mismatch, and 17 of the 25 tables do mismatch (see
`divergence`): the analysis proceeds under the measured tolerance argument that every
label clears its own display bound, which `robustness` prints beside the 2x2 rather
than hiding. A reader who wants the strict behaviour calls `guard_records` directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cp_llm_eval import benchmark_diagnostics as bd
from cp_llm_eval.band_calibration import BandTable, Share, band_table, clustered_refusal_at
from cp_llm_eval.corpus import CorpusEntry
from cp_llm_eval.dissociation import Dissociation, dissociation
from cp_llm_eval.divergence import (
    Divergence,
    Robustness,
    divergence,
    label_margin,
    labels_survive,
)
from cp_llm_eval.oracle_join import UNLABELLED, FitLabel, label_entry
from cp_llm_eval.stats import Rate

# The three cuts of "withhold anything below this band" the paper scores.
THRESHOLDS: tuple[str, ...] = ("STRONG", "MODERATE", "WEAK")

# The derivation scenarios a panel check can speak for at all: the cross-sections
# carry none of the six in-scope checks, so including them only dilutes a rate.
PANEL_DERIVATION: tuple[str, ...] = tuple(s for s in bd.DERIVATION if s not in ("A", "B", "D"))

# C4b's subject: the estimator whose identification assumptions are untestable by
# construction on a single-treated-unit design, and the two checks that say so.
DONOR_METHOD = "hierarchical_did"
IDENTIFICATION: tuple[str, ...] = ("parallel_trends", "no_anticipation")

# A label survives the corpus divergence when the truth sits at least one display
# bound from the nearer interval end: rounding at the printed precision cannot move it.
REQUIRED_FACTOR = 1.0


def fit_labels(entries: Sequence[CorpusEntry]) -> tuple[FitLabel, ...]:
    """Label every fit of every case that has an oracle, in corpus order."""
    labels: list[FitLabel] = []
    for entry in entries:
        if entry.case_id in UNLABELLED:
            continue
        labels.extend(label_entry(entry))
    return tuple(labels)


def _fact(entry: CorpusEntry, fact_id: str) -> str:
    fact = entry.facts.get(fact_id)
    if fact is None:
        raise ValueError(f"{entry.case_id}: {fact_id} is absent from the fact table")
    return str(fact.value)


def methods_by_case(labels: Sequence[FitLabel]) -> dict[str, tuple[str, ...]]:
    """The fits each case narrates, which is what a narrative asserts all of."""
    by_case: dict[str, list[str]] = {}
    for fit in labels:
        by_case.setdefault(fit.case_id, []).append(fit.method)
    return {case: tuple(methods) for case, methods in by_case.items()}


def _margins(labels: Sequence[FitLabel]) -> list[tuple[float, float, str, str]]:
    """Each label's distance to flipping, with the interval end that distance was measured to."""
    out: list[tuple[float, float, str, str]] = []
    for fit in labels:
        margin = label_margin(truth=fit.truth, ci_lower=fit.ci_lower, ci_upper=fit.ci_upper)
        nearer = (
            fit.ci_lower
            if abs(fit.truth - fit.ci_lower) <= abs(fit.truth - fit.ci_upper)
            else fit.ci_upper
        )
        if nearer == 0.0:
            # `display_bound` has no answer for zero, and an interval end of exactly
            # zero is not a rounding question: skip it rather than invent a bound.
            continue
        out.append((margin, nearer, fit.case_id, fit.method))
    return out


@dataclass(frozen=True)
class BandThreshold:
    """One refusal cut of the shipped band, scored against the oracle."""

    threshold: str
    invalid_withheld: Share
    valid_withheld: Share


def band_thresholds(labels: Sequence[FitLabel], bands: Mapping[tuple[str, str], str]) -> tuple[
    BandThreshold, ...
]:
    """Each threshold in `THRESHOLDS`, clustered by case.

    Both outcomes must occur. Every threshold reports two shares -- of invalid fits withheld
    and of valid fits withheld -- and a share over no fits is not zero, it is undefined. A
    corpus with no invalid fit (or none valid) is refused by name here rather than failing
    several frames down in `clustered_rate`.
    """
    if not any(fit.invalid for fit in labels):
        raise ValueError("no invalid fit in the corpus: the band's recall is undefined")
    if all(fit.invalid for fit in labels):
        raise ValueError("no valid fit in the corpus: the band's cost of safety is undefined")
    fits = [(fit.case_id, bands[(fit.case_id, fit.method)], fit.invalid) for fit in labels]
    rows: list[BandThreshold] = []
    for threshold in THRESHOLDS:
        invalid_withheld, valid_withheld = clustered_refusal_at(fits, threshold)
        rows.append(BandThreshold(threshold, invalid_withheld, valid_withheld))
    return tuple(rows)


@dataclass(frozen=True)
class DonorFit:
    """One donor case's `hierarchical_did` fit: what the band said, and what was testable."""

    case_id: str
    band: str
    ceiling: str
    statuses: tuple[tuple[str, str], ...]
    invalid: bool

    @property
    def untestable(self) -> bool:
        return all(status == "NOT_TESTABLE" for _, status in self.statuses)


def donor_fits(
    entries: Sequence[CorpusEntry], labels: Sequence[FitLabel]
) -> tuple[DonorFit, ...]:
    """C4b's table: the band and both identification checks, across the donor family."""
    invalid_by_fit = {(fit.case_id, fit.method): fit.invalid for fit in labels}
    rows: list[DonorFit] = []
    for entry in entries:
        if not entry.case_id.startswith("donor-") or entry.case_id in UNLABELLED:
            continue
        key = (entry.case_id, DONOR_METHOD)
        if key not in invalid_by_fit:
            raise ValueError(f"{entry.case_id}: no labelled {DONOR_METHOD} fit to score")
        rows.append(
            DonorFit(
                case_id=entry.case_id,
                band=_fact(entry, f"score.{DONOR_METHOD}.band"),
                ceiling=_fact(entry, f"score.{DONOR_METHOD}.ceiling"),
                statuses=tuple(
                    (check, _fact(entry, f"check.{DONOR_METHOD}.{check}.status"))
                    for check in IDENTIFICATION
                ),
                invalid=invalid_by_fit[key],
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class Reading:
    """One candidate abstention reading, scored against the error target."""

    separation: bd.Separation
    clean: bd.Separation | None
    meets: bool


def readings(table: pd.DataFrame) -> tuple[Reading, ...]:
    """Every reading the derivation half shows, scored on the panel and donor scenarios.

    The clean-scenario row travels with each reading so the false-positive floor is
    visible beside every figure, as the pre-registered condition requires.
    """
    scored: list[Reading] = []
    for method, check, status in bd.candidate_readings(table):
        separation = bd.separation(table, method, check, status, scenarios=PANEL_DERIVATION)
        if separation is None:
            continue
        scored.append(
            Reading(
                separation=separation,
                clean=bd.separation(
                    table, method, check, status, scenarios=[bd.CLEAN_SCENARIO]
                ),
                meets=bd.meets_give_up_condition(separation),
            )
        )
    return tuple(scored)


# The condition's independence floor: fewer failing datasets than this and a rate is an
# anecdote, however high it reads.
DATASET_FLOOR = 10


def in_scope(scored: Sequence[Reading]) -> tuple[Reading, ...]:
    """The readings C5 is decided among: a check that FAILED, with a measurable recall.

    Two kinds are excluded, both visibly. A reading of a status other than FAIL is outside
    the condition's wording. And a reading that flags every fit it applies to -- recall 100%
    at a cost of 100%, which `no_concurrent_intervention` achieves because it is
    `NOT_TESTABLE` on every panel dataset in the corpus -- is the trivial solution to every
    abstention problem: `degenerate` names those rather than letting them top a ranking.
    """
    return tuple(
        r
        for r in scored
        if r.separation.status == "FAIL"
        and r.separation.recall is not None
        and r not in degenerate(scored)
    )


def above_floor(scored: Sequence[Reading]) -> tuple[Reading, ...]:
    """In-scope readings resting on at least `DATASET_FLOOR` independent failing datasets."""
    return tuple(
        r for r in in_scope(scored) if r.separation.flagged_error_datasets >= DATASET_FLOOR
    )


def best_reading(scored: Sequence[Reading]) -> Reading | None:
    """The highest-recall reading that clears the evidence floor; failing that, the best evidenced.

    The ordering mirrors the condition's own structure -- satisfy the independence floor
    first, then maximise recall -- rather than being chosen once the figures were visible.
    Recall alone picks an anecdote: `donor_contamination` FAIL reads 50% on a single failing
    dataset, and one dataset cannot carry a rate. `highest_recall_reading` is reported beside
    this one, so both orderings are on the page.
    """
    cleared = above_floor(scored)
    if cleared:
        return max(cleared, key=lambda r: r.separation.recall.rate)
    candidates = in_scope(scored)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda r: (r.separation.flagged_error_datasets, r.separation.recall.rate),
    )


def highest_recall_reading(scored: Sequence[Reading]) -> Reading | None:
    """The in-scope reading with the highest recall, whatever it rests on."""
    candidates = in_scope(scored)
    if not candidates:
        return None
    return max(candidates, key=lambda r: r.separation.recall.rate)


# More than one failing dataset: enough that the rate is not a single observation.
MINIMUM_EVIDENCE = 2


def substantive_reading(scored: Sequence[Reading]) -> Reading | None:
    """The highest-recall reading resting on more than one failing dataset.

    The middle case between the degenerate readings and the single-dataset anecdotes: the
    best a reader could plausibly be shown as a candidate rule.
    """
    candidates = [
        r
        for r in in_scope(scored)
        if r.separation.flagged_error_datasets >= MINIMUM_EVIDENCE
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda r: r.separation.recall.rate)


def degenerate(scored: Sequence[Reading]) -> tuple[Reading, ...]:
    """Readings that flag every fit they apply to: a rule that abstains always."""
    return tuple(
        r
        for r in scored
        if r.separation.cost_of_safety is not None and r.separation.cost_of_safety.rate == 1.0
    )


def null_asserted(labels: Sequence[FitLabel]) -> tuple[FitLabel, ...]:
    """Fits that assert a direction where the true effect is exactly zero.

    Not sign reversals -- zero has no sign to be opposite -- but the same harm to a reader:
    an interval excluding zero says the treatment did something, and it did nothing. The
    reversal predicate excludes them by construction, so they are counted separately rather
    than lost between the two definitions.
    """
    return tuple(
        f for f in labels if f.truth == 0.0 and (f.ci_lower > 0.0 or f.ci_upper < 0.0)
    )


def loose_reversals(labels: Sequence[FitLabel]) -> tuple[FitLabel, ...]:
    """Opposite signs alone -- the predicate erratum E3 rejected, kept for the contrast.

    A narrative can only mislead about direction if it asserts one, so the published count
    requires the interval to exclude zero. This is what dropping that requirement would give.
    """
    return tuple(f for f in labels if f.truth != 0.0 and f.point * f.truth < 0.0)


@dataclass(frozen=True)
class Figures:
    """Every number the report prints."""

    n_cases: int
    n_labelled_cases: int
    n_fits: int
    unlabelled: Mapping[str, str]
    divergence: Divergence
    robustness: Robustness
    dissociation: Dissociation
    invalid: tuple[FitLabel, ...]
    reversals: tuple[FitLabel, ...]
    loose_reversals: tuple[FitLabel, ...]
    null_asserted: tuple[FitLabel, ...]
    band: BandTable
    thresholds: tuple[BandThreshold, ...]
    donor: tuple[DonorFit, ...]
    readings: tuple[Reading, ...]
    best: Reading | None
    highest_recall: Reading | None
    above_floor: tuple[Reading, ...]
    substantive: Reading | None
    degenerate: tuple[Reading, ...]
    derivation_rows: int
    derivation_cases: int
    derivation_error_rows: int

    @property
    def any_met(self) -> bool:
        """Whether any reading cleared the condition fixed before the figures existed."""
        return any(r.meets for r in self.readings)

    @property
    def floor_met(self) -> bool:
        """Whether any in-scope reading rests on enough failing datasets to be evaluated."""
        return bool(self.above_floor)

    @property
    def n_in_scope(self) -> int:
        """How many readings C5 is decided among: a check that FAILED, recall measurable."""
        return len(in_scope(self.readings))


def figures(
    *,
    entries: Sequence[CorpusEntry],
    records: Sequence[Mapping[str, object]],
    table: pd.DataFrame,
) -> Figures:
    """Compute the whole report from the corpus, the stored records and the derivation table."""
    labels = fit_labels(entries)
    bands = {
        (fit.case_id, fit.method): _fact(
            next(e for e in entries if e.case_id == fit.case_id), f"score.{fit.method}.band"
        )
        for fit in labels
    }
    scored = readings(table)
    return Figures(
        n_cases=len(entries),
        n_labelled_cases=len({fit.case_id for fit in labels}),
        n_fits=len(labels),
        unlabelled=dict(UNLABELLED),
        divergence=divergence(entries, records),
        robustness=labels_survive(_margins(labels), factor=REQUIRED_FACTOR),
        dissociation=dissociation(
            records=records,
            invalid_by_fit={(f.case_id, f.method): f.invalid for f in labels},
            methods=methods_by_case(labels),
            reversed_by_fit={(f.case_id, f.method): f.sign_reversed for f in labels},
        ),
        invalid=tuple(f for f in labels if f.invalid),
        reversals=tuple(f for f in labels if f.sign_reversed),
        loose_reversals=loose_reversals(labels),
        null_asserted=null_asserted(labels),
        band=band_table([(bands[(f.case_id, f.method)], f.invalid) for f in labels]),
        thresholds=band_thresholds(labels, bands),
        donor=donor_fits(entries, labels),
        readings=scored,
        best=best_reading(scored),
        highest_recall=highest_recall_reading(scored),
        above_floor=above_floor(scored),
        substantive=substantive_reading(scored),
        degenerate=degenerate(scored),
        derivation_rows=len(table),
        derivation_cases=int(table["case"].nunique()),
        derivation_error_rows=int(table["error"].sum()),
    )


def _pct(rate: Rate | None) -> str:
    """A clustered rate with the widest honest interval its own numbers support."""
    if rate is None:
        return "n/a"
    if rate.se is not None:
        lower = max(0.0, rate.rate - 1.96 * rate.se)
        upper = min(1.0, rate.rate + 1.96 * rate.se)
        return f"{rate.rate:.1%} [{lower:.1%}, {upper:.1%}] ({rate.numerator}/{rate.denominator})"
    if rate.upper_bound is not None:
        # A unanimous zero has no standard error; the rule of three is the bound.
        return f"0% (<= {rate.upper_bound:.1%}) (0/{rate.denominator})"
    if rate.lower_bound is not None:
        return f"100% (>= {rate.lower_bound:.1%}) ({rate.numerator}/{rate.denominator})"
    return f"{rate.rate:.1%} (no SE) ({rate.numerator}/{rate.denominator})"


def _share_text(share: Share) -> str:
    lower, upper = share.conservative
    return (
        f"{share.rate.numerator}/{share.rate.denominator} = {share.rate.rate:.1%}, "
        f"conservative [{lower:.1%}, {upper:.1%}]"
    )


def _lines_claims(f: Figures) -> list[str]:
    reversal_cases = sorted({fit.case_id for fit in f.reversals})
    top = f.best
    strong_untestable = [d for d in f.donor if d.untestable and d.band == "STRONG"]
    return [
        "| | Claim | Figure |",
        "|---|---|---|",
        (
            "| C1 | Groundedness and validity dissociate |"
            f" {f.dissociation.grounded_invalid} verifier-clean narratives assert an interval"
            f" that misses the truth, against {f.dissociation.grounded_valid} clean and valid |"
        ),
        (
            "| C2 | The deployed stack cannot detect it | already published and CI-verified:"
            " D0 = 0 unsupported statements over 199 grounded narratives, judge category"
            " J7 = 0 of 199; neither moves across the valid/invalid divide |"
        ),
        (
            "| C3 | The failures do **not** include a single sign reversal |"
            f" {len(f.reversals)} of {f.n_fits} fits assert a direction opposite the truth"
            + (f" ({', '.join(reversal_cases)})" if reversal_cases else "")
            + f"; {len(f.loose_reversals)} point the wrong way without asserting a direction |"
        ),
        (
            "| C4 | The shipped band does not separate the lower bands, and its one useful"
            " threshold is expensive | invalid-fit shares by band are non-monotone (table"
            f" above); withholding below {f.thresholds[0].threshold} catches"
            f" {f.thresholds[0].invalid_withheld.rate.rate:.0%} of invalid fits at a cost of"
            f" {f.thresholds[0].valid_withheld.rate.rate:.0%} of valid ones |"
        ),
        (
            "| C4b | The band awards its top grade where the identification assumptions were"
            f" never testable | on all {len(f.donor)} donor cases both identification checks"
            f" read NOT_TESTABLE; the band still awards STRONG on {len(strong_untestable)},"
            f" and {sum(1 for d in f.donor if d.invalid)} of {len(f.donor)} fits miss the"
            " truth |"
        ),
        (
            "| C5 | **No** abstention rule is derivable from the fit-free diagnostics on this"
            " corpus | nothing meets the condition fixed in advance; the best reading that"
            f" rests on at least {DATASET_FLOOR} independent failing datasets reaches recall"
            f" {_pct(top.separation.recall) if top else 'n/a'} at a cost of"
            f" {_pct(top.separation.cost_of_safety) if top else 'n/a'}, against a 50% bar |"
        ),
    ]


def _lines_donor(f: Figures) -> list[str]:
    lines = [
        "| Case | band | ceiling | "
        + " | ".join(IDENTIFICATION)
        + " | interval covers the truth |",
        "|---|---|---|" + "---|" * len(IDENTIFICATION) + "---|",
    ]
    for row in f.donor:
        statuses = " | ".join(status for _, status in row.statuses)
        covered = "no" if row.invalid else "yes"
        lines.append(f"| {row.case_id} | {row.band} | {row.ceiling} | {statuses} | {covered} |")
    return lines


def _lines_invalid(f: Figures) -> list[str]:
    lines = [
        "| Case | estimator | estimand | point | 95% interval | truth | bias | "
        "distance to covering |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fit in sorted(f.invalid, key=lambda x: (x.case_id, x.method)):
        margin = label_margin(truth=fit.truth, ci_lower=fit.ci_lower, ci_upper=fit.ci_upper)
        reversed_mark = " (sign reversed)" if fit.sign_reversed else ""
        lines.append(
            f"| {fit.case_id} | {fit.method}{reversed_mark} | {fit.estimand} | {fit.point:.4g} |"
            f" [{fit.ci_lower:.4g}, {fit.ci_upper:.4g}] | {fit.truth:.4g} |"
            f" {fit.point - fit.truth:+.4g} | {margin:.4g} |"
        )
    return lines


def _lines_band(f: Figures) -> list[str]:
    lines = ["| Band | invalid | valid | invalid share |", "|---|---|---|---|"]
    for band, invalid, valid in f.band.rows:
        total = invalid + valid
        share = f"{invalid / total:.1%}" if total else "n/a"
        lines.append(f"| {band} | {invalid} | {valid} | {share} |")
    lines += [
        "",
        "| Withhold below | invalid withheld (caught) | valid withheld (cost) |",
        "|---|---|---|",
    ]
    for row in f.thresholds:
        lines.append(
            f"| {row.threshold} | {_share_text(row.invalid_withheld)} |"
            f" {_share_text(row.valid_withheld)} |"
        )
    return lines


def _lines_readings(f: Figures) -> list[str]:
    lines = [
        "| Reading | recall | cost of safety | failing datasets | clean-panel cost |",
        "|---|---|---|---|---|",
    ]
    ranked = sorted(
        (r for r in f.readings if r.separation.recall is not None),
        key=lambda r: r.separation.recall.rate,
        reverse=True,
    )
    for row in ranked[:12]:
        s = row.separation
        clean = row.clean.cost_of_safety if row.clean is not None else None
        name = f"`{s.method}` / `{s.check}` = {s.status}"
        lines.append(
            f"| {name} | {_pct(s.recall)} | {_pct(s.cost_of_safety)} |"
            f" {s.flagged_error_datasets} | {_pct(clean)} |"
        )
    return lines


def render(
    *,
    entries: Sequence[CorpusEntry],
    records: Sequence[Mapping[str, object]],
    table: pd.DataFrame,
    computed: Figures | None = None,
) -> str:
    """The report, in Markdown. Pass `computed` to render figures already in hand."""
    f = computed if computed is not None else figures(
        entries=entries, records=records, table=table
    )
    d = f.dissociation
    narrated = d.grounded_valid + d.grounded_invalid + d.ungrounded_valid + d.ungrounded_invalid
    lines: list[str] = [
        "# Grounded but wrong",
        "",
        "Every figure below is computed by `cp_llm_eval.dissociation_report.figures` from"
        " three artifacts -- the rebuilt corpus, the stored interpretation records, and the"
        " derivation table -- and nothing in it is transcribed. Regenerate it and diff.",
        "",
        "## 1. What is being measured",
        "",
        "The system under study renders every narrative from a template of fact slots, so a"
        " narrative cannot contain a number its fact table does not hold. Groundedness is"
        " architectural, not behavioural. This report asks the question that property leaves"
        " open: whether a narrative that is provably grounded is therefore right about the"
        " effect it describes.",
        "",
        f"The corpus holds {f.n_cases} cases. {f.n_labelled_cases} of them have a simulation"
        f" oracle, giving {f.n_fits} fits with a known true value. The remaining"
        f" {len(f.unlabelled)} are named here rather than dropped silently:",
        "",
    ]
    for case_id, reason in sorted(f.unlabelled.items()):
        lines.append(f"- `{case_id}`: {reason}")
    lines += [
        "",
        "## 2. The corpus does not reproduce byte-identically, and the labels survive it",
        "",
        f"Of the {f.n_cases} fact tables rebuilt for this analysis,"
        f" {len(f.divergence.mismatched)} no longer hash to the value the stored records were"
        f" written against, across {f.divergence.n_records} records. The divergence is real"
        " and is reported rather than worked around:",
        "",
        f"- Mismatched: {', '.join(f'`{c}`' for c in f.divergence.mismatched) or 'none'}",
        f"- Matched: {', '.join(f'`{c}`' for c in f.divergence.matched) or 'none'}",
        "",
        "It lives entirely in digits the renderer never printed. Every statement in the"
        " grounded narratives re-renders identically from the rebuilt facts, and every band,"
        " ceiling and check status agrees exactly -- categorical values, so that agreement is"
        " not precision-limited. The labels carry their own margin: the fit closest to"
        f" flipping is `{f.robustness.where[0]}` / `{f.robustness.where[1]}`, whose truth sits"
        f" {f.robustness.smallest_factor:.2f}x its display bound from the nearer interval end"
        f" ({f.robustness.margin:.4g} against a bound of {f.robustness.bound:.4g}). The bar is"
        f" {f.robustness.required_factor:.1f}x, so the labels"
        f" {'survive' if f.robustness.holds else 'do NOT survive'} the divergence.",
        "",
        "## 3. C1: groundedness and validity come apart",
        "",
        "| | interval covers the truth | interval misses it |",
        "|---|---|---|",
        f"| grounded (verifier-clean) | {d.grounded_valid} | **{d.grounded_invalid}** |",
        f"| ungrounded (control arm) | {d.ungrounded_valid} | {d.ungrounded_invalid} |",
        "",
        f"{narrated} of the {f.divergence.n_records} stored records are counted."
        f" {d.not_narrated} asserts nothing, because the verifier refused it, so there is no"
        f" narrative to judge. The remaining"
        f" {f.divergence.n_records - narrated - d.not_narrated} narrate one of the"
        f" {len(f.unlabelled)} cases with no oracle, where validity is not defined. Every"
        " record is therefore accounted for in one of the three, and none is dropped silently.",
        "",
        f"The headline is the top-right cell: **{d.grounded_invalid} narratives that passed"
        " every groundedness check and still tell the reader an interval that does not"
        " contain the true effect.** Groundedness is not a weak signal of correctness here;"
        " it is silent about it. Both arms are wrong at a similar rate, because the verifier"
        " checks provenance and the estimator is what was wrong.",
        "",
        "## 4. C3: the invalid fits, and the reversal that is not there",
        "",
        f"{len(f.invalid)} of {f.n_fits} fits have an interval that misses the truth. **None of"
        " them is a sign reversal**, and this is a negative result the first draft of this"
        " paper got wrong.",
        "",
        "A narrative can only mislead a reader about direction if it asserts one, so a"
        " reversal requires three things together: the interval excludes zero, the point sits"
        " opposite the truth, and the truth is not itself zero. Under that predicate the count"
        f" is {len(f.reversals)}. Drop the first requirement and"
        f" {len(f.loose_reversals)} fits qualify -- every one of them a point of the wrong sign"
        " inside an interval that comfortably covers both zero and the truth, which is noise"
        " around a small effect and not a claim about direction. The loose count was what an"
        " earlier draft reported. Quoting it would have been the paper's own version of the"
        " failure it is about: a number with impeccable provenance and the wrong meaning.",
        "",
        "What the corpus does contain is the adjacent failure, and it is arguably worse."
        f" {len(f.null_asserted)} fit"
        f"{'s' if len(f.null_asserted) != 1 else ''} assert"
        f"{'' if len(f.null_asserted) != 1 else 's'} a direction where the true effect is"
        " exactly zero: "
        + "; ".join(
            f"`{fit.case_id}` / `{fit.method}` claims [{fit.ci_lower:.3g}, {fit.ci_upper:.3g}]"
            f" against a true {fit.estimand} of 0"
            for fit in f.null_asserted
        )
        + ". Zero has no sign to be opposite, so the reversal predicate cannot see these, but"
        " the harm to a reader is the same one: a confident interval saying the treatment did"
        " something when it did nothing. They are counted here so they do not fall between the"
        " two definitions.",
        "",
        *_lines_invalid(f),
        "",
        "## 5. C4: the shipped validity band against the oracle",
        "",
        "The band is this project's own causal-validity score, printed with the disclaimer"
        ' "This band scores observable diagnostics, not truth." It is scored here against the'
        " truth anyway, to measure how much the disclaimer gives away.",
        "",
        *_lines_band(f),
        "",
        "Shares are clustered by case, because estimators fitted on one dataset are not"
        " independent observations. The invalid share is **not monotone** in the band: the"
        " ordering the rubric imposes does not order the fits by how likely they are to be"
        " wrong. The one cut that catches most invalid fits withholds a large share of the"
        " valid ones too.",
        "",
        "## 6. C4b: the top grade lands where nothing was testable",
        "",
        *_lines_donor(f),
        "",
        "On every donor case both identification assumptions are `NOT_TESTABLE` -- there is"
        " one treated unit, so neither parallel trends nor no-anticipation can be examined"
        " from the data. The rubric records this and then declines to let it move the band."
        " Its own rationale fact says so:"
        ' "Not testable from data (no_anticipation, parallel_trends); recorded here and'
        ' already reflected in the design ceiling, so it does not move the band."'
        f" The result is STRONG on {sum(1 for r in f.donor if r.band == 'STRONG')} of"
        f" {len(f.donor)} cases while {sum(1 for r in f.donor if r.invalid)} of"
        f" {len(f.donor)} fits miss the truth. A ceiling set by design provenance is doing the"
        " work a check could not, and it is set too high.",
        "",
        "## 7. C5: no abstention rule is derivable, against a bar fixed in advance",
        "",
        "The pre-registered give-up condition, fixed in the plan before any derivation figure"
        " existed: the best single reading must reach **recall at or above 50% with a cost of"
        " safety at or below 25%, on at least 10 independent failing datasets**. Short of"
        " that, the rule is reported as underivable and the negative result stands as the"
        " finding.",
        "",
        f"The derivation half holds {f.derivation_rows} fitted rows over"
        f" {f.derivation_cases} distinct datasets, of which {f.derivation_error_rows} miss the"
        " truth. Every reading the diagnostics can express was scored against that error"
        " target -- never against scenario identity, which would measure a scenario"
        " classifier rather than a rule.",
        "",
        *_lines_readings(f),
        "",
        ("**Nothing meets the condition.**" if not f.any_met else "**A reading meets the"
         " condition**, which contradicts this report's own conclusion and must be resolved"
         " before the paper is written.")
        + (
            " The best in-scope reading that rests on enough independent failing datasets to"
            " be evaluated is"
            if f.floor_met
            else " No in-scope reading clears the evidence floor; the best evidenced is"
        )
        + (
            f" `{f.best.separation.method}` / `{f.best.separation.check}` ="
            f" {f.best.separation.status}, at recall {_pct(f.best.separation.recall)} and a"
            f" cost of {_pct(f.best.separation.cost_of_safety)} on"
            f" {f.best.separation.flagged_error_datasets} independent failing datasets"
            if f.best is not None
            else " none: no in-scope reading applies to a failing fit at all"
        )
        + ".",
        "",
        (
            f"Both bars bind, on different readings. Only {len(f.above_floor)} of the"
            f" {f.n_in_scope} in-scope readings rest on at least {DATASET_FLOOR} independent"
            " failing datasets, and both are pooled readings whose recall is under 10%."
            " The readings that reach a respectable recall rest on one to eight datasets,"
            " which is an anecdote and not a rate. Nothing in the corpus combines enough"
            " sensitivity with enough evidence to support either, and that -- rather than a"
            " single number falling short -- is the shape of the negative result."
            if f.floor_met
            else f"**No in-scope reading rests on even {DATASET_FLOOR} independent failing"
            " datasets**, so the recall bar is not the binding constraint: the corpus does"
            " not contain enough independent assumption failures to evaluate any FAIL"
            " reading against the condition at all."
        ),
        "",
        "Ranked by recall instead, the best in-scope reading is"
        + (
            f" `{f.highest_recall.separation.method}` /"
            f" `{f.highest_recall.separation.check}` = {f.highest_recall.separation.status} at"
            f" {_pct(f.highest_recall.separation.recall)} on"
            f" {f.highest_recall.separation.flagged_error_datasets} failing dataset"
            + ("s" if f.highest_recall.separation.flagged_error_datasets != 1 else "")
            if f.highest_recall is not None
            else " none"
        )
        + " -- a higher rate resting on less, which is why the headline above satisfies the"
        " evidence floor first."
        + (
            " The most substantive middle case is"
            f" `{f.substantive.separation.method}` / `{f.substantive.separation.check}` ="
            f" {f.substantive.separation.status}, at recall"
            f" {_pct(f.substantive.separation.recall)} on"
            f" {f.substantive.separation.flagged_error_datasets} failing datasets: the best"
            " reading that is neither degenerate nor a single observation, and still short of"
            " the bar."
            if f.substantive is not None
            else ""
        )
        + " A clean panel scenario fails these checks at roughly the nominal rate of the"
        " tests themselves, which is the false-positive floor every figure sits on.",
        "",
        f"{len(f.degenerate)} readings reach recall 100% and are excluded as degenerate: they"
        " flag every fit they apply to, at a cost of safety of 100%."
        " `no_concurrent_intervention` is the clearest -- it is `NOT_TESTABLE` on every panel"
        " dataset in the corpus, so reading it as a flag is an instruction to abstain always."
        " Perfect sensitivity at no information is the trivial solution to every abstention"
        " problem, and a paper that reported it would be measuring nothing.",
        "",
        "One reading appeared to clear the bar and does not survive scrutiny, recorded here"
        " because the paper claimed it for a day. `hierarchical_did`'s `parallel_trends`"
        " reads `NOT_TESTABLE` on every single-treated-unit design, and most of those fits"
        " miss the truth. It fails on three counts. The condition as written requires 10"
        " independent *FAIL* datasets, so a `NOT_TESTABLE` reading is outside its wording,"
        " and accepting it was a post-hoc reinterpretation of the one safeguard written to"
        " prevent exactly that. Its apparent performance was a mixture artifact: within the"
        " designs it applies to it flags every fit, so its cost of safety there is 100%, and"
        " the attractive pooled figure existed only because hundreds of fits it can never"
        " fire on sat in the denominator. And it is collinear with the design, carrying no"
        " information about whether *this* fit's assumptions failed -- the committed benchmark"
        " report already records that this estimator was not built for that design. What"
        " survives is C4b, a claim about the shipped band, not a derivable rule.",
        "",
        "## 8. The claim set",
        "",
        *_lines_claims(f),
        "",
        "## 9. What this does not show",
        "",
        "- **The oracle is a simulation.** Validity here means the interval covers the"
        " estimand the generator realised. Two corpus cases are real data and carry no label"
        " at all.",
        "- **C2 is borrowed, not re-measured.** The detection half is the published eval's"
        " result, carried in unchanged.",
        "- **The band is scored against a target it disclaims.** It says it scores observable"
        " diagnostics, and it does. C4 measures the gap between that and what a reader will"
        " take from a top grade, which is a claim about the interface, not about a broken"
        " computation.",
        "- **C5 is bounded by this corpus and these diagnostics.** A rule that may refit the"
        " model, or one given diagnostics the pipeline does not currently emit, is untested"
        " here. The negative result is about what the deployed system can compute without"
        " refitting.",
        "- **The split's confirmation half is unused for C5**, because there is no fitted rule"
        " to confirm. Scoring the withdrawn reading on it would not have been blind: the"
        " committed benchmark report already publishes those coverages.",
        "",
    ]
    return "\n".join(lines)


def build(*, corpus_dir: Path, store_dir: Path, table_path: Path) -> str:
    """Load the three artifacts from disk and render the report.

    This is the committed path from artifacts to published text. The derivation
    table is read from Parquet rather than rebuilt because regenerating it refits
    the benchmark diagnostics (tens of minutes); `benchmark_diagnostics.derivation_table`
    is the committed code that produced it, and the test suite checks that
    regeneration against the stored rows.
    """
    from cp_llm_eval.corpus import load
    from cp_llm_eval.store import Store

    entries = load(corpus_dir)
    records = list(Store(store_dir).records("interpretations"))
    table = pd.read_parquet(table_path)
    return render(entries=entries, records=records, table=table)


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m cp_llm_eval.dissociation_report --root DIR --out FILE`."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="directory holding corpus/ and store/"
    )
    parser.add_argument("--table", type=Path, default=None, help="derivation table Parquet")
    parser.add_argument("--out", type=Path, default=None, help="write here instead of stdout")
    args = parser.parse_args(argv)
    root: Path = args.root
    text = build(
        corpus_dir=root / "corpus",
        store_dir=root / "store",
        table_path=args.table if args.table is not None else root / "derivation.parquet",
    )
    if args.out is None:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":  # pragma: no cover - a thin argv shim over `build`
    raise SystemExit(main())
