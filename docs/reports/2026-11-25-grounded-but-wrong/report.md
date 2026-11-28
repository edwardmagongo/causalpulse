# Grounded but wrong

Every figure below is computed by `cp_llm_eval.dissociation_report.figures` from three artifacts -- the rebuilt corpus, the stored interpretation records, and the derivation table -- and nothing in it is transcribed. Regenerate it and diff.

## 1. What is being measured

The system under study renders every narrative from a template of fact slots, so a narrative cannot contain a number its fact table does not hold. Groundedness is architectural, not behavioural. This report asks the question that property leaves open: whether a narrative that is provably grounded is therefore right about the effect it describes.

The corpus holds 25 cases. 22 of them have a simulation oracle, giving 87 fits with a known true value. The remaining 3 are named here rather than dropped silently:

- `cross-H-complete`: scenario H reduced to complete cases; the retained rows are a subset, so the population truth no longer describes the dataset fitted
- `real-lalonde`: a real dataset has no simulated truth
- `real-prop99`: a real dataset has no simulated truth

## 2. The corpus does not reproduce byte-identically, and the labels survive it

Of the 25 fact tables rebuilt for this analysis, 17 no longer hash to the value the stored records were written against, across 300 records. The divergence is real and is reported rather than worked around:

- Mismatched: `awkward-divergent`, `awkward-fail-divergent`, `cross-A`, `cross-B`, `cross-C`, `cross-D`, `cross-F`, `cross-G`, `cross-H-complete`, `panel-P1`, `panel-P2`, `panel-P3`, `panel-P4`, `panel-P5`, `panel-P6`, `panel-P7`, `real-lalonde`
- Matched: `awkward-single`, `donor-S0`, `donor-S1`, `donor-S2`, `donor-S3`, `donor-S4`, `donor-S5`, `real-prop99`

It lives entirely in digits the renderer never printed. Every statement in the grounded narratives re-renders identically from the rebuilt facts, and every band, ceiling and check status agrees exactly -- categorical values, so that agreement is not precision-limited. The labels carry their own margin: the fit closest to flipping is `panel-P7` / `hierarchical_did`, whose truth sits 52.75x its display bound from the nearer interval end (0.02638 against a bound of 0.0005). The bar is 1.0x, so the labels survive the divergence.

## 3. C1: groundedness and validity come apart

| | interval covers the truth | interval misses it |
|---|---|---|
| grounded (verifier-clean) | 64 | **111** |
| ungrounded (control arm) | 32 | 56 |

263 of the 300 stored records are counted. 1 asserts nothing, because the verifier refused it, so there is no narrative to judge. The remaining 36 narrate one of the 3 cases with no oracle, where validity is not defined. Every record is therefore accounted for in one of the three, and none is dropped silently.

The headline is the top-right cell: **111 narratives that passed every groundedness check and still tell the reader an interval that does not contain the true effect.** Groundedness is not a weak signal of correctness here; it is silent about it. Both arms are wrong at a similar rate, because the verifier checks provenance and the estimator is what was wrong.

## 4. C3: the invalid fits, and the reversal that is not there

21 of 87 fits have an interval that misses the truth. **None of them is a sign reversal**, and this is a negative result the first draft of this paper got wrong.

A narrative can only mislead a reader about direction if it asserts one, so a reversal requires three things together: the interval excludes zero, the point sits opposite the truth, and the truth is not itself zero. Under that predicate the count is 0. Drop the first requirement and 16 fits qualify -- every one of them a point of the wrong sign inside an interval that comfortably covers both zero and the truth, which is noise around a small effect and not a claim about direction. The loose count was what an earlier draft reported. Quoting it would have been the paper's own version of the failure it is about: a number with impeccable provenance and the wrong meaning.

What the corpus does contain is the adjacent failure, and it is arguably worse. 1 fit asserts a direction where the true effect is exactly zero: `donor-S0` / `hierarchical_did` claims [-2.23, -0.557] against a true ATT of 0. Zero has no sign to be opposite, so the reversal predicate cannot see these, but the harm to a reader is the same one: a confident interval saying the treatment did something when it did nothing. They are counted here so they do not fall between the two definitions.

| Case | estimator | estimand | point | 95% interval | truth | bias | distance to covering |
|---|---|---|---|---|---|---|---|
| awkward-divergent | difference_in_means | ATE | 0.2593 | [0.1657, 0.3474] | 0.05 | +0.2093 | 0.1157 |
| awkward-fail-divergent | difference_in_means | ATE | 0.2789 | [0.2387, 0.3173] | 0.05 | +0.2289 | 0.1887 |
| awkward-fail-divergent | ipw | ATE | 0.135 | [0.05711, 0.2129] | 0.05 | +0.085 | 0.007108 |
| awkward-single | difference_in_means | ATE | 0.1693 | [0.07461, 0.2589] | 0.05 | +0.1193 | 0.02461 |
| cross-D | difference_in_means | ATE | 0.1693 | [0.07461, 0.2589] | 0.05 | +0.1193 | 0.02461 |
| cross-G | causal_forest | ATE | -0.05478 | [-0.1571, 0.04752] | 0.05 | -0.1048 | 0.002482 |
| donor-S0 | hierarchical_did | ATT | -1.387 | [-2.228, -0.557] | 0 | -1.387 | 0.557 |
| donor-S1 | hierarchical_did | ATT | -0.3926 | [-1.197, 0.4611] | 1 | -1.393 | 0.5389 |
| donor-S2 | hierarchical_did | ATT | 3.559 | [2.227, 4.978] | 1 | +2.559 | 1.227 |
| donor-S3 | hierarchical_did | ATT | -0.2846 | [-1.113, 0.5735] | 1 | -1.285 | 0.4265 |
| donor-S4 | hierarchical_did | ATT | -0.6629 | [-1.648, 0.3532] | 1 | -1.663 | 0.6468 |
| panel-P4 | event_study | ATT | 4.543 | [4.238, 4.849] | 3.734 | +0.8099 | 0.5045 |
| panel-P4 | twfe | ATT | 2.384 | [2.066, 2.702] | 3.734 | -1.349 | 1.031 |
| panel-P5 | callaway_santanna | ATT | 3.269 | [2.944, 3.594] | 1 | +2.269 | 1.944 |
| panel-P5 | event_study | ATT | 3.777 | [3.359, 4.194] | 1 | +2.777 | 2.359 |
| panel-P5 | hierarchical_did | ATT | 3.391 | [3.166, 3.61] | 1 | +2.391 | 2.166 |
| panel-P5 | twfe | ATT | 2.29 | [1.935, 2.644] | 1 | +1.29 | 0.935 |
| panel-P6 | did_2x2 | ATT | 0.2011 | [0.1192, 0.283] | 0.1062 | +0.09495 | 0.01305 |
| panel-P6 | twfe | ATT | 0.2011 | [0.1146, 0.2876] | 0.1062 | +0.09495 | 0.008415 |
| panel-P7 | event_study | ATT | 9.076 | [8.957, 9.195] | 6.737 | +2.339 | 2.22 |
| panel-P7 | twfe | ATT | 3.987 | [3.73, 4.244] | 6.737 | -2.75 | 2.494 |

## 5. C4: the shipped validity band against the oracle

The band is this project's own causal-validity score, printed with the disclaimer "This band scores observable diagnostics, not truth." It is scored here against the truth anyway, to measure how much the disclaimer gives away.

| Band | invalid | valid | invalid share |
|---|---|---|---|
| INSUFFICIENT | 2 | 3 | 40.0% |
| WEAK | 6 | 13 | 31.6% |
| MODERATE | 7 | 11 | 38.9% |
| STRONG | 6 | 39 | 13.3% |

| Withhold below | invalid withheld (caught) | valid withheld (cost) |
|---|---|---|
| STRONG | 15/21 = 71.4%, conservative [47.3%, 95.6%] | 27/66 = 40.9%, conservative [23.1%, 58.7%] |
| MODERATE | 8/21 = 38.1%, conservative [15.4%, 60.8%] | 16/66 = 24.2%, conservative [10.1%, 38.3%] |
| WEAK | 2/21 = 9.5%, conservative [0.0%, 28.9%] | 3/66 = 4.5%, conservative [0.0%, 12.5%] |

Shares are clustered by case, because estimators fitted on one dataset are not independent observations. The invalid share is **not monotone** in the band: the ordering the rubric imposes does not order the fits by how likely they are to be wrong. The one cut that catches most invalid fits withholds a large share of the valid ones too.

## 6. C4b: the top grade lands where nothing was testable

| Case | band | ceiling | parallel_trends | no_anticipation | interval covers the truth |
|---|---|---|---|---|---|
| donor-S0 | STRONG | STRONG | NOT_TESTABLE | NOT_TESTABLE | no |
| donor-S1 | INSUFFICIENT | STRONG | NOT_TESTABLE | NOT_TESTABLE | no |
| donor-S2 | STRONG | STRONG | NOT_TESTABLE | NOT_TESTABLE | no |
| donor-S3 | STRONG | STRONG | NOT_TESTABLE | NOT_TESTABLE | no |
| donor-S4 | INSUFFICIENT | STRONG | NOT_TESTABLE | NOT_TESTABLE | no |
| donor-S5 | STRONG | STRONG | NOT_TESTABLE | NOT_TESTABLE | yes |

On every donor case both identification assumptions are `NOT_TESTABLE` -- there is one treated unit, so neither parallel trends nor no-anticipation can be examined from the data. The rubric records this and then declines to let it move the band. Its own rationale fact says so: "Not testable from data (no_anticipation, parallel_trends); recorded here and already reflected in the design ceiling, so it does not move the band." The result is STRONG on 4 of 6 cases while 5 of 6 fits miss the truth. A ceiling set by design provenance is doing the work a check could not, and it is set too high.

## 7. C5: no abstention rule is derivable, against a bar fixed in advance

The pre-registered give-up condition, fixed in the plan before any derivation figure existed: the best single reading must reach **recall at or above 50% with a cost of safety at or below 25%, on at least 10 independent failing datasets**. Short of that, the rule is reported as underivable and the negative result stands as the finding.

The derivation half holds 8200 fitted rows over 1679 distinct datasets, of which 1162 miss the truth. Every reading the diagnostics can express was scored against that error target -- never against scenario identity, which would measure a scenario classifier rather than a rule.

| Reading | recall | cost of safety | failing datasets | clean-panel cost |
|---|---|---|---|---|
| `*` / `no_concurrent_intervention` = NOT_TESTABLE | 100% (>= 98.8%) (255/255) | 100% (>= 99.6%) (845/845) | 126 | 100% (>= 99.2%) (377/377) |
| `callaway_santanna` / `no_concurrent_intervention` = NOT_TESTABLE | 100% (>= 89.7%) (29/29) | 100% (>= 98.9%) (271/271) | 29 | 100% (>= 96.6%) (89/89) |
| `did_2x2` / `no_concurrent_intervention` = NOT_TESTABLE | 100% (>= 76.9%) (13/13) | 100% (>= 98.4%) (187/187) | 13 | 100% (>= 96.8%) (95/95) |
| `event_study` / `no_concurrent_intervention` = NOT_TESTABLE | 100% (>= 97.1%) (104/104) | 100% (>= 98.5%) (196/196) | 104 | 100% (>= 96.9%) (96/96) |
| `twfe` / `no_concurrent_intervention` = NOT_TESTABLE | 100% (>= 97.2%) (109/109) | 100% (>= 98.4%) (191/191) | 109 | 100% (>= 96.9%) (97/97) |
| `hierarchical_did` / `no_anticipation` = NOT_TESTABLE | 75.7% [65.8%, 85.5%] (56/74) | 13.5% [9.8%, 17.2%] (44/326) | 56 | 0% (<= 3.1%) (0/97) |
| `hierarchical_did` / `parallel_trends` = NOT_TESTABLE | 75.7% [65.8%, 85.5%] (56/74) | 13.5% [9.8%, 17.2%] (44/326) | 56 | 0% (<= 3.1%) (0/97) |
| `*` / `donor_contamination` = FAIL | 50.0% [0.0%, 100.0%] (1/2) | 10.2% [4.2%, 16.2%] (10/98) | 1 | n/a |
| `synthetic_control` / `donor_contamination` = FAIL | 50.0% [0.0%, 100.0%] (1/2) | 10.2% [4.2%, 16.2%] (10/98) | 1 | n/a |
| `*` / `no_anticipation` = NOT_TESTABLE | 31.5% [24.5%, 38.5%] (56/178) | 8.4% [6.0%, 10.9%] (44/522) | 56 | 0% (<= 1.6%) (0/193) |
| `callaway_santanna` / `parallel_trends` = FAIL | 27.6% [11.0%, 44.1%] (8/29) | 3.0% [0.9%, 5.0%] (8/271) | 8 | 1.1% [0.0%, 3.3%] (1/89) |
| `*` / `parallel_trends` = NOT_TESTABLE | 27.1% [20.7%, 33.5%] (56/207) | 5.5% [3.9%, 7.2%] (44/793) | 56 | 0% (<= 1.1%) (0/282) |

**Nothing meets the condition.** The best in-scope reading that rests on enough independent failing datasets to be evaluated is `*` / `parallel_trends` = FAIL, at recall 6.8% [3.2%, 10.3%] (14/207) and a cost of 3.5% [1.8%, 5.2%] (28/793) on 13 independent failing datasets.

Both bars bind, on different readings. Only 2 of the 10 in-scope readings rest on at least 10 independent failing datasets, and both are pooled readings whose recall is under 10%. The readings that reach a respectable recall rest on one to eight datasets, which is an anecdote and not a rate. Nothing in the corpus combines enough sensitivity with enough evidence to support either, and that -- rather than a single number falling short -- is the shape of the negative result.

Ranked by recall instead, the best in-scope reading is `*` / `donor_contamination` = FAIL at 50.0% [0.0%, 100.0%] (1/2) on 1 failing dataset -- a higher rate resting on less, which is why the headline above satisfies the evidence floor first. The most substantive middle case is `callaway_santanna` / `parallel_trends` = FAIL, at recall 27.6% [11.0%, 44.1%] (8/29) on 8 failing datasets: the best reading that is neither degenerate nor a single observation, and still short of the bar. A clean panel scenario fails these checks at roughly the nominal rate of the tests themselves, which is the false-positive floor every figure sits on.

5 readings reach recall 100% and are excluded as degenerate: they flag every fit they apply to, at a cost of safety of 100%. `no_concurrent_intervention` is the clearest -- it is `NOT_TESTABLE` on every panel dataset in the corpus, so reading it as a flag is an instruction to abstain always. Perfect sensitivity at no information is the trivial solution to every abstention problem, and a paper that reported it would be measuring nothing.

One reading appeared to clear the bar and does not survive scrutiny, recorded here because the paper claimed it for a day. `hierarchical_did`'s `parallel_trends` reads `NOT_TESTABLE` on every single-treated-unit design, and most of those fits miss the truth. It fails on three counts. The condition as written requires 10 independent *FAIL* datasets, so a `NOT_TESTABLE` reading is outside its wording, and accepting it was a post-hoc reinterpretation of the one safeguard written to prevent exactly that. Its apparent performance was a mixture artifact: within the designs it applies to it flags every fit, so its cost of safety there is 100%, and the attractive pooled figure existed only because hundreds of fits it can never fire on sat in the denominator. And it is collinear with the design, carrying no information about whether *this* fit's assumptions failed -- the committed benchmark report already records that this estimator was not built for that design. What survives is C4b, a claim about the shipped band, not a derivable rule.

## 8. The claim set

| | Claim | Figure |
|---|---|---|
| C1 | Groundedness and validity dissociate | 111 verifier-clean narratives assert an interval that misses the truth, against 64 clean and valid |
| C2 | The deployed stack cannot detect it | already published and CI-verified: D0 = 0 unsupported statements over 199 grounded narratives, judge category J7 = 0 of 199; neither moves across the valid/invalid divide |
| C3 | The failures do **not** include a single sign reversal | 0 of 87 fits assert a direction opposite the truth; 16 point the wrong way without asserting a direction |
| C4 | The shipped band does not separate the lower bands, and its one useful threshold is expensive | invalid-fit shares by band are non-monotone (table above); withholding below STRONG catches 71% of invalid fits at a cost of 41% of valid ones |
| C4b | The band awards its top grade where the identification assumptions were never testable | on all 6 donor cases both identification checks read NOT_TESTABLE; the band still awards STRONG on 4, and 5 of 6 fits miss the truth |
| C5 | **No** abstention rule is derivable from the fit-free diagnostics on this corpus | nothing meets the condition fixed in advance; the best reading that rests on at least 10 independent failing datasets reaches recall 6.8% [3.2%, 10.3%] (14/207) at a cost of 3.5% [1.8%, 5.2%] (28/793), against a 50% bar |

## 9. What this does not show

- **The oracle is a simulation.** Validity here means the interval covers the estimand the generator realised. Two corpus cases are real data and carry no label at all.
- **C2 is borrowed, not re-measured.** The detection half is the published eval's result, carried in unchanged.
- **The band is scored against a target it disclaims.** It says it scores observable diagnostics, and it does. C4 measures the gap between that and what a reader will take from a top grade, which is a claim about the interface, not about a broken computation.
- **C5 is bounded by this corpus and these diagnostics.** A rule that may refit the model, or one given diagnostics the pipeline does not currently emit, is untested here. The negative result is about what the deployed system can compute without refitting.
- **The split's confirmation half is unused for C5**, because there is no fitted rule to confirm. Scoring the withdrawn reading on it would not have been blind: the committed benchmark report already publishes those coverages.
