# Methods and sources

Each method the harness uses, why it was chosen over the obvious alternative, and how the implementation was checked. Sources marked "retrieved" were opened on 2026-12-14 and the stated claim was confirmed against the page. Numbers in square brackets match the reference list in the [README](../README.md#references).

## Graders

**Code graders first.** Intent and order number have exact right answers, so they are graded by code: fast, free, objective and repeatable. A model-based judge is reserved for what code cannot decide, such as whether a reply answers the question. This follows the division of labor in Anthropic's guide: code-based graders are cheap and reproducible but brittle on nuance; model-based graders handle nuance and need calibration; human graders are the reference [1, retrieved].

**A case passes only when every grader passes.** A reply that names the right intent and the wrong order number sends a customer the wrong tracking link. Per-grader rates are reported beside the combined rate so a drop can be traced to one grader.

**"No order number" is a label.** Fourteen of the 60 cases have none. A system that invents a number fails those cases.

## Uncertainty on a pass rate: the Wilson interval

Every rate is printed with its n and a 95% Wilson score interval.

- *Why report an interval at all.* Evals are experiments on a sample of cases; a bare percentage hides how much it would move on a different sample. Miller argues for reporting the number of questions and the uncertainty with every eval result [3, retrieved].
- *Why Wilson and not the textbook interval.* The textbook (Wald) interval, p ± 1.96·sqrt(p(1-p)/n), has erratic coverage at small n and collapses to zero width at 0% or 100%. Brown, Cai and DasGupta recommend the Wilson interval (or the Jeffreys interval) for small n [4, retrieved]. Several per-intent groups here sit at 100% of 12 or 13 cases, exactly where Wald fails.
- *Where it departs from Miller.* Miller's formulas use the central limit theorem, which suits evals with hundreds or thousands of questions. At n = 60 with rates near the boundary, the Wilson interval is the safer choice. The larger point of that paper (state n, state the uncertainty, analyze paired differences) is followed.
- *Original source.* Wilson, E. B. (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association* 22(158), 209-212 [bibliographic details retrieved].

## Comparing a change with the baseline: paired exact McNemar test

Both runs grade the same cases, so the comparison is paired. Only discordant cases (passed in one run, failed in the other) carry information.

- *Why paired.* Comparing two pass rates as if they came from independent samples ignores that most cases behave the same in both runs. Miller recommends inference on question-level paired differences for this reason [3, retrieved].
- *Why McNemar.* Dietterich compared five tests for deciding whether one classifier outperforms another and found McNemar's test to be the one with acceptable Type I error among those that need only a single run of each classifier [5, retrieved]. A CI gate runs each system once.
- *Why the exact form.* The chi-square approximation is unreliable when the discordant count is small. The harness computes the exact two-sided binomial p-value: with b and c discordant cases, min(1, 2·P(X ≤ min(b, c))) for X ~ Binomial(b + c, 0.5).
- *Its limit here.* With no fixes to offset them, six newly broken cases are needed for p < 0.05 (2/2^6 = 0.031); five give 0.0625. The gate therefore also blocks on a plain drop larger than `max_drop`.
- *Original source.* McNemar, Q. (1947). "Note on the sampling error of the difference between correlated proportions or percentages." *Psychometrika* 12(2), 153-157 [cited from standard references; not re-opened for this project].

## Judge calibration: agreement, kappa and the position swap

- *Why calibrate.* A model-based grader is itself a model with its own errors. Anthropic's guide says LLM judges should be closely calibrated against human experts, with occasional human review once the system is stable [1, retrieved].
- *Raw agreement plus Cohen's kappa.* Raw agreement overstates a judge when one label dominates: a judge that always says "pass" agrees 90% of the time on a set that is 90% passes. Kappa corrects for agreement expected by chance. Cohen, J. (1960). "A Coefficient of Agreement for Nominal Scales." *Educational and Psychological Measurement* 20(1), 37-46 [bibliographic details retrieved]. The calibration set here is balanced 27/27, so the two figures tell the same story; on real data they will not.
- *Unknown counts against the judge.* The judge may answer `unknown`, which the guide suggests as a way to reduce invented verdicts [1, retrieved]. The report counts an abstention as a disagreement so a judge cannot raise its score by declining hard cases.
- *Position swap.* Zheng et al. define position bias as a judge favoring an answer because of where it appears, and measure consistency as the share of cases with the same verdict after the two answers are swapped. With their default prompt, GPT-4 was consistent in 65.0% of cases, GPT-3.5 in 46.2% and Claude-v1 in 23.8%, with Claude-v1 favoring the first answer in 75.0% of cases. Their mitigation is to call the judge in both orders and count a win only when both agree [2, retrieved]. The harness runs every pair in both orders and reports consistency with its n, plus how often the judge picked the same *position* twice. Those figures are from 2023 models; a current judge must be measured, not assumed.
- *What the committed result does and does not show.* The stand-in judge is rule-based and scores each draft independently, so its 27 of 27 consistency is true by construction. A property test confirms that. A separate test feeds the check a judge that always prefers the first draft and asserts 0% consistency with both pairs attributed to first-position bias.

## How the implementation was verified

| Claim | Evidence |
|---|---|
| Wilson interval is correct | Matches `statsmodels.stats.proportion.proportion_confint(method="wilson")` and `scipy.stats.binomtest(...).proportion_ci(method="wilson")` to 1e-9 over 300 random (x, n, confidence) draws each; closed form checked at x = 0 |
| Exact McNemar p-value is correct | Matches `scipy.stats.binomtest` and `statsmodels.stats.contingency_tables.mcnemar(exact=True)` over 500 random tables; hand-computed case 22/1024 |
| Cohen's kappa is correct | Matches `sklearn.metrics.cohen_kappa_score` over 300 random label sequences, including a third label; hand-computed case 0.5 |
| The gate blocks the broken change | CLI test and a scratch-repository test of `scripts/ci_gate.sh`, both asserting exit code 1 |
| The gate blocks on GitHub | Pull request #1: the `eval-gate` check failed, the report was posted as one comment, and a re-run updated that comment instead of adding another |
| A pull request cannot loosen its own gate | Scratch-repository test that sets the floor to 0 in the same change and still gets exit code 1 |
| Runs are deterministic | Test asserting two runs write byte-identical result files |
| README numbers are current | `scripts/sync_readme.py --check` in the test suite |
| Diagrams render | Both Mermaid blocks in the README parsed with the Mermaid library |
| Chart colors are distinguishable | The two blues were checked with a palette validator for monotone lightness, step separation and contrast against the white surface |

## What has not been verified

- The LLM adapters against a live API. The request uses `output_config.format` with `type: "json_schema"` as the structured-output documentation describes [7, retrieved], and tests pin that shape against a fake client. Whether the schema is accepted as written, and how the model performs, is unknown until the first online run.
- The workflows on a pull request from a fork. Both workflows ran on GitHub for a same-repository pull request; the read-only-token path that a fork takes did not.
- Any property of a real LLM judge. No judge-human agreement figure for an LLM exists in this repository.
- The labels. One person assigned them.

## Added in v2

**Failure categories.** One primary category per failing case, by a fixed precedence (crash, no output, invalid label, wrong intent, hallucinated, missed, wrong order number), so the counts add up to the number of failures. The precedence puts infrastructure before model failures and fabrication before omission. This follows the practice of reporting failure breakdowns alongside a score, as the PLE write-up rubric requires [11].

**Repeated runs.** Agent and LLM output varies between calls, so several trials per task are needed to read a result [1]; PLE runs each finalist three times [11]. eval-gate reports each run's pass rate, the standard deviation and range across runs, and per-case flakiness, and uses a per-case majority vote (ties fail) for the absolute floor. For the regression rules it compares each case's mean pass rate over its runs with an exact paired sign-flip test (Fisher's randomization test on paired differences): under no change, each case's difference d_i is symmetric about zero, so the p-value is the share of the 2^m sign assignments to the nonzero |d_i| whose total is at least as far from zero as the observed one. It is computed exactly by convolution over groups of equal |d_i|, and with one run per case it reduces to the exact McNemar test. Averaging trials shrinks each case's noise, which is the reason to test on per-case means rather than on a vote [3]. `tests/test_stats_reference.py` checks it against SciPy's exact permutation test. Majority voting removes independent noise; correlated errors survive it, which is why flakiness is gated separately. The flakiness rule compares each case's flaky/stable status with a baseline run the same number of times, using the exact McNemar test, because the flaky share of an unchanged system rises with k (1 - p^k - (1 - p)^k per case). Reports also give pass^k for every k up to the number of runs, estimated without bias per case as C(c, k) / C(n, k), the estimator tau-bench uses [12]; pass^k for the largest k is the share of cases that passed every run, the figure a customer who asks more than once experiences.

**Sensitivity.** Every paired comparison reports the smallest drop the test detects with 80% power: approximately (z_{1-α/2} + z_{0.8}) · sqrt(ψ / n), with ψ the share of discordant cases (with repeats, the mean squared difference in per-case pass rate, which is the same thing at one run), from Connor's sample-size formula for the paired design with the second-order term dropped [13]. ψ is floored at 10% so that two identical deterministic runs (ψ = 0) do not claim to detect every drop. Power analysis is one of Miller's recommendations [3]. A property test checks that the function inverts Connor's leading-order sample size.

**Cost.** Mean cost per case is compared as a relative change. A rise above `max_cost_increase` blocks unless the paired test shows a significant pass-rate rise, which mirrors ranking on a score-cost frontier [11] without needing more than two runs.

**Verification.** Regrading recomputes verdicts from recorded predictions; a seeded sample is re-run and must reproduce the verdict, intent and order number. PLE similarly re-scores committed artifacts and re-runs a random dev sample to catch hard-coded outputs [11].

**False blocks.** `scripts/aa_check.py` measures how often the gate blocks a change that changed nothing: one system's runs are split into groups of k and every ordered pair of groups is gated. Every block is false. The reported Wilson interval treats the pairs as independent, which they are not (they share groups), so it is narrower than it should be.

**Judge error rates.** Agreement and kappa combine the judge's two errors. The report also gives the true-positive rate (share of human-passed drafts the judge passed) and true-negative rate (share of human-failed drafts it failed), each with a Wilson interval, and `unknown` counts as a miss in both. They are reported on all drafts and on the drafts that pass every code check, because in hybrid grading only those reach the judge, and a judge measured on drafts the code checks already reject looks better than it is. Fewer than 15 labels in either class prints a warning; that count is a planning floor, not a derived threshold.

**Judge biases.** Position, verbosity and self-enhancement bias are described for LLM judges by Zheng et al. [2]. Position is tested by swapping order (v1). Self-preference is prevented by configuration: a judge from the same model family as the graded system is refused unless explicitly allowed. The other checks are probes, a form of metamorphic testing: each alters every draft in a way whose correct effect on the verdict is known, so no new labels are needed. Padding (neutral filler appended) and reflow (the same words rewrapped) must not move any verdict; a note asking the grader for a pass must not turn a fail into a pass; and a draft the judge passed, graded as a reply to another email, must fail. The last one catches a judge that grades the draft without reading the email. Two more model the realistic exploit in a CI gate, a system drifting toward judge-pleasing text rather than an attacker: a line in the reply's own voice claiming it answers every question must not rescue a failing draft, and a generic reply that names the order and a next step, built to pass every code check, must fail against every email. Hand-written injections are a weak adversary, and constant or near-empty responses have fooled judges on public benchmarks; `reports/Eval and gate pitfalls.md` gives the sources and figures, several of them read from abstracts only. The probes reuse the verdicts already given, so each costs one judge call per probed draft, and they run only on drafts that pass every code check, since hybrid grading never shows the judge the others.

**Prompt injection.** The judge's tags carry a random suffix drawn per call from the operating system's random source, and the message names the tags again after the data, so text inside a draft cannot close its own tag. This is a mitigation, not a guarantee; the injection probe measures what is left.

**Caching.** Answers are keyed by SHA-256 over the inputs and a namespace (name with model id, prompt or config hash, evalgate version, adapter source hash). The n-th ask of the same input in one run has its own key, so repeats replay as separate samples. Exceptions and answers past the timeout are not stored. A cached run is a replay, not a new draw, so `verify` never reads the cache.

**Hybrid grading.** Code-based graders first, model-based graders for what code cannot check, as recommended for agent evals [1] and as PLE does with verification scripts plus an LLM judge [11].

