# Scaling plan

Where this harness is today, what breaks first as it grows, and what to build at each stage. Each stage is worth doing only when the trigger beside it is true. Source numbers refer to the reference list in the [README](../README.md#references).

## Today

| Dimension | Now |
|---|---|
| Golden set | 60 synthetic cases, one labeler |
| Tasks | 1 (intent and order number) |
| System under test | Keyword rules, deterministic, milliseconds per run |
| Judge | Rule-based stand-in |
| Storage | JSONL files, regenerated on each run |
| CI | One job, runs everything on every pull request |
| Cost per run | Zero |

## Stage 1: a larger, real golden set

**Trigger:** before quoting any pass rate outside this repository.

The interval on a pass rate narrows with the square root of the set size, so the first few hundred cases buy the most. Computed from the Wilson formula at the current pass rate of 86.7%:

| Cases | 95% interval | Half-width |
|---:|---|---:|
| 60 | 75.8% to 93.1% | ±8.6 points |
| 200 | 81.1% to 90.6% | ±4.7 points |
| 500 | 83.3% to 89.3% | ±3.0 points |
| 1,000 | 84.5% to 88.7% | ±2.1 points |
| 2,000 | 85.1% to 88.1% | ±1.5 points |

![Half-width against golden-set size](images/interval-width.png)

Going from 60 to 200 cases nearly halves the uncertainty. Going from 1,000 to 2,000 buys 0.6 points. For this task, 200 to 500 is the sensible target.

What to do:

- Draw cases from real email, redact them, and keep the text in `data/private/` (ignored by git). Publish aggregate results only.
- Sample by intent so each has at least 30 cases; report per-intent rates only where n supports it.
- Add the cases the baseline run flagged as missing: emails with two order numbers, split or legacy number formats, two requests in one message, and prompt-injection attempts.
- Have a second person label a sample of 50 and report agreement between the two labelers. That figure is the ceiling for any system or judge.
- Version the golden set. A changed case changes the meaning of every earlier number, so give the set a version string and print it in every report.
- Keep related cases together when computing uncertainty. Several emails from one thread are not independent, and treating them as independent understates the error [3].

**What breaks first:** labeling time. At roughly a minute per email, 500 cases is a working day for one labeler.

## Stage 2: an LLM system under test

**Trigger:** the first online run.

A run stops being free and stops being instant. Cost per full run is `cases x (input tokens + output tokens) x price`; for a short email and a two-field answer that is a few hundred tokens per case. Measure it on the first run and write the figure down, since model prices change.

What to do:

- **Cache predictions by content hash.** Key each prediction by a hash of (model id, prompt text, schema, email text). A pull request that leaves the prompt alone then re-uses every prediction and costs nothing. `RecordedSystem` already replays saved predictions; the cache is the same idea with an automatic key.
- **Commit recorded predictions for the base branch** so a pull request from a fork, which gets no secrets [6], can still be graded against them.
- **Run cases concurrently** with a bounded worker pool, and respect rate limits.
- **Pin the model id.** An alias that moves to a new model changes results with no change in the repository.
- **Keep the API key in repository secrets** and expose it only to workflows triggered by trusted events. Never use `pull_request_target` to get a key to fork code [9].

**What breaks first:** non-determinism. The same prompt can pass a borderline case on one run and fail it on the next, which makes the paired comparison noisy. Stage 4 addresses it.

## Stage 3: fast pull requests, full nightly runs

**Trigger:** a full run takes more than about five minutes or costs enough to notice.

- **Smoke subset on pull requests.** A fixed, stratified sample (for example 10 cases per intent), chosen once with a recorded seed so it does not change between runs. It catches large regressions quickly. Its interval is wide; the report must say so.
- **Full set nightly and before release**, through the Message Batches API. Batch requests are asynchronous and charged at half the standard price [8], which suits a job nobody is waiting on.
- **Two policies:** a loose `max_drop` on the smoke subset, the real thresholds on the full set.
- **Upload result files as workflow artifacts** so any night's run can be re-graded later without calling the model.

**What breaks first:** people learn the smoke subset. If the same 50 cases gate every change, prompts drift toward those 50. Rotate the subset on a schedule and compare against the full set to detect overfitting.

## Stage 4: non-deterministic systems

**Status in v2:** the basics are built. `--repeats k` stores every trial; reports show each run's pass rate, the spread, the flaky cases and pass^k (including the share of cases that pass on every trial); the gate uses a per-case majority vote, requires equal k on both runs, blocks when flakiness rises significantly against the baseline, and compares per-case mean pass rates with an exact paired sign-flip test. `make aa-check` measures the false-block rate on an unchanged system. The online targets cache answers, so re-running an unchanged baseline costs nothing.

**Trigger:** two identical runs disagree on any case.

- Run each case k times (start with 3) and store every trial.
- Report two figures: the mean pass rate, and the share of cases that pass on every trial. The second is the one a customer experiences.
- Feed the gate the per-case mean, and replace the exact McNemar test with a paired test on per-case differences. Averaging trials reduces the random component of the score and therefore the standard error [3].
- Flag cases whose trials disagree. A flaky case is either ambiguous (fix the label or the guide) or sits on a decision boundary (worth knowing either way).

**What breaks first:** cost multiplies by k. Use k > 1 on the nightly run only, and keep the baseline's runs in the cache so only the candidate is paid for.

## Stage 5: more than one task

**Trigger:** a second task (for example the reply-drafting agent in the next project).

- A suite registry: each suite names its golden set, graders, system and policy. The domain code already takes these as arguments; the registry is configuration.
- A policy per suite. A regression suite of cases that already pass should sit near 100% with no drop allowed, while a capability suite starts low and has room to improve [1].
- **Correct for multiple comparisons.** With ten suites each tested at alpha = 0.05, a harmless change trips at least one test about 40% of the time (1 - 0.95^10). Use a Holm or Bonferroni correction across suites, or keep significance tests advisory and let `max_drop` do the blocking.
- Move results from files to a table keyed by (commit, suite, case, trial). SQLite or DuckDB is enough to answer "when did case g031 start failing?" A hosted database is not needed until several people query it.

**What breaks first:** attention. Ten reports per pull request go unread. Collapse them to one comment with one line per suite and details behind a fold.

## Stage 6: judge operations

**Trigger:** an LLM judge's verdict blocks a merge.

A judge is a model-based grader and needs the same discipline as the system it grades. Model-based graders are flexible and need calibration against human experts; human graders are the reference and are slow and costly [1].

- **Recalibrate on every judge change:** new judge model, new judge prompt, new rubric. Agreement measured on the old judge says nothing about the new one. The calibration run includes the judge probes and the error rates on code-passing drafts.
- **Label toward the judge's operating distribution.** The judge only sees drafts that pass the code checks, so new labels should come from those, with at least 15 human-failed ones before the true-negative rate means much.
- **Pin the judge model id** for the same reason as the system's.
- **Use a different model family for the judge than for the system** where possible. Zheng et al. list self-enhancement among the biases they examine in LLM judges, next to position and verbosity bias [2].
- **Keep the position-swap check in the calibration run.** For pairwise judging, call the judge in both orders and count a win only when both orders agree; treat disagreement as a tie. That is the conservative approach Zheng et al. use [2].
- **Give the judge a way to abstain.** The judge prompt here allows `unknown`, and the report counts it as a disagreement so abstaining cannot inflate the score. An explicit way out reduces invented verdicts [1].
- **Sample for human review** every week: a fixed number of judged cases, read by a person, with disagreements added to the calibration set. Once the judge is stable, occasional review is enough [1].
- **Track agreement over time.** A falling line means the inputs have drifted away from what the judge was calibrated on.

**What breaks first:** the calibration set goes stale. It was written against yesterday's failures. Add every production failure a human catches.

## What not to build yet

- A dashboard. A Markdown report in the pull request is read; a dashboard is visited once.
- A hosted service. Nothing here needs to be running between pull requests.
- A general framework. One task and two graders do not show what the abstraction should be. Build the second task first.
- Custom retry and rate-limit machinery before measuring that the SDK's defaults are not enough.

## Order of work

| Order | Stage | Reason |
|---:|---|---|
| 1 | Stage 1 (real, larger set) | Every later number depends on it |
| 2 | Stage 2 (LLM online, cached) | The system this harness exists to measure |
| 3 | Stage 6 (judge calibration with real labels) | Needed before a judge can block anything |
| 4 | Stage 4 (repeated trials) | Only once non-determinism is observed |
| 5 | Stage 3 (smoke and nightly) | Only once runs are slow or costly |
| 6 | Stage 5 (several suites) | Only with a second task |
