# Architecture

## Shape

Ports and adapters (hexagonal). Dependencies point inward only.

```
src/evalgate/
  domain/            pure logic: no I/O, no clock, no third-party imports
    models.py        Case, Prediction, Usage, CaseResult, CalibrationItem
    graders.py       intent match, order-number match
    taxonomy.py      failure categories and breakdowns                 (v2)
    cost.py          prices, cost per prediction, cost summaries       (v2)
    repeats.py       repeated runs, flakiness, majority vote, pass^k   (v2)
    verify.py        regrade and re-run comparison                     (v2)
    hybrid.py        code checks first, judge second                   (v2)
    golden_diff.py   golden cases removed, relabeled or edited vs base (v2)
    bias.py          judge probes, self-preference check               (v2)
    rubric.py        configurable judge: combine, fit, grouped CV, licence (0.3)
    stats.py         Wilson interval, exact McNemar, sign-flip, kappa
    gate.py          GatePolicy, paired comparison, the decision
    calibration.py   judge-human agreement, TPR/TNR, position swap, retest
    review.py        blind review: what to label, agreement, applying  (v2)
  ports.py           TaskSystem and Judge protocols, FatalSystemError, InfraError
  app.py             use cases: run_eval, run_verify, run_calibration, run_retest
  adapters/
    rules.py         keyword-rule system, configured by systems/rules.toml
    anthropic_llm.py LLM system and LLM judge over the Messages API
    recorded.py      replay of saved predictions, run by run
    simulated.py     seeded fault injection for demos and tests          (v2)
    heuristic_judge.py  code checks for three rubric criteria
    standin_judge.py    keyword stand-in for the open-ended criteria     (v2)
    manifest.py      run manifests: hashes, git commit, model ids        (v2)
    cache.py         content-hash cache of predictions and verdicts      (v2)
    review_sheet.py  review sheets as CSV; writes reviewed labels back   (v2)
    rubric.py        rubric files, criterion scorers, RubricJudge,
                     saved calibrations with SHA-256 checks              (0.3)
    jsonl.py         file loading and saving, with validation
    reporting.py     Markdown reports
    charts.py        README charts (matplotlib, optional)
  cli.py             argument parsing and the composition root
```

| Layer | May import | Must not import |
|---|---|---|
| `domain` | standard library (and the `Judge` port type, in `hybrid.py` only) | `app`, `adapters`, `cli`, any third-party package |
| `ports` | `domain` | `app`, `adapters`, `cli` |
| `app` | `domain`, `ports` | `adapters`, `cli` |
| `adapters` | `domain`, `ports`, `app` types | `cli` |
| `cli` | everything | |

## Decisions and their reasons

**The domain has no third-party dependency.** The gate runs in CI on every pull request. A gate that needs NumPy and SciPy installs slowly and breaks when they release. The three statistics it needs are a few lines each, and `tests/test_stats_reference.py` checks them against SciPy, statsmodels and scikit-learn, so the test suite carries the dependency and the runtime does not.

**The system under test is a port.** `TaskSystem.predict(case_id, text)` returns a `Prediction`. The keyword baseline, the LLM and the replay adapter are interchangeable. The system never sees the label.

**A bad answer and a crash are failed cases; a fatal error stops the run.** If the model returns malformed JSON or an intent outside the label set, the adapter returns a `Prediction` with `error` set and the case fails as `no_output` or `invalid_label`. If `predict` raises, `run_eval` records a `crash:` error and the case fails; if it does not answer within `--timeout-s`, a `timeout:` error. Skipping such cases would raise the pass rate of an unreliable system, so they score zero, and the gate blocks on their share alone (v1 let every exception stop the run). Errors that would fail every call the same way (a bad API key, an unknown model) are raised as `FatalSystemError` and stop the run: recording an outage as sixty failures would produce a believable, wrong pass rate. Failures of the provider rather than the model (rate limits, dropped connections, 5xx after retries, replies cut off at `max_tokens`) are raised as `InfraError` and recorded as `infra:`; they score zero like crashes, but past the crash limit in either run the gate calls the run invalid (exit 2) rather than blocked (exit 1).

**One verdict per case, by majority vote.** With repeats, the paired test needs one outcome per case. A case passes when it passed in more than half of its runs, and a tie fails, so noise is never rounded up. The record kept for a case is a real one from a run that agrees with the majority, so reports never show a prediction the system did not make. Crashes and cost are counted over every run, not the vote.

**Flakiness is compared at equal repeats, never against a fixed share.** A case that passes with probability p looks flaky in k runs with probability 1 - p^k - (1 - p)^k, so the flaky share of an unchanged system grows with k. A fixed limit would block more the more carefully a system is measured. The gate therefore refuses runs with different repeat counts and blocks only when more cases became flaky than became stable against the baseline, by the exact McNemar test. The absolute share is reported as a note. There is no fixed-size limit on the rise as there is on the pass-rate drop (`max_drop`): flakiness exists only in a stochastic system, so a raw rise is always partly noise, and in simulation a 10-point limit falsely blocked an unchanged system several times as often as the test alone.

**The report states the gate's blind spot.** Each paired comparison prints the approximate smallest drop the test detects with 80% power, from the observed share of discordant cases (floored at 10%). It changes no decision; it keeps "not significant" from being read as "no change".

**Cost is computed at run time and stored.** Adapters report what they can observe (calls, tokens). `run_eval` measures latency for model calls and prices tokens from `evalgate.toml`. Storing the dollar figure on each row means two runs made under different prices are still compared on what they cost when they ran. A model with no price stops the run, because a cost reported as zero is worse than no report.

**Latency is recorded only for model calls.** Offline systems get 0 so their results stay byte-for-byte reproducible, which the determinism and replay tests rely on.

**Timeouts are per call, with abandoned threads.** Each call gets its full budget from its own start. A hung call is left running in a daemon thread and its answer discarded; the alternative, a pool that waits, lets one hung call time out every case queued behind it (a test covers this).

**Verification has two halves.** Regrading catches an edited file; re-running a seeded sample catches a file the current code no longer produces. Neither catches both. The manifest's golden-set hash catches a result measured on a different set of cases, in `verify` against the current file and in `gate` between the two runs. The manifest also records the git commit and the model ids that answered, so a result can be traced to the code and model snapshot that produced it.

**A judge is fitted, held out, and licensed before it may block.** The rubric judge's threshold and weights are fitted to minimize a stated cost of mistakes, quality is measured on grouped held-out folds, and the calibration file is bound to the rubric file by its SHA-256. Details and reasons are in `JUDGES.md`.

**Hybrid grading short-circuits.** Code checks run first, and a draft that fails one is never sent to the judge. That saves judge calls, makes those verdicts deterministic, and records which criterion failed. `hybrid.py` imports the `Judge` port type; it is the one domain module that does.

**Validation happens at the boundary.** `adapters/jsonl.py` rejects an unknown intent, a duplicate id, or an order number with no digits, naming the file and line. Domain code then trusts its inputs.

**The baseline is recomputed, not stored.** On a pull request the script reads the system config from the base commit with `git show` and runs it over the pull request's golden set. Storing a baseline results file would let it go stale, and comparing runs over different golden sets would confuse "the system changed" with "the data changed". `compare_paired` refuses runs whose case ids differ.

**The policy comes from the base commit.** A pull request that edits `evalgate.toml` is judged by the old thresholds. Loosening a threshold is then its own reviewed change.

**Results are one JSON object per case.** A pass rate cannot be audited; a row per case can. The gate report lists the newly failing case ids so a reviewer can open them.

**The gate report starts with a hidden marker.** The workflow finds its earlier comment by that marker and updates it, so a pull request has one report, not one per push.

**README numbers are generated.** `scripts/sync_readme.py` rewrites the result blocks from real runs, and a test fails when the README and the code disagree.

**The pull-request workflow uses the `pull_request` trigger.** That trigger gives a pull request from a fork a read-only token and no secrets [6]. `pull_request_target` would give fork code a write token and secrets, which is the pattern behind "pwn request" compromises [9]. The comment step is allowed to fail on forks; the job summary [10] still carries the report.

**The workflows use the standard checkout action.** v1 used Git's SHA-256 object format, which `actions/checkout` cannot fetch, and checked out with plain git. This repository uses the default SHA-1 format, so the workflows use `actions/checkout` with full history (the gate reads files from the base commit).

## Trust boundaries

| Boundary | Risk | Control |
|---|---|---|
| Data files | Malformed or mislabeled rows | Validation on load; data integrity tests |
| Rules file | Bad pattern, unknown intent | Validation on load, including the capture-group count |
| Customer email to the LLM | Prompt injection | Email wrapped in tags; prompt says treat it as data; output constrained to a schema and re-validated. No injection cases in the golden set yet |
| LLM output | Malformed or off-schema JSON | Schema-constrained output [7] plus validation in the adapter |
| API key | Leak | Read from the environment only; `.env` ignored; a test scans tracked files for key-shaped strings |
| Pull request from a fork | Secret theft, threshold tampering | `pull_request` trigger; read-only token; policy from the base commit |
| Customer data | Publication | `data/private/` ignored; a test rejects email addresses and phone numbers in `data/` |

## What is deliberately missing

- No database, service or dashboard. Files and exit codes are enough at this size.
- No process pool. `--workers` runs calls on threads, which suits I/O-bound model calls. CPU-bound systems would need processes.
- No retry logic in the LLM adapter. The SDK's own retry behavior applies; anything more belongs with the caching layer described in `SCALING.md`.
- No plugin system for graders. Two graders do not justify one.

Source numbers refer to the reference list in the [README](../README.md#references).
