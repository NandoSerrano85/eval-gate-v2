# How large AI labs and public-sector eval institutes build eval harnesses and regression gates (as of Dec 2026)

Scope: Anthropic, OpenAI, Google/DeepMind, Meta, Microsoft, UK AISI (Inspect AI), METR, Stanford HELM, Epoch AI, Sierra (tau-bench). The aim is to find practices that "eval-gate v2" could adopt. It is a dependency-free Python harness of about 4k lines of core code (about 6.8k lines of `.py` in the repo, tests included), with a 60-case golden set, Wilson CIs, a paired McNemar gate, repeats with majority vote, and hybrid code-then-judge grading with judge calibration.

Access note: in this session, arxiv.org, inspect.aisi.org.uk, openai.com, platform.openai.com and developers.openai.com could not be reached (DNS blocked by the sandbox network policy). Inspect AI docs were read from source at raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/*.qmd, which is the same content as the docs site. Findings on OpenAI, arXiv papers, METR, Epoch, HELM, Google and Microsoft come from web-search result snippets rather than full-page reads. They are marked "(search snippet)" where that matters.

---

## 1. Anthropic: "Demystifying evals for AI agents" and "Adding error bars to evals"

### Takeaway
Anthropic's two main public eval documents map almost one-to-one onto eval-gate v2's design: code > model > human graders, trials, pass@k vs pass^k, regression vs capability suites, reading transcripts, and paired differences with power analysis. Three things are missing from eval-gate v2 and cheap to add:
- explicit pass^k reporting;
- clustered standard errors when cases share a source;
- a power or minimum-detectable-effect (MDE) statement next to the gate.

### Cited Findings
**"Demystifying evals for AI agents"** (Anthropic Engineering, Jan 9, 2026; Grace, Hadfield, Olivares, De Jonghe) — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **Vocabulary:**
  - task: a single test with inputs and success criteria;
  - trial: one attempt; several are run because outputs vary;
  - grader: scores one aspect, and a task may have several;
  - transcript (trace/trajectory): the full record of a trial;
  - outcome: the final environment state, e.g. "whether a reservation actually exists in a database, not whether the agent said it was booked";
  - evaluation harness vs agent harness;
  - evaluation suite.
- **Three grader types:**
  - code-based: fast, cheap, objective, reproducible, but brittle to valid variation;
  - model-based: flexible, but non-deterministic, more expensive, and "needs human calibration";
  - human: gold standard, but slow and expensive.
  - Scoring can be weighted, binary (all graders must pass) or hybrid.
- **pass@k vs pass^k:**
  - pass@k is the probability of at least one success in k attempts; it rises with k.
  - pass^k is the probability that all k trials succeed; it falls with k. Example: 75% per-trial success gives pass^3 ≈ 42%.
  - The two are equal at k=1. Use pass^k "when consistency is essential, such as customer-facing agents."
- **Capability vs regression evals:**
  - Capability evals start at a low pass rate. Regression evals "should sit near 100%."
  - High-passing capability evals can "graduate" into the regression suite that runs continuously.
- **Starting size:** "20–50 simple tasks drawn from real failures is a strong start." Large, hard suites are needed later, for smaller effects. Sources for tasks: manual pre-release checks, bug trackers, support queues.
- **Unambiguous tasks:** two domain experts should independently reach the same pass/fail verdict, and everything the grader checks should be stated in the task.
- **Reference solution:** each task should have one, to prove it is solvable and that the graders work.
- **Broken tasks:** "Treat a 0% pass rate across many trials as a likely broken task." The article cites 0% pass@100 as the signal.
- **Balanced problem sets:** test both where a behavior should occur and where it should not, to avoid one-sided optimization.
- **Trial isolation:** start each trial from a clean environment. Shared state or shared resource limits make trials non-independent. In one example, an agent read git history left by earlier trials.
- **Grading practice:**
  - Grade the outcome, not the path. Use partial credit for multi-part tasks.
  - Give LLM judges an "Unknown" option to reduce hallucinated grades.
  - Grade each rubric dimension with a separate judge.
  - Make graders resistant to bypasses.
  - Double-check graders for bugs: Opus 4.5 scored 42% on CORE-Bench because of rigid grading and ambiguous specs, then 95% after fixes and a less constrained scaffold.
- **Transcripts and saturation:**
  - Read transcripts from many trials; failures "should seem fair."
  - A 100% eval tracks regressions but gives no improvement signal. Near saturation, real gains show up as small score increases, so add harder tasks.
  - Don't take scores at face value until someone has read the transcripts.
- **Process:**
  - Eval-driven development: write the eval before the capability exists.
  - Treat evals like unit tests.
  - Layer evals with production monitoring, A/B tests, user feedback, transcript review and human studies ("Swiss cheese model").

**"A statistical approach to model evaluations"** (Anthropic, Nov 19, 2024; companion paper Miller, "Adding Error Bars to Evals," arXiv:2411.00640) — [Anthropic](https://www.anthropic.com/research/statistical-approach-to-model-evals)
1. Report the standard error of the mean with every score; 95% CI = mean ± 1.96·SEM.
2. Cluster standard errors on the unit of randomization when questions share a passage or source. On popular evals, clustered SEs were "sometimes over three times larger" than naive ones.
3. Reduce within-question variance by resampling each question several times and averaging (Inspect's `epochs`), or by using next-token probabilities when there is no chain of thought.
4. Use paired differences when two models answer the same questions. Pairing removes question-difficulty variance. Frontier models show between-model question-score correlations of about 0.3–0.7, so pairing is "free" variance reduction. Report the mean difference, its SE, CI and correlation.
5. Use power analysis to choose the number of questions and resamples, and whether a limited eval is worth running at all.

### Inferences
- eval-gate v2 already does items 1 (Wilson, which is better than CLT at n=60 and near p≈1), 3 (repeats) and 4 (paired McNemar). The gaps are item 2 (clustering) and item 5 (power).
- **Clustering:** if golden cases come from the same email thread, customer or template, a cluster ID column plus a cluster-robust SE is about 30–50 lines of stdlib code. A cluster bootstrap is an alternative.
- **Power:** a `power` subcommand or report line could state "with n=60 and the observed discordance rate, the gate can detect a drop of ≥X pp at 80% power." This is about 40 lines using normal-approximation McNemar power: n ≈ (z_α·√p_d + z_β·√(p_d − δ²))² / δ², where p_d is the discordant-pair proportion. This formula is standard statistics, not from the Anthropic post. It tells users whether max_drop is achievable and keeps them from over-reading a "pass."
- **pass^k:** with `--repeats N`, eval-gate already has what it needs. Adding pass^k next to majority-vote accuracy is a few lines and fits a customer-facing email system, where consistency matters.
- **Broken-task detector:** the "0% across many trials" heuristic, plus "this case flips on every run," is effectively what flaky-share measures. Adding an "always-fails across N repeats and M recent runs → suspect label/grader" flag is cheap.
- **Capability vs regression split:** a `suite: regression|capability` tag per case would let the gate block only on regression cases and only report on capability cases. This prevents hard aspirational cases from causing gate noise.

### Gaps
- arxiv.org could not be reached, so the Miller paper's exact power-analysis formulas and numeric examples were not read directly. The summary above is from Anthropic's blog version.
- I found no newer (2026) Anthropic statistics guidance superseding the Nov 2024 post.

---

## 2. UK AISI Inspect AI: architecture and what is minimal and borrowable

### Takeaway
Inspect separates a task into dataset, solver and scorer, with epochs plus reducers, typed sample outcomes (scored, error, unscored), a retry/error budget, a model-call cache keyed on everything that affects output, and resumable eval sets. Several small ideas are worth copying:
- the explicit "unscored" state for grader failures;
- `fail_on_error` thresholds;
- `at_least_k` / `pass_k` reducers;
- clustered stderr / Wilson CIs;
- a deterministic response cache key.

### Cited Findings
All from the Inspect AI docs source on GitHub (`docs/*.qmd`, main branch, read Dec 2026) — [metrics.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/metrics.qmd), [scoring-policy.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/scoring-policy.qmd), [handling-errors.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/handling-errors.qmd), [eval-sets.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/eval-sets.qmd), [caching.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/caching.qmd), [scorers.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/scorers.qmd)

- **Scorer forms:** answer extraction by heuristics, text similarity, model grading against a description of the ideal answer, or another rubric (e.g. valid file format). Scorers attach metrics such as `accuracy()` and `stderr()`. — scorers.qmd
- **Built-in metrics** — metrics.qmd:
  - `stderr()` with an optional `cluster="<metadata field>"` for clustered SEs;
  - `bootstrap_stderr()` (1000 samples by default, `seed=` for reproducibility);
  - `ci()`, a Student-t interval with n−1 df, or clusters−1 when clustered, or `method="bootstrap"`;
  - `ci_wilson()`, recommended for binary scores ("bounds always stay within [0,1] and remain well calibrated for small samples and proportions near 0 or 1"), with clustering via an effective sample size;
  - `frequency()`;
  - `krippendorff_alpha()` for multi-judge agreement;
  - `grouped(accuracy(), "category")` for per-category breakdowns.
- **Epoch reducers** combine per-sample scores across epochs: mean (default), median, mode, majority (more than half, otherwise unscored), max, min, `pass_at_{k}`, `pass_k_{k}` (probability all k attempts succeed, citing the tau-bench paper), `at_least_{k}`, and collect. Several reducers can run at once, e.g. `Epochs(5, ["at_least_2","at_least_5"])`. A "headline metric" can be pinned to a specific reducer. — metrics.qmd
- **Three scorer outcomes** — scoring-policy.qmd:
  - a Score, which counts in the denominator;
  - raise, which records `sample.error` and leaves the denominator; it is subject to retry and `fail_on_error`;
  - `Score.unscored()`, a NaN excluded from metrics, e.g. `reason="grader_failed"` when the judge's output can't be parsed.
- **Wrong format is still wrong:** format failures and empty outputs are `INCORRECT`/`NOANSWER` and stay in the denominator. — scoring-policy.qmd
- **Errors** — handling-errors.qmd:
  - `fail_on_error` takes True (default: fail on any error), False, a proportion (0.1 means fail if more than 10% of samples error) or a count.
  - `retry_on_error=N` retries samples.
  - `score_on_error` scores partial state.
  - `--incomplete-max` guards against silently completing a systemic outage.
- **Retry caveat**, quoted from handling-errors.qmd: retries "carry with them some risk of distribution shift… inputs could then potentially have a higher chance of success because they will be 're-rolled' more frequently… do some post-hoc analysis to ensure that retried samples don't have significantly different results."
- **Caching** — caching.qmd:
  - The cache key covers model name and base URL, constructor args, the full message history, the epoch number ("for ensuring distinct generations per epoch"), generate config (temperature, top_p…), and tools/tool_choice.
  - The default expiry is 1 week.
  - The docs warn that model aliases (e.g. `gpt-5.5`) silently change versions, so use pinned version names.
  - The cache is useful "when you are iterating on a scorer."
- **Eval sets** — eval-sets.qmd: the log directory is the durable record of completed work, and re-running resumes only incomplete work. Defaults are 10 retry attempts and immediate retries. A standalone static log viewer can be bundled.

### Inferences
- **Highest-value borrow, the "unscored" vs "failure" distinction.** eval-gate v2 scores crashes and timeouts of the *system under test* as failures, which matches Inspect, where solver errors count against the model under `score_on_error`. Judge failures are different: a judge timeout or unparsable verdict on a reply draft should be "unscored/grader_failed," counted and capped by a threshold, not a failure of the system. Otherwise judge flakiness leaks into the McNemar gate. Cost: about 20–40 lines plus a gate rule `max_unscored_share`.
- **`fail_on_error`-style threshold:** eval-gate already has a crash-rate rule, so this is aligned. Consider adding an `--incomplete-max` equivalent, so a run where most cases errored (provider outage) is marked invalid rather than "the PR regressed."
- **Reducers:** eval-gate's per-case majority vote equals Inspect's `majority`/`mode`. Reporting `pass_k` (all-of-N) and `at_least_k` as extra columns is cheap, about 10 lines.
- **Response cache keyed as Inspect does** (model id pinned, full prompt, params, repeat index): a stdlib sqlite or JSONL cache of about 60–100 lines. It makes regrading, judge-prompt iteration and `verify` re-runs nearly free. Include the repeat index in the key, or repeats collapse into identical cached answers.
- **Per-category breakdown** (`grouped`): eval-gate's failure taxonomy covers part of this. Per-intent accuracy with a Wilson CI is about 15 lines.
- **Not worth it at 60–500 cases:** sandboxes, Docker, eval-set orchestration across models, the log viewer, and Krippendorff's alpha. Cohen's kappa already covers one judge vs one human.

### Gaps
- I did not read Inspect's log-format docs (`.eval` format and schema) in detail. eval-logs.qmd could not be fetched via the GitHub API (repo access not enabled), and its raw URL was not tried.

---

## 3. OpenAI: Evals API graders, eval best practices, HealthBench, SWE-bench Verified

### Takeaway
OpenAI's grader taxonomy matches eval-gate's hybrid approach: string_check, text_similarity, score_model and label_model, python, and multi graders, layered with a pass threshold. The two strongest lessons for a small harness come from OpenAI's own benchmark history:
1. Human-validate every golden item. SWE-bench Verified was later found to have material issues in many items.
2. Rubric-of-atomic-criteria grading (HealthBench) with a meta-eval of the judge against expert labels.

### Cited Findings
- **Graders (search snippet):**
  - The Evals API offers string_check, text_similarity, score_model (numeric score from a model), label_model, python, and multi graders.
  - OpenAI's guide recommends iterating on a model-grader prompt by building "a model grader eval," i.e. an eval of the judge itself. — [OpenAI Graders guide](https://developers.openai.com/api/docs/guides/graders)
- **Cookbook "Eval Driven System Design" (search snippet):** it pairs string_check and text_similarity graders for structured fields (totals, merchant names) with a score_model grader for completeness of extraction. — [OpenAI Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection)
- **SWE-bench Verified, Aug 2024 (search snippet):**
  - A 500-item subset "verified to be non-problematic by our human annotators."
  - 93 Python developers screened items for under-specified issue descriptions and for unit tests that reject valid solutions.
  - Each sample was labeled 3 times by separate annotators. — [OpenAI](https://openai.com/index/introducing-swe-bench-verified/)
- **"Why we no longer evaluate SWE-bench Verified," Feb 2026 (search snippet):**
  - OpenAI stopped reporting the benchmark.
  - In an audit of 138 problems, 59.4% "contained material issues in test design and/or problem description."
  - It says the benchmark is "increasingly contaminated" and recommends SWE-bench Pro. — [OpenAI](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- **Independent audit (search snippet):** UTBoost found insufficient tests in 26/500 (5.2%) of SWE-bench Verified instances. — [UTBoost, arXiv 2506.09289](https://arxiv.org/html/2506.09289v1)
- **HealthBench, May 2025 (search snippet):**
  - 5,000 conversations, 262 physicians, 48,562 unique rubric criteria.
  - Each criterion carries a point value between −10 and +10; negative points penalize undesirable behavior.
  - A model grader checks each criterion independently.
  - A meta-evaluation compares the grader to physicians: a GPT-4.1 grader reached macro F1 ≈ 0.71, roughly matching physician–physician agreement. Secondary reports put both physician–physician and model–physician agreement in a 55–75% range. — [HealthBench paper](https://arxiv.org/html/2505.08775v1); [OpenAI](https://openai.com/index/healthbench/)

### Inferences
- **The SWE-bench lesson applies directly to a 60-case golden set.** Even a heavily human-validated set had many problematic items on re-audit. Cheap mitigations:
  - (a) a periodic "label audit" that dumps cases where the system and gold disagree on every repeat, for human re-review;
  - (b) per-case provenance fields (who labeled, when, ambiguity note);
  - (c) double-labeling a sample and reporting human–human agreement as the ceiling for judge agreement, which is HealthBench's framing. This is about 30 lines plus labeling effort.
- **HealthBench-style rubrics for reply drafts:** replace one holistic judge score with a short list of atomic yes/no criteria per case. Examples: "mentions order number," "does not promise refund," "apologizes if delay." Some can be negative-weighted. Graded one criterion per judge call, or batched, this matches Anthropic's "separate judge per dimension." Many criteria could become code checks, which shrinks judge usage. Cost is moderate: a schema change plus rubric authoring. It is worth it only if reply-draft quality is a gate criterion.
- **Model aliases:** see the Inspect caching note. Pin judge and system model versions in the results manifest so verify/regrade detects silent model drift.

### Gaps
- platform.openai.com and developers.openai.com could not be reached, so I could not read the current "evaluation best practices" page in full or confirm exact grader field names (e.g. pass_threshold semantics). The findings above come from search snippets.
- I did not confirm whether openai/simple-evals is still maintained in 2026. (I recall it was announced in 2025 as no longer updated for new models, but did not verify this.)

---

## 4. tau-bench / tau2-bench (Sierra): pass^k

### Takeaway
pass^k measures reliability, not peak capability. It drops sharply with k even for strong models, which is the main argument for reporting it for customer-facing systems.

### Cited Findings
- tau-bench (Sierra, ICLR 2025) introduced pass^k to measure "the consistency and robustness of the agent across k i.i.d. trials." gpt-4o function calling reached about 61% pass^1 on τ-retail and about 35% on τ-airline, and dropped to about 25% pass^8 on τ-retail. — [tau-bench paper](https://export.arxiv.org/pdf/2406.12045); [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf)
- Sierra's later blog says top models have since crossed 80% pass^1 on retail but still "struggle with consistent reliability across multiple runs." — [Sierra blog](https://sierra.ai/blog/tau-bench-shaping-development-evaluation-agents)
- Inspect implements this as the `pass_k_{k}` reducer, citing the tau-bench paper. — [Inspect metrics.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/metrics.qmd)

### Inferences
- **The estimator.** As I recall it from the tau-bench paper (not re-verified this session, since arxiv.org was blocked), it is the unbiased combinatorial estimator: per task, with n trials and c successes, pass^k = C(c,k)/C(n,k), averaged over tasks. This mirrors the Codex pass@k estimator 1 − C(n−c,k)/C(n,k). Both are a few lines with `math.comb`.
- **Recommendation for eval-gate:** with `--repeats N`, report pass@1 (mean per-trial accuracy), majority-vote accuracy and pass^N. Gating on pass^k is optional; reporting it costs nothing extra in compute.

### Gaps
- tau2-bench (the dual-control follow-up) was not researched in depth this session.

---

## 5. HELM, Epoch AI, METR: reproducibility, reporting, time-horizon metrics

### Takeaway
All three emphasize publishing raw requests and responses, pinning exact code revisions and configs, and repeated runs. Epoch finds that the scaffold and API provider move scores more than anything else. METR's time-horizon metric is a capability-trend tool, not a regression gate, so it is not relevant to a 60-case classifier/extractor.

### Cited Findings
- **HELM:** "we release all raw model prompts and completions publicly for further analysis, as well as a general modular toolkit." It used standardized few-shot prompting across all models (17M model calls, 12B tokens). — [HELM paper, arXiv 2211.09110](https://arxiv.org/abs/2211.09110v2)
- **HELM leaderboards, Dec 2025 (search snippet):** later leaderboards keep "full transparency into all LLM requests and responses," reproducible via the open-source framework. — [Stanford CRFM feed](https://crfm.stanford.edu/feed)
- **Epoch, "Why benchmarking is hard" (search snippet):**
  - The scaffold has the largest single effect: up to 11% for GPT-5 and up to 15% for Kimi K2 Thinking on SWE-bench Verified from switching scaffolds alone.
  - The two most impactful components are "scaffolds and API providers."
  - Per-model harness customization risks hill-climbing. — [Epoch AI](https://epoch.ai/gradient-updates/why-benchmarking-is-hard)
- **Epoch hub (search snippet):**
  - Most models are run multiple times per benchmark (16× on GPQA Diamond and Mock AIME, 8× on MATH Level 5).
  - Each internal evaluation is linked to the exact git revision it ran with.
  - Inspect task definitions are published for several benchmarks. — [Epoch benchmarking hub](https://epoch.ai/benchmarks/about); [hub update](https://epoch.ai/blog/benchmarking-hub-update)
- **METR (search snippet):**
  - The 50% time horizon is the human-expert task length at which a fitted logistic curve (success vs log human time) crosses 50%.
  - The original 2025 paper used 170 tasks with about 8 runs per model per task.
  - It found about a 7-month doubling time for 2019–2025. 80% horizons are about 5× shorter.
  - Time Horizon 1.1 is the current version. — [METR paper](https://arxiv.org/html/2503.14499v1); [METR time horizons](https://metr.org/time-horizons/)

### Inferences
- eval-gate's SHA-256 manifest of the golden set is the HELM/Epoch reproducibility practice in miniature. Cheap extensions:
  - (a) record the git SHA of the harness and system, the pinned model IDs, prompt-file hashes, and the judge prompt hash in every results file;
  - (b) store raw request/response per case, compressed JSONL (gzip in stdlib), so regrade needs no API calls.
  - About 30 lines in total.
- **Epoch's "API provider matters" finding:** if the system can run through different providers or regions, record the provider in the manifest. The gate should refuse to compare runs whose model ID or provider differ, or warn loudly.
- **METR horizon metrics:** not applicable. The adaptable idea is "fit success vs difficulty." For eval-gate, tagging cases with a difficulty bucket and reporting accuracy per bucket is the cheap analogue.

### Gaps
- METR's and Epoch's full methodology pages were not read directly; only search snippets were available. Doubling-time figures for TH 1.1 from aggregators are not included.

---

## 6. Google/DeepMind, Meta, Microsoft: autoraters, variance, regression testing

### Takeaway
Public guidance from these three is thinner and more product- or research-oriented:
- Google: autorater (FLAMe) research, plus Vertex's judge tooling with response-flipping and multi-sampling.
- Meta: variance quantification across 280 models.
- Microsoft: Foundry evaluators with versioned golden datasets in CI/CD.

None contradicts eval-gate's design. Google's "flip half the pairwise calls" and "multi-sample the judge" are directly borrowable.

### Cited Findings
- **Google DeepMind FLAMe (2024):**
  - Foundational autorater models trained on more than 100 quality-assessment tasks and 5M+ human judgments.
  - They outperformed popular proprietary LLM judges on 8 of 12 autorater benchmarks.
  - They showed less bias than those judges on the CoBBLEr bias benchmark (pairwise order, length, irrelevant context). — [FLAMe, arXiv 2407.10817](https://arxiv.org/html/2407.10817v1); [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.949.pdf)
- **Vertex AI Gen AI evaluation service (search snippet):**
  - The judge model is configurable.
  - "Response flipping" swaps baseline and candidate in half of pairwise judge calls to reduce position bias.
  - Multi-sampling uses a default of 4 judge samples to improve consistency.
  - Judges can be tuned on your own data. — [Vertex docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/configure-judge-model?hl=ja)
- **Google Cloud blog (search snippet):** it describes rubric-driven autoraters and a section on scrutinizing your autorater to build trust. — [Google Cloud blog](https://cloud.google.com/blog/products/ai-machine-learning/how-to-evaluate-your-gen-ai-at-every-stage)
- **Meta "Quantifying Variance in Evaluation Benchmarks"** (Madaan et al., Meta GenAI et al., NeurIPS 2024 workshop):
  - Studied 13 benchmarks and 280 models, including seed-varied 7B models.
  - Argues variance is rarely quantified even though it "dictates whether differences in performance are meaningful."
  - Reformulating multiple-choice as completion reduced variance for small models.
  - Item-analysis and IRT methods "were found to be ineffective for reducing variance." — [arXiv 2406.10229](https://arxiv.org/abs/2406.10229)
- **Microsoft Foundry (search snippet):**
  - Evaluations pair a versioned dataset (JSONL with query/response/ground_truth) with built-in or custom evaluators.
  - Cloud evaluations are recommended for CI/CD and pre-deployment testing.
  - An Azure DevOps extension runs offline agent evals in pipelines; its sample config references `golden-dataset-medium.json`. — [Foundry cloud evaluation](https://learn.microsoft.com/en-us/azure/foundry/how-to/develop/cloud-evaluation); [Azure DevOps evaluation](https://learn.microsoft.com/en-us/azure/ai-foundry/how-to/evaluation-azure-devops)

### Inferences
- **Judge calibration:** eval-gate's position-swap check matches Vertex's response flipping. Two cheap upgrades:
  - (a) for any pairwise or ordered judging in the gate itself, randomize or alternate order per case rather than only probing it;
  - (b) optionally multi-sample the judge (e.g. 3) only on cases where the first verdict is low-confidence or "Unknown." That costs extra calls only on uncertain cases.
- **Meta's finding that IRT doesn't help reduce variance** suggests not over-engineering with item-response models at 60–500 cases. Paired tests plus repeats are the better spend.
- **Versioned golden sets:** this already matches Microsoft's pattern. Adding a `golden_set_version` field alongside the SHA makes manifests human-readable.

### Gaps
- I found no single official DeepMind or Meta document on regression-gate statistics or golden-set curation for product features.
- Vertex details come from a Japanese-locale docs page seen via search snippet. The English original was not read.

---

## 7. Failure modes the orgs warn about

### Takeaway
The recurring warnings are:
- grader bugs and rigid graders (Anthropic: CORE-Bench 42%→95%);
- broken or ambiguous tasks (SWE-bench Verified re-audit: 59.4% of 138 audited problems had material issues);
- contamination (OpenAI on SWE-bench Verified);
- saturation (Anthropic);
- harness/scaffold sensitivity and hill-climbing (Epoch);
- retries biasing results (Inspect);
- shared state between trials (Anthropic);
- silent model-alias drift (Inspect caching docs).

### Cited Findings
- Grader bugs and rigid grading: Opus 4.5 scored 42% on CORE-Bench, then 95% after grading and spec fixes plus a less constrained scaffold. Read transcripts; failures should "seem fair." — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Broken tasks: 0% pass@100 is "a likely broken task." — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Material test or description issues in 59.4% of 138 audited SWE-bench Verified problems; increasing contamination. — [OpenAI (search snippet)](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- Saturation: "a 100% eval tracks regressions but gives no improvement signal." — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Hill-climbing via per-model harness customization. — [Epoch AI (search snippet)](https://epoch.ai/gradient-updates/why-benchmarking-is-hard)
- Retries re-roll bug-triggering inputs and shift the distribution. — [Inspect handling-errors.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/handling-errors.qmd)
- Shared state or resources between trials cause correlated failures or inflated scores. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Model aliases change versions silently, which invalidates caches and comparisons. — [Inspect caching.qmd](https://raw.githubusercontent.com/UKGovernmentBEIS/inspect_ai/main/docs/caching.qmd)
- Naive SEs understate uncertainty when items are clustered (more than 3× in some evals). — [Anthropic](https://www.anthropic.com/research/statistical-approach-to-model-evals)

### Inferences
- **Goodharting a 60-case golden set** is the most realistic risk for eval-gate, because developers see failing case IDs in PRs and can tune prompts to them. Cheap mitigations:
  - (a) a small held-out "canary" split, e.g. 20–30% of cases, that is graded in CI but whose per-case details are not printed in PR comments, only aggregate pass/fail;
  - (b) periodically graduate new real-world failures into the set (Anthropic's "tasks from real failures").
  - Cost: a split field plus a reporting filter, about 20 lines.
- **Contamination** matters less for a private golden set, but don't paste golden cases into prompts or few-shot examples. A check that no golden input text appears verbatim in `prompts/` is about 10 lines and guards against accidental leakage.
- **Retry bias:** if eval-gate retries timeouts, log retry counts per case and report the pass rate of retried vs non-retried cases, which is Inspect's suggested check. Or don't retry, and count timeouts as failures, as eval-gate currently does.

### Gaps
- None beyond those noted in the sections above.

---

## 8. Practice-by-practice cost/benefit for eval-gate v2 (60–500 cases)

### Takeaway
Most valuable per line of code: unscored-judge handling, pass^k columns, MDE/power line, run manifest with pinned model IDs and raw I/O, response cache, and a held-out canary split. Avoid: IRT, sandboxes, multi-judge panels with Krippendorff's alpha, and time-horizon fitting.

### Cited Findings
- The cost estimates below are my own inference. The practices come from the sources cited in sections 1–7.

### Inferences
| Practice (source) | Approx. cost in a ~4k-line stdlib harness | Worth it at 60–500 cases? |
|---|---|---|
| Judge failure → "unscored/grader_failed," excluded from the denominator, capped by a `max_unscored_share` gate rule (Inspect scoring policy) | 20–40 LOC | **Yes, high.** Stops judge flakiness from showing up as system regressions. |
| pass^k and at_least_k columns from existing repeats (tau-bench, Anthropic, Inspect reducers) | 10–20 LOC, `math.comb` | **Yes.** Zero extra compute. |
| Power / MDE line for the McNemar gate (Anthropic/Miller #5) | 30–50 LOC | **Yes.** Tells users whether max_drop is detectable at n=60. Likely finding: only large drops are detectable, which argues for growing to 150–300 cases. |
| Clustered SE / cluster bootstrap on a `cluster_id` (Anthropic/Miller #2, Inspect `stderr(cluster=)`) | 30–50 LOC | Only if cases share threads, templates or customers. Otherwise skip. |
| Run manifest: harness git SHA, system SHA, pinned model IDs and provider, prompt and judge-prompt hashes, golden SHA (HELM, Epoch, Inspect caching) | 20–30 LOC | **Yes.** Cheap and prevents apples-to-oranges gates. The gate should refuse or warn on mismatched model IDs. |
| Raw request/response store (gzip JSONL) enabling offline regrade (HELM) | 20–40 LOC; a few hundred KB per run at 60×N cases | **Yes.** Space is trivial at this scale. |
| Response cache keyed on (model ID, full prompt, params, repeat index) (Inspect caching) | 60–100 LOC with sqlite3/JSONL | Yes for dev and judge iteration. Disable in the CI gate or include the repeat index so repeats stay independent. |
| Capability vs regression tag per case; gate only on regression (Anthropic) | 10–20 LOC | **Yes.** Lets hard new cases go in without blocking PRs. |
| "Suspect case" report: always-fails across N repeats and recent runs, or always-flips → human label audit (Anthropic 0% pass@k; SWE-bench Verified audit) | 20–40 LOC | **Yes.** Directly targets the most common failure, bad gold labels. |
| Held-out canary split with aggregate-only reporting (inference vs Goodharting) | 15–25 LOC | Yes once the set exceeds about 100 cases. At 60 it costs too much power. |
| Atomic rubric criteria with ± weights for reply drafts, many converted to code checks (HealthBench, Anthropic) | Moderate: schema plus authoring | Only if reply quality is gated. Lowers judge cost by moving criteria to code. |
| Judge "Unknown" option plus escalate-to-multi-sample on Unknown or low confidence (Anthropic, Vertex) | 20–30 LOC | Yes. Cost only on uncertain cases. |
| Per-category / per-intent Wilson CIs (Inspect `grouped`) | 10–20 LOC | Yes, cheap. With 60 cases, warn that per-category CIs are very wide. |
| Human–human agreement on a double-labeled subset as the ceiling for judge kappa (HealthBench) | Labeling effort plus ~10 LOC | Yes for the judge-calibration story. |
| `fail_on_error` / incomplete-max style "run invalid" status vs "regressed" (Inspect) | 10–20 LOC | Yes. Separates outage from regression. |
| IRT / item analysis (Meta found ineffective for variance) | High | **No.** |
| Sandboxes, eval-set orchestration, log viewer, Krippendorff multi-judge (Inspect) | High | **No**, not at this scale and task type. |
| METR-style time-horizon fitting | Medium | **No.** Not relevant to classification/extraction. |

### Gaps
- I did not inspect eval-gate v2's source code in detail. Cost estimates assume the architecture described in the task brief.
