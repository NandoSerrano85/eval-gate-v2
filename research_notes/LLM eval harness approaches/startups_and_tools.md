# How LLM eval startups and open-source tools approach harnesses, CI gating, datasets, caching and production-to-eval loops (as of Dec 2026)

Method note: research ran on 2026-12-21. WebSearch worked; WebFetch was blocked by the session's network allowlist for promptfoo.dev and hamel.dev, so I could not read those pages directly. Findings on them come from search-result extracts of the primary pages (URLs cited), not full reads. Vendor docs are treated as "what the product does"; vendor comparison blogs and SEO roundups are flagged as weak sources.

## 1. Which tools/startups are still active in late 2026, and what was acquired or shut down?

### Takeaway
2026 was a consolidation year. Most independent eval/observability startups were bought by model labs (OpenAI bought Promptfoo, Anthropic took Humanloop's team) or by observability/data infrastructure vendors (ClickHouse bought Langfuse, Cisco/Splunk bought Galileo, Dynatrace bought Arize, LogicMonitor bought Openlayer, CoreWeave bought W&B). The open-source cores (Promptfoo, Langfuse, Phoenix, Opik, DeepEval, Inspect, Ragas) all still ship. For a dependency-free harness this cuts in favour of owning a small core and treating any vendor as optional.

### Cited Findings
- **Promptfoo → OpenAI.** OpenAI announced on 9 Mar 2026 that it would acquire Promptfoo and fold the technology into "OpenAI Frontier", its agent platform. The deal was subject to closing conditions and terms were not disclosed. OpenAI said Promptfoo stays open source under its current license and the team keeps building the OSS project. Promptfoo is described as an open-source CLI/library for evaluating and red-teaming LLM apps, used by more than 125k developers and 30+ Fortune 500 companies. — [OpenAI](https://openai.com/index/openai-to-acquire-promptfoo/); [TechCrunch](https://www.techcrunch.com/2026/03/09/openai-acquires-promptfoo-to-secure-its-ai-agents/); [The Next Web](https://thenextweb.com/news/openai-acquires-promptfoo-ai-security-frontier?type=AI)
- **Langfuse → ClickHouse.** Announced 16 Jan 2026. ClickHouse says the core stays "100% open-source under its existing MIT license" and self-hostable, and Langfuse Cloud keeps running as a standalone service. — [ClickHouse blog](https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability); [Langfuse blog](https://langfuse.com/blog/joining-clickhouse)
- **Galileo → Cisco (Splunk).** Cisco completed the acquisition on 22 May 2026 and is folding Galileo into the Splunk Observability portfolio. Secondary sources say the product is now "Splunk Agent Observability". — [Cisco](https://www.cisco.com/site/us/en/about/corporate-development/acquisitions/galileo/index.html); [dev.to comparison](https://dev.to/shubhampalriwala/galileo-vs-braintrust-2026-splunk-agent-observability-or-braintrust-for-agent-evals-2e02)
- **Arize (Phoenix) → Dynatrace.** Closed 1 Oct 2026; reported price $915M. Dynatrace says Arize AX stays available standalone, Phoenix stays open source, and it will keep stewarding OpenInference. Sources describe Phoenix's license differently: TheNewStack calls it "source-available". — [Dynatrace](https://dynatrace.com/news/blog/dynatrace-completes-acquisition-of-arize); [ITPro](https://www.itpro.com/uk/business/acquisition/dynatrace-acquires-observability-firm-arize-in-usd915m-deal); [Arize blog](https://arize.com/blog/a-new-chapter-with-dynatrace/)
- **Openlayer → LogicMonitor.** Closed 4 Dec 2026 and announced 9 Dec 2026. — [startupsacquired.com](https://www.startupsacquired.com/deals/logicmonitor-acquires-openlayer) (secondary)
- **Helicone → Mintlify**, 3 Mar 2026. Helicone is reportedly in maintenance mode (security patches, bug fixes, new-model support only). — [llmtools.cc](https://llmtools.cc/blog/llm-observability-acquisitions-2026/) (secondary, unverified against a primary source)
- **Humanloop.** Secondary sources describe an acqui-hire: the team joined Anthropic and the platform was sunset on 8 Sep 2025. — [ai-evals.tools](https://ai-evals.tools/editorial/llm-evals-observability-company-acquisitions); [llmtools.cc](https://llmtools.cc/blog/llm-observability-acquisitions-2026/). My follow-up search did not surface the primary Humanloop/Anthropic announcement.
- **W&B (Weave) → CoreWeave.** Acquired in 2025; Weave continues under CoreWeave and is not open source. — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/best-ai-agent-evaluation-platforms/); [lilachbullock.com](https://www.lilachbullock.com/comet-vs-weights-and-biases/) (secondary)
- **Still independent.** Braintrust (reported $80M Series B led by ICONIQ, Feb 2026), Patronus AI (independent, $50M Series B, focused on hallucination/safety judges such as Lynx and GLIDER), Comet Opik (Apache-2.0, fully self-hostable, 20k+ GitHub stars), Ragas (OSS, RAG-focused), DeepEval/Confident AI. — [Atlan](https://atlan.com/know/ai-agent/ai-agent-evals/best-ai-agent-evaluation-platforms/) (secondary); [Opik README](https://raw.githubusercontent.com/comet-ml/opik/main/README.md)
- The secondary roundups have inconsistent dates and prices, and one warns readers to "verify key details against primary announcements". — [ai-evals.tools](https://ai-evals.tools/editorial/llm-evals-observability-company-acquisitions)

### Inferences
- Buyers fall into two camps. Model labs (OpenAI, Anthropic) bought the eval and red-team know-how. Observability vendors (Cisco/Splunk, Dynatrace, ClickHouse, LogicMonitor) bought eval as a feature of tracing. The standalone "eval dashboard" product category is shrinking, so a small team gains little by coupling to one SaaS.
- Every acquirer promised to keep the OSS core going. That suggests the part worth copying is the open-source harness pattern (assertions, cache, CI action, JSON results), not the hosted UI.

### Gaps
- No primary source found for the Humanloop sunset or the Helicone maintenance-mode claim.
- No confirmed 2026 status for HoneyHive or for Inspect-based startups; searches returned nothing primary.

## 2. How do tools cache LLM calls (keying, invalidation, storage)?

### Takeaway
Three patterns are common. Promptfoo uses a local disk cache keyed on provider, prompt, provider config and vars, with a TTL and `--no-cache`. Inspect uses an opt-in model-output cache with an expiry. DeepEval caches at the test-result level, keyed on test case content plus metric config. None is content-addressed on the system's own code. The cheap, robust version for a harness is a content-hash key over everything that can change the output, plus a separate per-repeat namespace.

### Cited Findings
- **Promptfoo, storage and invalidation.** A disk cache at `~/.promptfoo/cache`. `PROMPTFOO_CACHE_TTL` defaults to 14 days and `PROMPTFOO_CACHE_PATH` relocates it. `--no-cache` or `evaluateOptions.cache: false` forces misses, and `promptfoo cache clear` wipes it. — [promptfoo caching docs](https://www.promptfoo.dev/docs/configuration/caching)
- **Promptfoo, keying.** Entries use composite keys of provider identifier, prompt content, provider configuration and context variables where applicable. With `--repeat N > 1`, each repeat index gets its own cache namespace, so repeats are not served the same cached answer. Getting fresh calls on every run takes `--no-cache` together with `--repeat`. — [promptfoo caching docs](https://www.promptfoo.dev/docs/configuration/caching); [promptfoo llms-full.txt](https://www.promptfoo.dev/llms-full.txt)
- The docs versions disagree on the storage library (cache-manager vs keyv/keyv-file), so the backend has changed over time. — [promptfoo caching docs](https://www.promptfoo.dev/docs/configuration/caching); [mirror](https://promptfoo-docs.pages.dev/docs/configuration/caching)
- **Inspect AI.** Model-output caching is opt-in (`--cache` on the CLI or `cache=True` in `GenerateConfig`) with a 7-day default expiry. `inspect cache clear` requires `--all` or `--model`. Separately, `eval-set` and `eval-retry` re-run only failed or incomplete samples from log files, and checkpointing lets a crashed sample resume. — [Inspect caching](https://inspect.aisi.org.uk/caching.html); [eval sets](https://inspect.aisi.org.uk/eval-sets.html); [eval-retry](https://inspect.aisi.org.uk/reference/inspect_eval-retry.html); [checkpointing](https://inspect.aisi.org.uk/checkpointing.html)
- **DeepEval.** Caches graded test-run results rather than raw model calls. `CacheConfig(use_cache=...)` is off by default. Results are keyed by test-case content plus metric configuration, so they are reused only when both are unchanged. The CLI flag is `-c` for `deepeval test run`. — [DeepEval flags & configs](https://deepeval.com/docs/evaluation-flags-and-configs)
- **lmms-eval** documents a response cache as well, showing the pattern is common in OSS harnesses. — [lmms-eval caching.md](https://cdn.jsdelivr.net/gh/EvolvingLMMs-Lab/lmms-eval@main/docs/advanced/caching.md)

### Inferences
- **Key design for eval-gate.** `sha256(canonical_json({system_id, system_code_hash or prompt-file hash, model, decoding params, input, repeat_index}))`. Including `repeat_index` copies Promptfoo's per-repeat namespace and keeps `--repeats N` meaningful. Including the prompt/code hash removes the need for a TTL, because a content change invalidates the entry automatically. TTL exists mainly to protect against silent provider-side model drift; a `--no-cache` flag plus a nightly uncached run covers that.
- **Two caches.** Cache predictions and judge calls separately (DeepEval caches at the grade level). Code graders are cheap and deterministic, so only the LLM judge needs a cache, keyed on `judge_prompt_hash + judge_model + candidate_output_hash`. That lets you re-tune graders without re-running the system, which `verify` already partly does.
- **Storage.** One JSONL or sharded-directory file per key, `cache/ab/abcdef….json`. It is dependency-free, append-only and git-ignorable. At 60–500 cases × a few repeats, that is under a few MB.
- **Cost:** about 80–150 lines. **Value:** high on any rerun (local iteration, `verify`, flaky-case analysis). The gate must not hide a regression behind a cache hit, so the PR candidate run should always be computed fresh, or at least keyed on the candidate's code hash.

### Gaps
- Inspect's cache-key composition (and whether epochs change it) was not in the extracts I could see.
- No source found describing a hosted platform (Braintrust/LangSmith) cache key format beyond proxy-level caching.

## 3. How do they handle CI cost (subsets, sampling, batch APIs)?

### Takeaway
The standard pattern is a small smoke subset on each PR and the full suite on merge or nightly, plus re-running only previously failing cases and random sampling. Batch APIs (50% off, up to 24h latency) suit nightly or full runs, not PR gates.

### Cited Findings
- **Braintrust** documents "a quick smoke run on PRs and a full run on merge". Its GitHub Action `braintrustdata/eval-action` runs evals per PR, and other CI systems call `bt eval --no-input --json`. An eval that throws makes `bt eval` exit non-zero. — [Braintrust run-in-CI](https://www.braintrust.dev/docs/evaluate/run-in-ci.md); [Braintrust run experiments](https://www.braintrust.dev/docs/guides/experiments/run)
- **Promptfoo CLI.** `--filter-failing <path|id>` re-runs only tests that failed in a previous eval, and `--filter-sample <N>` runs a random sample of N tests (`filterSample` in config). — [promptfoo command line](https://promptfoo.dev/docs/usage/command-line)
- **Promptfoo GitHub Action.** Runs a before/after comparison on PRs that change prompts, posts a PR comment linking to a web viewer, reads `output.json`, and has a `disable-comment` input. Manual triggers write to the workflow summary instead. — [promptfoo-action README](https://github.com/typpo/promptfoo-action); [promptfoo GitHub Action docs](https://promptfoo.dev/docs/integrations/github-action)
- **Anthropic Message Batches.** 50% off input and output tokens. Up to 100,000 requests or 256 MB per batch. Most batches finish in under an hour, results are guaranteed within 24h, and unfinished batches expire. The docs suggest 1-hour prompt caching for shared context inside batches. — [Anthropic batch docs](https://docs.claude.com/en/docs/build-with-claude/message-batches); [Anthropic announcement](https://claude.com/blog/message-batches-api)
- OpenAI and Google Gemini also offer about a 50% batch discount, per a secondary source; I did not verify this against their docs. — [dev.to guide](https://dev.to/gabrielanhaia/anthropic-message-batching-when-50-off-is-worth-the-latency-4jfc) (secondary)
- **Braintrust online scoring** guidance: 1–10% sampling for high-volume apps and 50–100% for low-volume or critical apps. — [Braintrust score-online](https://braintrust.dev/docs/evaluate/score-online)

### Inferences
- **Smoke vs full.** Add a `tier` or `tags` field to golden-set rows, or a `smoke.txt` list of case IDs, plus a `--subset smoke` flag. A good smoke set is stratified: every failure-taxonomy category, every intent label, and every case that ever regressed (Promptfoo's `--filter-failing` idea, made sticky). **Cost:** about 30–60 lines. **Value:** medium at 60 cases, high at 300–500.
- **Statistical caution.** McNemar on a 15–20-case smoke subset has almost no power. The smoke gate should be a hard-fail tripwire (crashes, previously-fixed cases regressing, schema breaks), and the significance-based gate should run on the full set. Running the full 60 on every PR remains cheap enough not to split until the set grows.
- **Batch API.** Worth adding only for nightly or full runs at 500+ cases or with an expensive judge. It means a submit/poll/collect mode (about 100+ lines plus provider coupling), which conflicts with the "dependency-free" goal. Defer it.
- **Hybrid grading** (code checks first, judge only on pass) already does what vendors rarely document: it cuts judge cost by short-circuiting.

### Gaps
- No vendor published concrete numbers on CI spend reduction from smoke subsets.
- I did not check OpenAI Batch API terms against primary docs.

## 4. How do they diff a candidate run against a baseline, and who uses significance testing?

### Takeaway
Hosted platforms (Braintrust, LangSmith, Langfuse, Phoenix, Weave) mostly show per-case aligned diffs and score deltas with improved/regressed colouring, and largely no formal paired test. eval-gate's paired exact McNemar plus Wilson intervals is ahead of most of the market on statistical rigour. The academic reference (Miller/Anthropic) supports paired, question-level analysis and clustered SEs.

### Cited Findings
- **Braintrust** aligns test cases between experiments, adds score-delta columns with colour-coded improvements and regressions, and sorts by regression count. The baseline defaults to the most recent experiment on the same git branch (when git metadata is present) or a project-default baseline. Rows are blank when inputs don't match exactly. — [Braintrust compare experiments](https://www.braintrust.dev/docs/evaluate/compare-experiments)
- I found no built-in quality-threshold gate in Braintrust's CI docs. A Braintrust article describes adding pass/fail thresholds yourself. — [Braintrust article](https://www.braintrust.dev/articles/llm-eval-pipeline-github-actions)
- **Langfuse** compares multiple dataset runs side by side on scores, latency and cost via the "Compare" action. — [Langfuse changelog: dataset runs comparison](https://langfuse.com/changelog/2024-11-18-dataset-runs-comparison-view); [DeepWiki](https://deepwiki.com/langfuse/langfuse/9.4-datasets-and-experiments) (community)
- **LangSmith** offers pairwise annotation queues: pick exactly two experiments and humans choose the better output or mark a tie, with runs paired automatically. — [LangSmith annotation queues](https://docs.langchain.com/langsmith/annotation-queues); [LangChain changelog](https://changelog.langchain.com/announcements/ann_IO03AUm0nvBuO)
- **Significance testing is mostly absent.** 2026 comparison pieces say the comparison UIs of LangSmith, Braintrust, Langfuse, Phoenix and Weave rarely show CIs or paired-test p-values. One says LangSmith shows mean ± std across repetitions. LangChain's own page claims LangSmith has "statistical grounding" and Braintrust doesn't, which a third party disputes. One source says Confident AI added significance to test-run comparisons in July 2026 without naming the test. — [evalshift.dev](https://www.evalshift.dev/blog/braintrust-vs-langsmith); [LangChain comparison](https://www.langchain.com/resources/langsmith-vs-braintrust); [futureagi.com](https://futureagi.com/blog/best-llm-experimentation-tools-2026/). All are vendor or SEO sources; treat them as low confidence.
- **Miller, "Adding Error Bars to Evals"** (arXiv 2411.00640, Anthropic, Nov 2024). Treats questions as draws from a super-population. Recommends paired, question-level differences for model comparison, since higher correlation between models means a smaller SE of the difference; frontier models' question scores correlate at 0.3–0.7. Recommends clustered SEs when questions share a source; on DROP the clustered SE was about 3× the naive SE. Recommends reporting SE, n, pairwise differences and CIs, and doing power analysis to plan eval size. — [arXiv](https://arxiv.org/abs/2411.00640); [Anthropic post](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- **`errorbars`** is a third-party PyPI package implementing the paper: paired comparisons, cluster-robust SEs and exact McNemar for binary scores. — [PyPI errorbars](https://pypi.org/project/errorbars/)

### Inferences
- eval-gate already exceeds vendor practice here (exact McNemar, Wilson CIs, policy from the base commit). Cheap additions:
  1. **Clustered SEs** where golden cases share a source (several cases derived from one email thread or template). Add a `cluster_id` column and a roughly 20-line sandwich-variance function. Matters most as the set grows by mutating seed emails.
  2. **Power or minimum-detectable-effect line** in the PR comment, e.g. "with n=60 and the observed discordant pairs, this gate can only detect drops ≥ X pp". About 20 lines. It tells reviewers when "not significant" just means underpowered.
  3. **Braintrust-style per-case diff table**, limited to regressed and fixed cases (the discordant pairs McNemar already counts), sorted regressions first, with links to the failure taxonomy. Most of the data exists; this is presentation only.
  4. **Baseline auto-selection**, defaulting to the last results file on the base branch (Braintrust's "most recent on same branch" rule). eval-gate's "policy from base commit" already follows this logic.
- Do not add bootstrap CIs on top of Wilson and McNemar for binary metrics: they duplicate the analysis at extra compute cost.

### Gaps
- No primary vendor doc found that explicitly describes a paired significance test in Braintrust, LangSmith or Weave comparisons. The absence is inferred from secondary sources.

## 5. How do they turn production traces and user feedback into eval cases?

### Takeaway
The common loop is: sample production traces (randomly, or filtered by low online score, negative feedback, or topic clusters), route them to a human annotation queue for binary labels and notes, then promote reviewed items into a versioned dataset with one click. Practitioners insist the human-review and error-analysis step is the valuable part and that automated scoring alone does not close the loop.

### Cited Findings
- **Braintrust.** Project-level "online scoring" rules apply scorers to a sampled percentage of logs, with a "test automation" preview before enabling. Rewinding re-scores past traces and still respects sampling. Logs can be added to datasets individually or in bulk, and "topics" cluster similar production logs for bulk import. "Loop", the in-product AI assistant, cleans rows and generates more cases from existing rows. — [Braintrust score-online](https://braintrust.dev/docs/evaluate/score-online); [Braintrust best practices](https://www.braintrust.dev/docs/evaluate/best-practices.md); [Loop recipe](https://www.braintrust.dev/docs/cookbook/recipes/Loop.md)
- **LangSmith.** Single-run annotation queues show one run at a time against rubric items, "useful for triaging issues or building datasets from production traces". A queue can export reviewed runs to a default dataset, and bulk adds are capped at 100 runs per action. — [LangSmith annotation queues](https://docs.langchain.com/langsmith/annotation-queues)
- **Langfuse.** "Add to dataset" turns traces into dataset items, "useful for edge cases that you identify in Langfuse Tracing". Since April 2026, experiments are a top-level feature that can run on dataset items, production traces or locally generated data. — [Langfuse datasets docs](https://langfuse.com/docs/evaluation/experiments/datasets); [Langfuse changelog 2026-04-13](https://langfuse.com/changelog/2026-04-13-experiments-rebuild)
- **Phoenix** publishes a cookbook for identifying "high-signal traces" to review. — [Arize Phoenix cookbook](https://arize.com/docs/phoenix/cookbook/tracing/identify-high-signal-traces)
- **Hamel Husain / Shreya Shankar error analysis.** Start with about 100 traces and annotate at least the first 30 yourself. Open coding is one note per trace on the most upstream error, with no root-causing yet. Axial coding clusters those notes into named failure modes; an LLM may propose clusters, but a domain expert decides and defines each mode. Stop at "theoretical saturation", when new traces stop producing new failure modes, and treat 100 as a habit, not a rule. They advise against automating open coding because models lack product context. — [Hamel evals FAQ](https://hamel.dev/blog/posts/evals-faq/); [Hamel FAQ: how many examples](https://hamel.dev/blog/posts/evals-faq/how-many-examples-do-i-need-for-an-eval.html); [Lenny's Newsletter](https://www.lennysnewsletter.com/p/why-ai-evals-are-the-hottest-new-skill); [Vishal Bakshi course notes](https://vishalbakshi.github.io/blog/posts/2025-07-28-ai-evals/index.html) (secondary)
- **Eugene Yan.** "If we're not actively reviewing AI outputs and customer feedback, automated evaluators won't save our product." — [eugeneyan.com/writing/eval-process](https://eugeneyan.com/writing/eval-process/)
- **NurtureBoss case study.** A vibe-coded single-screen data viewer (conversation, collapsible tool calls, notes box) sped up review of hundreds of traces. — [Pragmatic Engineer](https://newsletter.pragmaticengineer.com/p/evals)

### Inferences
- A minimal production-to-eval loop for eval-gate needs no database:
  1. A `capture` format: production systems append `{input, output, model, prompt_hash, ts, user_feedback?}` to JSONL.
  2. `evalgate sample --from prod.jsonl --n 50 --strategy random|negative_feedback|disagreement`. Disagreement means code grader and judge disagree, or majority vote across repeats is split. About 60 lines.
  3. A review step that writes a CSV or Markdown sheet with blank `label`, `failure_mode` and `note` columns, so the user edits it in an editor or spreadsheet; or a single static HTML file reading the JSONL. Skip the hosted annotation queue.
  4. `evalgate promote reviewed.csv` appends labelled rows to the golden set with `source=prod`, `added_at` and `added_in_version`, and de-duplicates by input hash.
  - **Cost:** about 150–250 lines. **Value:** the highest long-term value of anything here, because the 60-case set will otherwise stop representing real traffic. Even 20 promoted production cases per month matter.
- **Sampling.** Pure random sampling estimates prevalence. Negative-feedback and disagreement sampling find failures but are biased. Tag each promoted case with its sampling strategy so pass rates can be reported per stratum and an unrepresentative set is not presented as representative.

### Gaps
- I found no published quantitative comparison of sampling strategies (random vs feedback vs uncertainty) for growing golden sets.
- I could not read the exact wording of the Hamel FAQ (fetch blocked); the claims above come from search extracts of it.

## 6. Dataset versioning and golden-set management practices

### Takeaway
Hosted tools version datasets implicitly: every item add, update or delete creates a version, and experiments can pin to a version or timestamp. For a file-based harness, the equivalent is a content hash of the golden set recorded in every results file, plus git history. The gate must compare runs only when they use the same dataset hash, or diff on the intersection of case IDs.

### Cited Findings
- **Langfuse (Dec 2025).** Every addition, update or deletion of dataset items creates a new version; schema changes do not. — [Langfuse changelog 2025-12-15](https://langfuse.com/changelog/2025-12-15-dataset-versioning)
- **Langfuse (Feb 2026).** Datasets can be fetched at specific version timestamps and experiments run on versioned datasets across UI, API and SDKs. Experiments can be re-run on historical versions to compare performance before and after dataset changes. — [Langfuse changelog 2026-02-11](https://langfuse.com/changelog/2026-02-11-versioned-dataset-experiments)
- **Langfuse** also publishes a golden-dataset guide. — [Langfuse golden dataset evaluation](https://langfuse.com/resources/engineering/golden-dataset-evaluation.md)
- **Braintrust** comparisons align rows by input and show blanks where inputs differ, so dataset drift shows up as unmatched rows. — [Braintrust compare experiments](https://www.braintrust.dev/docs/evaluate/compare-experiments)
- **Eugene Yan** advises building evaluator-calibration sets with about 50–100 failures out of 200+ samples, because a set with few failures says little about evaluator quality. — [eugeneyan.com/writing/product-evals](https://eugeneyan.com/writing/product-evals/)
- **Criteria drift (EvalGen).** Users refine their grading criteria by grading outputs, so criteria cannot be fully fixed before looking at outputs. Some criteria depend on the specific outputs observed. — [Shankar et al., arXiv 2404.12272](https://arxiv.org/abs/2404.12272)

### Inferences
- Minimal versioning for eval-gate:
  - Record `dataset_sha256` (hash of the canonicalised golden file) and `n_cases` in every results JSONL header and in the existing SHA-256 manifest. Much of this may already be in the manifest; make the gate check it.
  - In the gate, if the base and candidate `dataset_sha256` differ, run McNemar on the intersection of case IDs and list added and removed cases separately in the PR comment (Braintrust's blank-row behaviour, made explicit). **Cost:** about 40 lines.
  - Per-row metadata: `id` (stable), `source` (seed/synthetic/prod), `added_in`, `label_rev`, and optional `cluster_id` and `tier`. Keep relabels in git history rather than a separate system. Criteria drift means labels will change, and a `label_rev` bump explains the score jump.
  - A `CHANGELOG` section or `golden/VERSION` file is enough; a data-version-control tool is overkill at 60–500 rows (a few hundred KB).
- **Multi-suite registry.** A TOML table mapping suite name to `{dataset path, system, graders, policy}` in `evalgate.toml` is all that's needed. It's worth doing only once a second suite exists (about 50 lines).

### Gaps
- No source found on how teams handle relabelling disputes or label provenance in file-based setups; the practice is undocumented outside hosted tools.

## 7. Practitioner guidance: what small teams should and should NOT build

### Takeaway
Hamel Husain, Shreya Shankar and Eugene Yan agree. Spend the effort on error analysis and on binary, application-specific evaluators validated against a domain expert. Build a cheap custom data viewer. Do not buy or build generic metric suites, Likert scores or dashboards first. EvalGen adds that evaluation criteria emerge from grading outputs, so evaluators need periodic re-alignment.

### Cited Findings
- **Hamel/Shankar FAQ.** Error analysis is "the most important activity in evals". Be wary of optimising for high eval pass rates. Start error discovery with about 100 traces. LLM judges need about 100–200 labelled examples per failure mode for validation. — [Hamel evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- **Judge alignment.** Treat the judge as a classifier, label about 100 outputs pass/fail, and measure agreement with true-positive and true-negative rates rather than raw agreement. — [Hamel FAQ](https://hamel.dev/blog/posts/evals-faq/); [Pragmatic Engineer](https://newsletter.pragmaticengineer.com/p/evals)
- **Custom viewer.** Build a custom annotation interface (vibe-coded with an AI assistant) or use a notebook rather than adopting a heavy tool. — [Hamel FAQ](https://hamel.dev/blog/posts/evals-faq/); [Pragmatic Engineer](https://newsletter.pragmaticengineer.com/p/evals)
- **Critique shadowing** (Hamel, Oct 2024). "Tracking a bunch of scores on a 1-5 scale is often a sign of a bad eval process." A principal domain expert makes binary pass/fail calls with detailed critiques, and those critiques become few-shot examples for the judge, which is iterated until it agrees with the expert. — [hamel.dev/blog/posts/llm-judge](https://hamel.dev/blog/posts/llm-judge/); [Simon Willison summary](https://simonwillison.net/2024/Oct/30/llm-as-a-judge)
- **Eugene Yan.** Use binary pass/fail or win/lose labels because 1–5 scales are hard to calibrate even for humans. Use one evaluator per dimension rather than a catch-all judge. Aim for 50–100 labels before writing criteria. — [Product Evals in Three Simple Steps](https://eugeneyan.com/writing/product-evals/); [AlignEval](https://eugeneyan.com/writing/aligneval/)
- **Chrome "expert judge" guide** (builds on AlignEval). "Thirty high-quality labels from a domain expert are infinitely better than 300 from non-experts." Two experts is a good budget sweet spot. Track precision and recall, not only accuracy. — [developer.chrome.com](https://developer.chrome.com/docs/ai/evals/expert-judge?hl=en)
- **EvalGen** (Shankar, Zamfirescu-Pereira, Hartmann, Parameswaran, Arawjo; UIST '24). A mixed-initiative tool that generates candidate assertions (Python functions and LLM prompts) and selects those that best match a small set of human grades. Its "criteria drift" finding is that criteria cannot be fully defined before grading outputs. — [arXiv 2404.12272](https://arxiv.org/abs/2404.12272)
- **DeepEval.** G-Eval is one holistic LLM judgement that produces the score; DAG splits the judgement into deterministic decision steps and takes scoring away from the judge. Use DAG when the rubric can be written as rules. — [DeepEval DAG docs](https://www.deepeval.com/docs/metrics-dag)

### Inferences
- eval-gate already follows most of this: code graders first, binary outcomes, a judge calibrated against human labels, a failure taxonomy. Gaps against practitioner advice:
  1. **Report judge TPR/TNR (or precision/recall on "fail")** alongside kappa. Kappa hides asymmetric errors, and a judge that misses failures is the dangerous case for a gate. About 15 lines.
  2. **Per-criterion judges**: if the reply-draft judge scores several qualities at once, split it into one binary check per criterion (Yan, and DeepEval's DAG idea). Prompt-only change.
  3. **Critiques as few-shot examples**: store the human note with each calibration label and feed 3–5 (pass and fail) into the judge prompt. Data change plus a few lines.
  4. **Re-calibration trigger**: when the golden set's `label_rev` changes or more than N production cases are promoted, rerun judge calibration and fail the run if kappa or TPR falls below threshold (criteria drift).
  5. **Ensure enough failures in the judge calibration set** (Yan: 50–100 fails). With a 60-case set this probably means deliberately seeding bad reply drafts.

### Gaps
- Jason Liu's specific guidance was not searched in depth (tool-call budget). I have no sourced claims from him.
- The exact FAQ wording on "what not to build" (e.g., dashboards) could not be read directly.

## 8. Anti-patterns practitioners warn about

### Takeaway
The repeated warnings are against Likert/1–5 scores, generic off-the-shelf metrics, a single catch-all judge, unvalidated LLM judges, chasing high pass rates, and automating error analysis before a human has looked at the data.

### Cited Findings
- 1–5 scores signal a weak eval process. — [hamel.dev/blog/posts/llm-judge](https://hamel.dev/blog/posts/llm-judge/)
- 1–5 scales are hard to calibrate; one evaluator should cover one dimension. — [eugeneyan.com/writing/product-evals](https://eugeneyan.com/writing/product-evals/)
- Be wary of optimising for high eval pass rates. — [Hamel evals FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Don't automate open coding, because models lack product context. — [Lenny's Newsletter](https://www.lennysnewsletter.com/p/why-ai-evals-are-the-hottest-new-skill) (secondary summary)
- An LLM judge doesn't replace actively reviewing outputs and feedback. — [eugeneyan.com/writing/eval-process](https://eugeneyan.com/writing/eval-process/)
- Raw agreement is misleading; use TPR/TNR or precision/recall. — [Pragmatic Engineer](https://newsletter.pragmaticengineer.com/p/evals); [Chrome guide](https://developer.chrome.com/docs/ai/evals/expert-judge?hl=en)
- Generic judges can rate flawed answers highly (example: a factual-accuracy judge giving 10/10 to a flawed answer). — [Baseten "bitter lesson of LLM evals"](https://www.baseten.co/blog/the-bitter-lesson-of-llm-evals/) (secondary)
- Clustered questions make naive SEs too small, by about 3× on DROP. — [Miller 2024](https://arxiv.org/abs/2411.00640)

### Inferences
- Anti-patterns relevant to eval-gate's roadmap:
  - Don't add a dashboard. The single PR comment plus JSONL is the right interface; nobody reads a dashboard for a 60-case suite.
  - Don't add "helpfulness" or "coherence" generic scores to reply drafts. Keep the judge to specific binary criteria that come from the failure taxonomy.
  - Don't grow the smoke subset by gut feel. Derive it from the taxonomy and from past regressions.
  - Don't trust a cache-backed PR result. Recompute the candidate side.

### Gaps
- I found no primary-source quote naming "helpfulness score" or "dashboards nobody reads" verbatim. These are commonly attributed to Hamel but were not verified in this session.

## 9. Transferable core vs SaaS surface, and what a minimal harness could adopt cheaply

### Takeaway
Underneath every product's UI is the same core: versioned cases, a content-keyed cache, scorers, a run artifact (JSON/JSONL log), a baseline diff, and a CI exit code plus PR comment. Everything else is SaaS surface: hosted UIs, annotation-queue workflow engines, online-scoring infrastructure, AI assistants such as Loop, and topic clustering. eval-gate already has most of the core; the cheap missing pieces are caching, dataset-hash checks, a smoke tier, and a file-based production-to-golden promotion path.

### Cited Findings
- **Promptfoo's core:** YAML test cases and assertions, a disk cache, CLI filters (`--filter-failing`, `--filter-sample`), JSON output, a GitHub Action posting a PR comment. — [promptfoo command line](https://promptfoo.dev/docs/usage/command-line); [promptfoo-action](https://github.com/typpo/promptfoo-action)
- **Inspect's core:** a log file per task, an `EvalLog` object, opt-in model cache, `eval-retry` of failed samples, and epochs (repeats). — [Inspect log files](https://inspect.aisi.org.uk/eval-logs.html.md); [Inspect eval sets](https://inspect.aisi.org.uk/eval-sets.html)
- **Braintrust's core:** experiments against a dataset, a baseline from the same git branch, aligned per-case deltas, and a CI action. Its surface: online scoring rules, topics, Loop. — [Braintrust compare](https://www.braintrust.dev/docs/evaluate/compare-experiments); [Braintrust score online](https://braintrust.dev/docs/evaluate/score-online)
- **Langfuse/LangSmith core:** datasets with item-level versioning and "add trace to dataset". Their surface: annotation queues and the pairwise review UI. — [Langfuse versioning](https://langfuse.com/changelog/2025-12-15-dataset-versioning); [LangSmith annotation queues](https://docs.langchain.com/langsmith/annotation-queues)
- **DeepEval's core:** pytest-style tests, a result cache keyed on test case plus metric config, and DAG decision-tree metrics. — [DeepEval configs](https://deepeval.com/docs/evaluation-flags-and-configs); [DeepEval DAG](https://www.deepeval.com/docs/metrics-dag)

### Inferences
Adoption menu, ranked by value/cost for a ~4k-line dependency-free harness at 60–500 cases. Line counts are my estimates.

| # | Idea (borrowed from) | Est. cost | Value @60 | Value @500 | Notes |
|---|---|---|---|---|---|
| 1 | Content-hash prediction + judge cache, per-repeat namespace (Promptfoo, Inspect, DeepEval) | ~100–150 LOC | Med | High | Key covers system/prompt hash, model, params, input and repeat_idx. `--no-cache`. Candidate side of the PR gate is always fresh. Sharded JSON files. |
| 2 | `dataset_sha256` in results; gate on the case-ID intersection and list added/removed cases (Langfuse versioning, Braintrust row alignment) | ~40 LOC | High | High | Stops false regressions when the golden set changes in the same PR. |
| 3 | File-based prod→golden loop: `sample` (random/neg-feedback/disagreement) → CSV review → `promote` with `source`/`added_in` tags (LangSmith queues, Langfuse add-to-dataset, Hamel error analysis) | ~150–250 LOC | Med | High | Highest long-term value. No DB and no UI; optionally a single static HTML viewer. |
| 4 | Smoke tier on PR and full run nightly or on merge, plus a sticky "ever-regressed" set (Braintrust smoke/full, Promptfoo `--filter-failing`) | ~30–60 LOC | Low | High | Smoke gate is a tripwire only; McNemar runs on the full set. |
| 5 | Judge TPR/TNR plus critiques as few-shot examples plus one judge per criterion (Hamel, Yan) | ~30 LOC + prompt edits | High | High | Complements the existing kappa. |
| 6 | MDE/power note in the PR comment; optional clustered SE via `cluster_id` (Miller 2024) | ~40 LOC | Med | Med | Makes "not significant" honest at n=60. |
| 7 | Regressions-first per-case diff table in the PR comment (Braintrust) | ~30 LOC | Med | Med | Uses the McNemar discordant pairs already computed. |
| 8 | Suite registry in `evalgate.toml` | ~50 LOC | Low | Med | Only once a second suite exists. |
| 9 | Batch-API mode for nightly runs (Anthropic/OpenAI batches) | ~100+ LOC + provider coupling | Low | Med | Defer; conflicts with dependency-free and fast feedback. |
| — | Don't build: dashboards, hosted annotation queues, online-scoring service, topic clustering, generic metric libraries, Likert judges | — | — | — | SaaS surface; anti-patterns per practitioners. |

Space and time notes:
- The cache at 500 cases × 5 repeats × about 2 KB is about 5 MB. Shard by hash prefix to avoid huge directories, and add `cache prune --older-than` rather than a TTL on read.
- Results JSONL: keep one file per run and store only the dataset hash plus case IDs, not a copy of the dataset.
- The full 60-case run with repeats is already cheap. The biggest time saving is the cache during local iteration and `verify`, not CI subsetting, until the set exceeds about 200 cases.

### Gaps
- No vendor documentation found on how hosted products avoid stale-cache false passes in CI; the "always fresh candidate" recommendation is my inference.
- Cost and value estimates are engineering judgement, not measured.
