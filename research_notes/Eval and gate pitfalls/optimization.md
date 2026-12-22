# Optimizing LLM evals and LLM-judge grading in CI: speed, accuracy per dollar, token use

Retrieved 2026-12-22. Anthropic prices and limits come from the live docs fetched that day, unless marked "skill reference". "Skill reference" means Anthropic's bundled claude-api skill files (cached 2026-12-10), read locally and not re-fetched.

Access limit: arxiv.org was blocked from this session's network (DNS failure). Paper figures therefore come from search-result abstracts, Hugging Face paper pages, and conference pages, not from the full PDFs. Numbers that depend on a paper's tables are marked "(abstract-level)". OpenAI and Google figures come from search snippets of their docs and from third-party posts, and are marked unverified where that applies.

Project facts used in the inferences:
- The judge prompts are short: `prompts/judge_grade.md` 1,492 bytes, `judge_compare.md` 1,595 bytes, `rubric.md` 684 bytes, `classify.md` 1,715 bytes. Rough estimate at about 4 bytes per token: 350–450 tokens each.
- `evalgate.toml` holds placeholder prices, and the gate uses paired exact McNemar tests.

## 1. Provider-side savings (Anthropic, with OpenAI and Google for comparison)

### Takeaway
Two Anthropic discounts stack and need no change to statistical design:
- the Batch API, at 50% off every token;
- prompt caching, with cache reads at 0.05–0.1x the input price.

For eval-gate-v2, batch is the bigger lever for the nightly full set and the calibration and probe runs. Caching pays only if the static judge prefix reaches the model's minimum cacheable length: 512 tokens on current models, versus a judge prompt plus rubric estimated at about 550 tokens. Choosing the judge model and setting `effort` low move cost more than either discount.

### Cited Findings
**Prices and models (per MTok, input / output)**
- Haiku 5.5: $0.10 / $0.50 for prompts up to 100K tokens; $0.50 / $2.50 above that. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Sonnet 5.6: $2 / $10. Opus 5.6: $4 / $20. Haiku 4.5: $1 / $5. Sonnet 4.6: $3 / $15. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Claude 4.7 and later models use a newer tokenizer that "produces approximately 30% more tokens for the same text". Token counts measured on older models should not be reused. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

**Prompt caching**
- Write and read prices:
  - 5-minute cache write: 1.25x base input. 1-hour cache write: 2x.
  - Cache read: 0.05x on Opus 5.6/5.5 and Sonnet 5.6/5.5 ($0.20 and $0.10 per MTok), 0.025x on Fable 5.1/5.2, and 0.1x on all other models (Haiku 5.5: $0.01/MTok).
  - "The 5-minute cache saves money after one read, and the 1-hour cache after two."
  - Cache multipliers stack with the Batch discount.
  - — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Minimum cacheable prefix:
  - 512 tokens on Opus 5.6/5.5/5, Sonnet 5.6/5.5 and Haiku 5.5 (the reference says to check the docs before relying on this);
  - 1,024 on Opus 4.8, Sonnet 5 and Sonnet 4.6; 2,048 on Opus 4.7; 4,096 on Opus 4.6/4.5 and Haiku 4.5.
  - A prefix below the minimum "silently won't cache"; the only sign is `cache_creation_input_tokens: 0`.
  - At most 4 breakpoints per request.
  - — skill reference, `shared/prompt-caching.md` (mirrors [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching))
- Caching is a byte-exact prefix match in the order tools → system → messages. Any change invalidates everything after it. Silent invalidators include `datetime.now()`, UUIDs, unsorted JSON, and a varying tool set. Put volatile content (per-call nonces, the draft under test) after the last breakpoint. — skill reference, `shared/prompt-caching.md`
- TTL: a cache read refreshes the timer for free. Requests that share a prefix and start less than 5 minutes apart keep the 5-minute cache warm, so the 1-hour TTL pays off only for start-to-start gaps of 5–60 minutes. — skill reference, `shared/prompt-caching.md`
- On the Claude API, cache reads do not count toward input-token rate limits on most models, Haiku 3.5 being the documented exception. — skill reference, `shared/prompt-caching.md`
- Changing `output_config.format` (the structured-output schema) invalidates the prompt cache for that thread. — [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- Caches are isolated per workspace. — skill reference, `shared/prompt-caching.md`

**Message Batches**
- 50% off input and output, "most batches finishing in less than 1 hour". A batch expires if not done in 24 hours, and expired requests are not billed. — [Anthropic batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
- Limits: 100,000 requests or 256 MB per batch. Results are kept 29 days. Batch usage does not count against Messages API rate limits. — [Anthropic batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
- Inside batches, cache hits are best-effort: "typically ... 30 percent to 98 percent". Anthropic recommends the 1-hour TTL for batches with shared context. `max_tokens: 0` cache pre-warming is not allowed inside a batch. — [Anthropic batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
- Results arrive in any order and must be keyed by `custom_id`. — skill reference, SKILL.md, Message Batches section
- Fast mode is not available with the Batch API. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

**Structured outputs**
- Schema compliance is guaranteed on Claude 5.5 and earlier models.
  - On later models (for example Sonnet 5.6), output can stop with `stop_reason: "schema_enforcement_failed"`. In batches such a result is still `succeeded` and is billed.
  - The first request with a new schema is slower because of grammar compilation. The compiled schema is cached for up to 24 hours since last use.
  - An extra system prompt is added, which raises input tokens slightly.
  - Structured outputs work with batches.
  - — [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs); [batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
- Tool use adds a hidden system prompt of about 285 tokens on Sonnet/Opus 5.6 (286 on Haiku 5.5), on top of the tool schemas. Structured JSON output via `output_config.format` avoids the `tools` overhead. — [Anthropic pricing, tool use](https://platform.claude.com/docs/en/about-claude/pricing)

**Thinking, effort and max_tokens**
- On Opus 5.6, Sonnet 5.6 and Opus 5.5, thinking cannot be disabled: `{type:"disabled"}` returns a 400.
  - Depth is controlled by `output_config.effort`, which defaults to `medium` on Opus/Sonnet 5.6 and Haiku 5.5.
  - Thinking is billed whatever the display setting.
  - Anthropic's guidance: "classification ... often [doesn't respond to higher effort] and do[es] well at `low`".
  - — skill reference, SKILL.md "Thinking & Effort"
- `max_tokens`: hitting the cap truncates the response and forces a retry. For classification the reference suggests about 256. — skill reference, SKILL.md "Common Pitfalls"
- `stop_sequence` is a documented stop reason. — skill reference, `python/claude-api/README.md`

**Token counting**
- `POST /v1/messages/count_tokens` is free. It has its own RPM limits, separate from message creation. The count is "an estimate" and does not apply caching logic. — [Anthropic token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)

**OpenAI and Google (comparison)**
- OpenAI Batch API: "50% cost discount compared to synchronous APIs". Whether automatic prompt caching applies inside batches is disputed (an OpenAI forum thread says no, a later blog says yes). — [OpenAI community thread](https://community.openai.com/t/why-no-prompt-caching-for-batch-jobs/1291061); [DEV post](https://dev.to/rikuq/batch-api-vs-real-time-openai-the-50-discount-the-24-hour-latency-tolerance-and-the-workloads-fh) (unverified against OpenAI's pricing page)
- Gemini: batch is 50% off. Implicit caching is on by default for Gemini 2.5/3 with a 90% discount on cached tokens, and per a search snippet of Google's docs "the discounts for cache and batch don't stack" (the cache discount takes precedence). — [Gemini API optimization](https://ai.google.dev/gemini-api/docs/optimization); [Vertex batch inference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/batch-prediction-gemini) (snippet-level, unverified)

### Inferences
- **Batch is the safest saving.** It changes no prompt, model or sampling, so judge accuracy and the gate's statistics are untouched, and it halves cost. The only cost is latency (usually under 1 hour, at worst 24 hours).
  - Use it for the nightly full run, calibration (pairs in both orders) and probes.
  - It is a poor fit for a per-PR gate that must answer in minutes.
- **Caching is marginal here.** Judge prompt plus rubric is estimated at about 550 tokens (an estimate from bytes, not counted), barely over the 512-token minimum on current models and below it on Haiku 4.5 (4,096).
  - Check with `count_tokens` and `usage.cache_read_input_tokens`.
  - The saving per call is the static prefix times (1 − 0.05) on Sonnet 5.6. Example: 550 static tokens × $2/MTok × 0.95 ≈ $0.001 per judge call, versus total call cost dominated by draft input plus output and thinking. This is an illustrative calculation, not measured.
  - Adding few-shot examples or a longer rubric to the cached prefix makes caching both cheaper and more useful (see section 5).
- **Prompt layout for cache hits:** rubric and instructions in `system` with an explicit `cache_control` marker at the end of the static part; the per-call nonce tag and draft in the user turn after it.
  - Do not let the nonce sit in the system prompt. It would break the prefix on every call.
  - Keep the structured-output schema fixed. Changing it busts the cache.
- **The per-run model and effort choice outweighs every other lever** (prices span 40x from Haiku 5.5 to Opus 5.6 input). It is not "free", though: judge TPR/TNR must be re-measured on the calibration set for any judge model or effort change, because the step-5 rates hold only for the measured judge and prompt.
- **The system under test** is an intent classifier with structured JSON:
  - set `effort: "low"`;
  - set a tight `max_tokens`, leaving room for thinking on models where it cannot be turned off;
  - set no tools.
  Prefer `output_config.format` over forced tool use: forced `tool_choice` returns a 400 on 5.5/5.6 models, and tools add about 285 hidden tokens.
- **Count `schema_enforcement_failed`** as its own error category on 5.6 models. Treat it as neither a pass nor a fail, or it biases the crash rate and pass rate.

### Gaps
- Exact per-model `max_tokens` needs when thinking cannot be disabled (how many thinking tokens Sonnet 5.6 at `low` effort spends on a short JSON classification): not documented. Must be measured from `usage.output_tokens`.
- Batch latency distribution beyond "most under 1 hour": no percentile data found.
- OpenAI's current caching minimum and its batch/cache stacking: not verified from primary docs.
- Anthropic per-tier rate-limit numbers: the rate-limits page was not fetched.

## 2. Judge-prompt token reduction: does reasoning before the verdict pay for itself?

### Takeaway
Evidence is mixed and model-dependent:
- explicit reasoning helps small judges a lot;
- for strong judges given clear criteria, CoT gave no meaningful gain in one controlled study;
- accuracy plateaus at modest reasoning budgets (about 512 tokens);
- clear criteria matter more than reasoning.

On 5.6-generation Claude models, thinking is always on anyway. The practical lever is `effort` plus a short visible rationale, not "CoT on/off". Binary verdicts with one-line rationales are the token-efficient default.

### Cited Findings
- GPT-4o and LLaMA-3.1-70B judges, given evaluation criteria and reference answers: "CoT scoring and direct scoring showed similar human correlation and consistency" — no meaningful gain from CoT. — [Yamauchi et al. 2025, "An Empirical Study of LLM-as-a-Judge" (HF page)](https://huggingface.co/papers/2506.13639)
- Same study:
  - Removing criteria cut human correlation from 0.666 to 0.591 (GPT-4o) and from 0.641 to 0.555 (LLaMA-70B).
  - Removing references cut it to 0.638 and 0.581.
  - Keeping only the descriptions for score 1 and score 5 gave the highest correlation of the partial settings.
  - Sampling 5 scores and taking the mean correlated better with humans than greedy decoding in every setting.
  - Caveats: two judges only, English only.
  - — [HF page](https://huggingface.co/papers/2506.13639)
- Small Qwen3 judges (0.6B–4B) on RewardBench: explicit reasoning gave +10.5 points accuracy versus +4.5 for 7-shot in-context learning. Thinking judges were more robust to bias (abstract-level). — [arXiv 2509.13332](https://arxiv.org/abs/2509.13332v1)
- Reasoning-budget sweep for small-model judges (10 to 8,192 tokens): "twelve of the fourteen judges are within a quarter of a point of their 512-to-4,096 mean by 512 tokens" (snippet-level). — [SLMJury, arXiv 2606.07810](https://arxiv.org/pdf/2606.07810)
- Over-reasoning, Gemini 2.5 Flash with thinking budgets of 0–24,576: longer chains "may introduce spurious rationales or circular reasoning patterns" that hurt accuracy and calibration. This was a labeling task, not judging; abstract-level. — [arXiv 2508.15050](https://arxiv.org/pdf/2508.15050)
- For distribution-based judging (reading score probabilities), CoT can collapse the judgment distribution and often harms performance (snippet-level). — [arXiv 2503.03064](https://arxiv.org/pdf/2503.03064.pdf)
- Practitioner guidance: prefer binary pass/fail over 1–5 Likert scales, because adjacent scale points are undefined and "the added complexity usually causes more problems than it solves". Track gradual improvement through separate binary checks per sub-criterion. — [Hamel Husain, evals FAQ](https://hamel.dev/blog/posts/evals-faq/why-do-you-recommend-binary-passfail-evaluations-instead-of-1-5-ratings-likert-scales.html)
- A pass/fail label forces the grader to say why it failed ("Critique Shadowing" trains the judge on expert pass/fail labels with critiques). — [Hamel Husain, LLM judge guide](https://hamel.dev/blog/posts/llm-judge/)
- On current Claude models, thinking is billed whether displayed or not, and effort barely changes reply length, so reply length must be set in the prompt. — skill reference, SKILL.md "Thinking & Effort"

### Inferences
- **Recommended judge output for eval-gate-v2:**
  - a structured JSON object `{rationale: string (≤ 1–2 sentences), verdict: "pass"|"fail"}`;
  - the rationale field placed before the verdict, so the verdict is conditioned on it;
  - `effort: "low"` as the starting point.
  The rationale is cheap, about 30–60 output tokens (an estimate), and serves auditability as well as accuracy. Long free-text CoT is not justified by the evidence for a strong judge with a clear rubric.
- **Raise effort only if calibration shows a gain.** Treat effort as a hyperparameter tuned on the step-5 calibration set (TPR/TNR), not as a default. Expect a plateau.
- **One call for several criteria, or one call per criterion?**
  - Several criteria in one call means fewer calls, and with caching the shared prefix is paid once.
  - No source here directly measures accuracy for multi-criterion versus per-criterion calls (see Gaps).
  - A reasonable middle ground: one call returning a list of per-criterion binary verdicts (each with a short reason) plus an overall verdict. Validate on the calibration set that per-criterion TPR/TNR holds.
- **Binary verdicts fit the harness's existing statistics** (McNemar on per-case pass/fail). Scored verdicts would need a different test.

### Gaps
- No direct controlled study was found of multi-criterion-in-one-call versus one-call-per-criterion judge accuracy.
- No study was found measuring rationale-before-verdict versus verdict-only on frontier Claude 5.x judges specifically. The project should measure it on its own calibration set.

## 3. Reducing the number of eval calls without losing statistical power

### Takeaway
The best-supported options are:
1. stratified or importance-selected subsets for per-PR smoke runs, with the full set nightly or on merge;
2. adaptive repeats, i.e. extra repeats only for cases that disagree;
3. running only affected cases.

IRT and "tiny" benchmarks show that about 100 well-chosen items can estimate accuracy within about 2% on 14K-item benchmarks. That method needs many prior models' responses to fit, and a 60-case set is already "tiny", so it brings little here. Sequential testing is best left to the statistics researcher, but it fits a gate that can stop early.

### Cited Findings
- **tinyBenchmarks (Polo et al., ICML 2024):** 100 curated examples estimated full-MMLU (14K) accuracy of recent LLMs within about 1.9% using IRT++. Average error under 2%. The method fits IRT on responses from many existing models (abstract-level). — [arXiv 2402.14992](https://arxiv.org/html/2402.14992v2); [HF page](https://huggingface.co/papers/2402.14992.md)
- **Efficient Benchmarking / Flash-HELM (Perlitz et al., NAACL 2024):**
  - Introduces DIoR (Decision Impact on Reliability).
  - A coarse-to-fine tournament spends less compute on lower-ranked models, cutting computation "often ... by x100 or more" (up to ×200) with "minor deviations" from the full ranking.
  - Abstract-level.
  - — [ACL Anthology 2024.naacl-long.139](https://aclanthology.org/2024.naacl-long.139); [arXiv 2308.11696](https://arxiv.org/abs/2308.11696v5)
- **Active testing (Kossen et al. 2021):** chooses which test points to label and corrects for the selection bias with an importance-weighted estimator. — [arXiv 2103.05331](https://arxiv.org/pdf/2103.05331)
- **Active testing scaled to LLMs (Berrada, Kossen et al., NeurIPS 2025):**
  - A cheap in-context-learning surrogate, smaller than the target and never updated in the loop, guides which items to evaluate.
  - Gives "much more accurate evaluations ... relative to using randomly acquired data".
  - A bootstrap estimator reports evaluation error within a single run.
  - Abstract-level.
  - — [NeurIPS 2025 proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/fdb11be1acf5e3724737dd585e590146-Abstract-Conference.html); [arXiv 2508.09093](https://arxiv.org/abs/2508.09093v2)
- **Effort or model measurement bar:** "around fifty cases and at least five trials per configuration" for a production cutover. A smaller eval is acceptable for per-lever decisions when trials are repeated. — skill reference, `shared/cost-optimization.md`

### Inferences
- **Per-PR smoke subset.** Pick a fixed, stratified subset, e.g. 20 of 60 cases covering every intent, plus all historically flaky or borderline cases.
  - The pass-rate estimate from a subset has wider confidence intervals. The PR gate must then block only on large or significant drops, or on any regression in the always-included "sentinel" cases, and leave small-effect detection to the nightly full run.
  - This is a policy change to the gate. It is not free: power falls with n. The stats researcher should size the subset.
- **Importance-weighted selection (active testing)** is the principled way to oversample informative cases while keeping an unbiased estimate. The weights must be applied, or the subset pass rate is biased.
- **Adaptive k (repeats only where cases disagree):** run k=1 for everything; re-run only cases whose first verdict differs from the baseline verdict, or whose cached history shows flakiness.
  - This cuts calls when most cases are stable.
  - It conflicts with the current gate rule that requires equal `--repeats` between baseline and candidate for the flakiness test.
  - An adaptive scheme needs its own valid test (e.g. a McNemar test only on the re-run subset, with the selection rule fixed in advance).
  - No source found validates a specific adaptive-repeat test for this setup (see Gaps).
- **Test impact analysis.** If a PR touches only the reply-drafting prompt, classifier results can be served from the content-hash cache.
  - The existing sqlite cache already makes this automatic for unchanged (prompt, model, input) keys. It is effectively test impact analysis at the call level, with no false negatives, provided the hash covers every input: prompt, model, params, schema, and system config.
  - Make sure `effort`, `max_tokens`, schema and SDK-visible params are in the hash.
- **IRT/tinyBenchmarks needs no action.** At 60 cases the whole set costs little; IRT needs response matrices from many models to fit. Revisit only if the golden set grows into the thousands.

### Gaps
- No source was found on a statistically valid adaptive-repeats design for paired pass/fail gates (repeat only disagreeing cases). This belongs with the statistics researcher.
- No published numbers were found for how much per-PR subset gating misses versus full-set gating in LLM CI.
- Sequential or early-stopping tests (e.g. SPRT, always-valid p-values) were not researched here; they are the statistics researcher's scope.

## 4. Running fewer judge calls: cascades, code checks first, probe skipping, juries

### Takeaway
Cascades (cheap judge first, escalate when unsure) have the strongest evidence:
- Trust or Escalate provides a provable human-agreement guarantee at about 80% coverage, with most items handled by cheap models;
- FrugalGPT reports large savings on its benchmarks.

Panels of small judges ("juries") beat one large judge at less than a seventh of the cost in Verga et al. Both need a calibration set to set thresholds and verify agreement, which eval-gate-v2 already has. Skipping unchanged probe and calibration calls through the cache is free and should be done first.

### Cited Findings
- **Trust or Escalate (Jung, Brahman, Choi; ICLR 2025 oral):**
  - Cascaded Selective Evaluation starts with a cheaper judge and escalates only when confidence is below a threshold.
  - Thresholds are set on a small calibration set by fixed-sequence testing, guaranteeing P(agrees with human | judge evaluates) ≥ 1−α.
  - Confidence comes from "Simulated Annotators", because predictive probability "tend[s] to overestimate human agreement".
  - On Chatbot Arena it guarantees over 80% human agreement at about 80% coverage, where GPT-4 alone almost never reaches 80%. Most instances were handled by Mistral-7B or GPT-3.5.
  - Abstract-level.
  - — [arXiv 2407.18370](https://arxiv.org/abs/2407.18370); [ICLR 2025](https://iclr.cc/virtual/2025/oral/31838)
- **FrugalGPT (Chen, Zaharia, Zou; TMLR 2024):** a learned LLM cascade "can match the performance of the best individual LLM (e.g. GPT-4) with up to 98% cost reduction or improve the accuracy over GPT-4 by 4% with the same cost". The 98% is a best case on specific tasks (HEADLINES); other operating points are around 1/5 of cost. — [arXiv 2305.05176](https://arxiv.org/abs/2305.05176); [TMLR version](https://lchen001.github.io/papers/2024_FrugalGPT_TMLR.pdf)
- **Replacing Judges with Juries / PoLL (Verga et al. 2024):** a panel of smaller models from disjoint families (reported as Command R, Haiku and GPT-3.5) outperforms a single large judge (GPT-4) in human correlation, shows less intra-model bias, and is "over seven times less expensive" (abstract-level). — [arXiv 2404.18796](https://arxiv.org/abs/2404.18796v2)
- **Vendor guidance on cascades:** before building a multi-model cascade, "measure the simpler alternative first — the most capable model at lower effort". Caches are model-scoped, so a cascade loses cache reuse across its models. — skill reference, SKILL.md "Choosing an effort level"
- **Inspect AI:** connection limits apply per model, so "a grader model from a provider distinct from the one you are evaluating" gets extra concurrency. — [Inspect AI parallelism](https://ukgovernmentbeis.github.io/inspect_ai/parallelism.html)

### Inferences
Ordered for eval-gate-v2:
1. **Code checks before the judge (already done).** Every draft rejected by code checks saves a judge call. Make sure code checks run first and short-circuit, and that the judge never sees drafts the code checks already failed. This matches the step-5 design of measuring the judge on the drafts it actually sees.
2. **Skip unchanged probes and calibration via the cache.** The 4 probes × N drafts and the 2-order pairwise calibration depend only on (judge model, judge prompt hash, params, draft). If none changed, reuse cached verdicts.
   - Re-run them on a judge-prompt or judge-model change, plus on a schedule (e.g. weekly) to catch provider-side model drift under the same ID.
   - Cost: zero. Accuracy: unchanged, as long as the cache key is complete.
3. **Two-stage cascade:**
   - Stage 1 is a cheap judge (Haiku 5.5 at $0.10/$0.50, or Sonnet 5.6 at low effort).
   - Stage 2 is a stronger judge (Sonnet or Opus 5.6) for items below a confidence threshold.
   - Set the threshold on the calibration set with a fixed-sequence or holdout procedure (Trust or Escalate).
   - Confidence signal: agreement across 2–3 cheap samples, or the cheap judge's verbalized confidence. Verbalized confidence is known to be overconfident, which is why the paper uses simulated annotators.
   - Requirement: enough labelled calibration items to set a threshold. The project has 12+ added failing pairs plus the original set, which is probably small for tight α. The stats researcher should size it.
4. **Jury versus single stronger judge.** For a gate, a jury of 2–3 cheap models from different families reduces self-preference bias (relevant: the project already has a self-preference check).
   - It multiplies calls by the panel size, so it saves money only when the members are much cheaper than the alternative judge (PoLL's 7x relied on that).
   - On Anthropic-only infrastructure a "jury" is same-family and loses the diversity benefit.
   - Lower priority than the cascade.

### Gaps
- No evidence was found on cascade or jury performance at the scale of a 60-item golden set. The guarantees are asymptotic and calibration-set-size-dependent.
- The jury composition and per-model prices in PoLL were not verified from the full paper (arXiv blocked).

## 5. Accuracy improvements per token: rubric design, few-shot, calibration-driven refinement, pairwise vs pointwise, confidence

### Takeaway
The cheapest accuracy gains come from:
- clear criteria;
- anchored endpoints;
- binary per-criterion checks;
- refining the rubric against the labelled calibration set.

Few-shot examples help, especially small judges, and become nearly free once cached. Reasoning gives a larger boost than few-shot for small judges. Verbalized confidence is too overconfident to use on its own for abstention.

### Cited Findings
- Criteria are the single biggest design factor: removing them drops human correlation from 0.666 to 0.591 (GPT-4o). Endpoint-only descriptions (score 1 and 5) did best among partial rubrics. — [Yamauchi et al. 2025 (HF)](https://huggingface.co/papers/2506.13639)
- Explicit reasoning (+10.5 points) beat 7-shot ICL (+4.5 points) for small Qwen3 judges (abstract-level). — [arXiv 2509.13332](https://arxiv.org/abs/2509.13332v1)
- Binary, narrowly scoped checks (e.g. "contains gluten?") instead of a holistic 1–5 accuracy score. Align the judge to an expert's pass/fail labels and critiques by iterating the prompt. — [Hamel Husain FAQ](https://hamel.dev/blog/posts/evals-faq/why-do-you-recommend-binary-passfail-evaluations-instead-of-1-5-ratings-likert-scales.html); [Hamel LLM judge](https://hamel.dev/blog/posts/llm-judge/)
- Predictive-probability confidence for LLM judges is brittle and overestimates human agreement. Simulated-annotator confidence works better. — [Trust or Escalate, arXiv 2407.18370](https://arxiv.org/abs/2407.18370)
- Mean of 5 sampled scores correlated better with humans than greedy decoding. Majority vote rounds away information. — [Yamauchi et al. 2025 (HF)](https://huggingface.co/papers/2506.13639)
- Hill-climbing a prompt should use a train/validation/test split, with the test set scored every round, to avoid overfitting the prompt to the eval. — skill reference, `shared/evals/eval-hillclimb.md` (pointer only)

### Inferences
- **Few-shot examples.** Put 2–4 labelled examples (pass and fail, including a code-check-passing but rubric-failing case like the 12 newly added pairs) in the cached system prefix.
  - This also lifts the static prefix well over the 512-token cache minimum, making them about 95% off after the first call on Sonnet 5.6.
  - Risk: the examples must not be drawn from the calibration or test items, or TPR/TNR estimates are optimistic.
- **Refine the rubric from calibration errors, but hold out data.** Split the calibration set (e.g. refine on half, report TPR/TNR on the other half) or the measured judge rates will be inflated.
- **Pairwise versus pointwise.** The harness already does pairwise in both orders for calibration. For per-PR gating, pointwise binary verdicts against the rubric are cheaper: 1 call per draft, versus 2 per pair with order swapping.
  - Pairwise is better kept for A/B comparisons of two system versions, where it is the natural question.
  - No cost/accuracy head-to-head was found for this setup.
- **Abstention.** Ask for a verdict in {pass, fail, unsure}. Route "unsure" to the stronger judge or a human. Do not trust verbalized confidence numbers on their own; validate abstention rates and accuracy on the calibration set.

### Gaps
- No source was found quantifying few-shot gains for frontier Claude judges specifically.
- No primary pairwise-versus-pointwise cost/accuracy comparison was retrieved (arXiv blocked). Other researchers covering judge bias may have position-bias data.

## 6. Speed: concurrency vs rate limits, async clients, retries, timeouts, head-of-line blocking

### Takeaway
Run calls with bounded concurrency sized to the account's rate limits; adaptive concurrency is better than a fixed number. Rely on the SDK's built-in retries rather than adding a second retry layer. Set per-request timeouts with retries in mind. Use the free token-count endpoint and cache reads to stay under input-token limits. For bulk non-interactive runs, batches remove rate-limit pressure entirely.

### Cited Findings
- The Anthropic Python SDK's default timeout is 10 minutes, and `max_retries` defaults to 2: "the SDK retries when it can help, so don't write a retry loop". Timeouts are retried, so wall-clock time can reach `timeout × (max_retries+1)`. Per-request overrides use `client.with_options(timeout=..., max_retries=...)`. — skill reference, SKILL.md "Client config"; `python/claude-api/README.md`
- For high-concurrency async workloads the SDK offers `AsyncAnthropic` with an aiohttp backend (`anthropic[aiohttp]`, `DefaultAioHttpClient`). — skill reference, `python/claude-api/README.md`
- Inspect AI's adaptive connections:
  - default to min 10, start 20, max 100 concurrent connections, ramping up and backing off.
  - Inspect recommends migrating from a fixed `--max-connections` to `--adaptive-connections` for "less exposure to exponential backoff from rate limits".
  - By default 429s retry with exponential backoff indefinitely unless `max_retries` or `timeout` caps them.
  - — [Inspect AI model concurrency](https://inspect.aisi.org.uk/models-concurrency.html); [parallelism](https://ukgovernmentbeis.github.io/inspect_ai/parallelism.html)
- Inspect AI's generation cache is off by default. The `--cache` flag enables a 7-day cache. — [Inspect AI caching](https://inspect.aisi.org.uk/caching.html)
- Batch usage does not count against Messages API rate limits. — [Anthropic batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
- Cache reads do not count toward input-token rate limits on most models. — skill reference, `shared/prompt-caching.md`
- Token counting has separate rate limits from message creation. — [Anthropic token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)
- Structured-output grammar compilation makes the first request with a new schema slower; the compiled grammar is cached up to 24 hours. — [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)

### Inferences
- **The per-call timeout and SDK retries interact.** eval-gate-v2's own per-call timeout plus the SDK's 2 retries can triple worst-case latency and silently turn a slow case into a "timeout" verdict.
  - Either set the SDK `max_retries=0` and own retries in the harness (with jittered exponential backoff that respects `retry-after` on 429), or keep the SDK retries and make the harness timeout ≥ SDK timeout × (retries+1).
  - Choose one layer.
  - Count 429/5xx exhaustion as an infrastructure error, not a model failure. The gate already has `max_crash_rate`; make sure rate-limit errors do not inflate it unfairly between baseline and candidate.
- **Avoid head-of-line blocking.**
  - A thread pool that submits all cases and collects with `as_completed` already avoids most of it.
  - The remaining risk is a few slow calls that hold the run's tail. Use a per-call timeout well below the CI job timeout.
  - Order submissions longest-expected-first (judge calls with long drafts) to shrink the tail.
- **Warm the schema grammar and the prompt cache with one sequential call before fanning out.** Concurrent first requests all pay the write and compile cost and miss each other's cache entries (the same effect as best-effort batch caching).
- **Size workers to the rate limit, not the CPU.** A short-output classifier is input-token-bound. With caching, effective input-token headroom rises because cache reads don't count on most models.
- **Two pipelines:**
  - Per-PR: synchronous calls, smoke subset, cache hits for unchanged cases, low effort.
  - Nightly or merge: the Batch API over the full set with k repeats, calibration and probes, at 50% off with no rate-limit contention.

### Gaps
- The concrete Anthropic per-tier RPM/ITPM/OTPM numbers were not retrieved (the rate-limits page was not fetched), so worker counts cannot be sized numerically here.
- No source was found measuring async versus thread-pool throughput for the Anthropic Python SDK. For about 60–500 calls per run the difference is probably negligible (inference, unmeasured).
- promptfoo and Braintrust caching and concurrency docs were not retrieved within the tool budget.

## Ranked shortlist for eval-gate-v2 (inference, synthesizing the above)

| Rank | Technique | Saving | Effect on accuracy and guarantees | When safe |
|---|---|---|---|---|
| 1 | Cache-skip probes and calibration when the judge model, prompt, params and schema hashes are unchanged; add a weekly forced refresh | Removes 4×N probe calls + 2×pairs calibration calls on most PRs | None if the cache key is complete | Always; add `effort`, `max_tokens` and the schema to the hash |
| 2 | Batch API for nightly full set, calibration and probes | 50% of all tokens; no rate limits | None | Any run nobody waits on (latency usually < 1 h, worst case 24 h) |
| 3 | `effort: "low"` plus a tight `max_tokens` for the classifier and judge; JSON via `output_config.format` rather than tools | Large output and thinking token cut (unmeasured); avoids about 285 tool-prompt tokens per call | Re-measure judge TPR/TNR and system accuracy; may drop on hard items | After an A/B on the calibration set or golden set |
| 4 | Binary verdict + 1–2 sentence rationale-first JSON; one call grading all criteria | Fewer output tokens; fewer calls | Evidence: CoT gives little gain for strong judges with clear criteria | Validate per-criterion TPR/TNR on held-out calibration |
| 5 | Prompt caching with a static rubric + few-shot prefix ≥ 512 tokens, nonce and draft after the breakpoint | About 95% off the static prefix on Sonnet/Opus 5.6 (0.05x read) | None (exact prefix); few-shot may raise accuracy | Check `cache_read_input_tokens` > 0; warm sequentially first |
| 6 | Judge cascade (Haiku 5.5 → Sonnet/Opus 5.6) with a calibration-set threshold | FrugalGPT/TrustOrEscalate-type savings: most items on the cheap tier | Guarantee holds only with enough calibration labels; cascades lose cross-model cache reuse | When the calibration set is large enough for the chosen α |
| 7 | Per-PR stratified smoke subset + sentinel cases; full set nightly | About 2/3 fewer per-PR calls (if 20/60) | Lower power per PR; needs a gate-policy change | Only with stats sign-off |
| 8 | Adaptive repeats (re-run only disagreeing or flaky cases) | Most repeat calls removed | Breaks the current equal-repeats flakiness test; needs a new valid test | Only with stats sign-off |
| 9 | Jury of cross-family small judges | Cheaper than one big judge only if members are much cheaper | Less self-preference bias | When multi-provider keys exist |
| 10 | IRT/tinyBenchmarks item selection | Negligible at 60 cases | n/a | Only if the golden set grows to thousands |
