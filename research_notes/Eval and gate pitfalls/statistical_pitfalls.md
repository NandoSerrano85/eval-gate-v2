# Statistical pitfalls of LLM evals used as CI regression gates

Scope: the statistics behind an eval score and a pass/block gate, applied to eval-gate-v2 (60-case golden set, 54-draft judge calibration set, gate rules: floor 80%, drop >5 pts, exact McNemar p<0.05, exact paired sign-flip with repeats, flaky-case rise, crash rate >5%, cost-without-quality rise; reports Wilson CIs, pass^k, Connor MDE; A/A script; runs on every PR). LLM-judge bias, contamination and CI process are out of scope (other researchers).

Research conditions (read before using these notes):
- arxiv.org and thinkingmachines.ai could not be fetched from this session (DNS blocked by the session's network allowlist). For those papers the findings below come from web-search snippets and secondary write-ups, not from reading the full text. Each such item is marked "[snippet]". Only the Anthropic blog was read in full ("[read]").
- Numbers marked "[my calculation]" are computed by me for the 60-case setting (Python, exact binomial arithmetic). They are illustrations under stated assumptions, not literature values.

---

## 1. Multiple comparisons inside one gate and across many PRs

### Takeaway
A gate that blocks if ANY of several rules fires has a false-block rate well above any single rule's alpha (about 14-23% per PR for 3-5 independent rules at 0.05), and across dozens of PRs a false block becomes near-certain; the standard remedies are Holm/Bonferroni across the alpha-controlled rules, demoting the non-inferential rules (fixed-point drops, floors) to advisory or recalibrating them with A/A runs, and measuring the realised false-block rate empirically.

### Cited Findings
- Kohavi recommends simulating about a thousand A/A tests and checking that p-values are uniform; a non-uniform distribution indicates a broken metric/test, and he reports having to correct Skype metrics after doing this — [Kohavi, "Trustworthy A/B Tests: Pitfalls" slides, 2017](https://exp-platform.com/Documents/2017-05-17EmetricsControlledExperimentsPitfallsKohaviNR.pdf); same practice described in [Statsig, "How to conduct an A/A test"](https://www.statsig.com/blog/how-to-aa-test).
- A 2025 paper, citing Kohavi and Longbotham's A/A experiments, says the false-positive rate of a naive pipeline "can reach up to 30%", far above the nominal 5% [snippet; secondhand citation, original not verified] — [Beyond Normality: Reliable A/B Testing with Non-Gaussian Data, arXiv 2510.23666](https://arxiv.org/pdf/2510.23666).
- A KS test on the p-value distribution of resampled A/A tests is proposed as a formal check of test validity — [t-Testing the Waters, arXiv 2502.04793](https://arxiv.org/pdf/2502.04793) [snippet].
- Miller recommends pre-specifying the hypothesis and effect size via power analysis, and reporting mean differences, SEs, CIs and correlations rather than a single significance verdict — [Anthropic, "A statistical approach to model evaluations"](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read].
- Alpha spending: the cumulative Type I error across looks is pre-specified as a function (Lan and DeMets 1983), allowing flexible timing of analyses — [Lakens, Improving Your Statistical Inferences, ch.10](https://lakens.github.io/statistical_inferences/10-sequential.html); [Todd 2001, Br J Clin Pharmacol](https://bpspubs.onlinelibrary.wiley.com/doi/10.1046/j.1365-2125.2001.01382.x).
- [my calculation] For k independent rules each at alpha=0.05, FWER = 1-0.95^k: k=2 9.8%, k=3 14.3%, k=4 18.5%, k=5 22.6%, k=7 30.2%. (Real rules are positively correlated, so this is an upper bound for the alpha-controlled ones; the non-inferential rules add their own, separately measured, rates.)
- [my calculation] Across PRs, with a per-PR false-block rate of 5%: P(at least one false block) = 64% over 20 PRs, 92% over 50, 99.4% over 100; expected false blocks = 1, 2.5, 5. At a 15% per-PR rate: 96% over 20 PRs.

### Inferences
- In eval-gate-v2, only McNemar, the sign-flip test and the flaky-rise test are alpha-controlled. The floor (80%) and the >5-point drop are fixed-point rules with no stated alpha; their false-block rate is set by run-to-run noise and must be measured (A/A), not assumed. The cost rule's "without a significant quality rise" is a further test. So the per-PR false-block rate is not "5%", and the A/A script is the right instrument for measuring the realised rate of the whole OR-ed gate, per rule and combined.
- Across-PR multiplicity is not something to "correct" in the FWER sense (each PR is a separate decision); it is a budget question: decide an acceptable false-blocks-per-month and set per-PR alpha accordingly, e.g. 100 PRs/quarter at 5% yields ~5 false blocks/quarter.
- Practical options: (a) Holm across the inferential rules (uniformly more powerful than Bonferroni, same FWER guarantee; classic: Holm 1979, not re-verified this session); (b) make one rule primary/blocking (e.g. paired test on per-case mean pass rate) and the rest advisory (warn, require human acknowledgement); (c) hierarchical/gatekeeping order: test the primary rule first, test secondary rules only if needed; (d) calibrate fixed-point thresholds so their A/A false-block rate is a chosen number.
- An A/A script should report the per-rule and the combined OR-gate block rate with a binomial CI on that rate; with e.g. 200 A/A pairs, a 5% rate has a 95% Wilson CI of roughly 2.7-9.0% (standard Wilson arithmetic), so a few dozen A/A runs cannot distinguish 5% from 10%.

### Gaps
- No source found giving a measured family-wise false-block rate for an LLM eval CI gate specifically; the A/B-testing figures are the closest analogue.
- The original Kohavi/Longbotham "up to 30%" A/A study could not be verified.
- Vendor guidance (Braintrust, LangSmith, Arize) on multiplicity in eval gates was not found in this session's searches.

---

## 2. Repeated testing, peeking, re-running until green, sequential tests, e-values, variance reduction

### Takeaway
Re-running a stochastic eval until the gate passes is optional stopping and inflates the false-pass (missed-regression) rate the same way peeking inflates false positives in A/B tests (5 looks at alpha=0.05 gives ~14%); if re-runs are allowed they must be pre-planned (fixed number of repeats, aggregated, or a sequential/anytime-valid test), while within-question resampling and paired analysis are the variance-reduction tools that do transfer to eval gates.

### Cited Findings
- Armitage, McPherson and Rowe (1969): with four interim analyses plus a final one at nominal 5%, Type I error rises to about 14% — [Todd 2001](https://bpspubs.onlinelibrary.wiley.com/doi/10.1046/j.1365-2125.2001.01382.x). Lakens gives 0.142 after 5 looks, 0.374 after 100 looks, 0.530 after 1000 looks — [Lakens ch.10](https://lakens.github.io/statistical_inferences/10-sequential.html) [snippet].
- Group-sequential designs (Pocock, O'Brien-Fleming) run each interim look at a lower nominal alpha to hold overall error; alpha-spending functions (Lan-DeMets 1983) generalise this — [Todd 2001](https://bpspubs.onlinelibrary.wiley.com/doi/10.1046/j.1365-2125.2001.01382.x); [Lakens ch.10](https://lakens.github.io/statistical_inferences/10-sequential.html).
- Johari et al. (KDD 2017, Optimizely): with continuous monitoring, "even with 10,000 samples ... the false positive probability can easily be inflated by 5-10x"; their always-valid p-values (mixture SPRT) control Type I error at any stopping time — [Johari, Koomen, Pekelis, Walsh, "Peeking at A/B Tests"](https://dl.acm.org/doi/10.1145/3097983.3097992) [snippet]. Cost: such tests generally need more samples to reach significance than a fixed-horizon test [snippet, same search].
- Wish's A/A tests: ~4.7% false positives without peeking; always-valid p-values kept it below 5% under peeking — [Towards Data Science, "Wish Tackles Peeking with Always Valid p-values"](https://towardsdatascience.com/wish-tackles-peeking-with-always-valid-p-values-8a0782ac9654/) [snippet].
- E-values / safe anytime-valid inference (SAVI): e-processes and confidence sequences stay valid at any stopping time, so optional stopping and optional continuation do not break error guarantees; reject when the e-value reaches 1/alpha; there may be a safety-power trade-off — [Ramdas, Grünwald, Vovk, Shafer, "Game-Theoretic Statistics and SAVI", Statistical Science 2023](https://arxiv.org/abs/2210.01948); [Grünwald, de Heide, Koolen, "Safe Testing"](https://arxiv.org/abs/1906.07801) [snippets]. E-values from successive studies can be multiplied/combined even when the decision to continue depended on earlier results [snippet, Safe Testing].
- Variance reduction for evals (Miller/Anthropic): resample each question several times and average per question before applying the CLT (Inspect's `epochs`); without CoT, use the next-token probability of the correct answer as a continuous question score; use paired differences — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read]. The blog gives no recommended resample count [read].
- Madaan et al.: continuous metrics showed much higher monotonicity than discrete ones (0.95 vs 0.09 in one comparison) and the authors suggest monitoring continuous metrics during development — [Madaan et al. 2024, arXiv 2406.10229](https://arxiv.org/abs/2406.10229) [snippet; exact table values not verified].

### Inferences
- "Re-run CI until it passes" on a gate with stochastic rules is a sequential test with an unplanned stopping rule. Each re-run is another chance to pass a real regression (Type II inflation) and, symmetrically, re-running a green build "to be sure" adds chances to false-block. If re-runs are permitted, the gate should either (a) pool all runs into one repeated-measures analysis (the existing sign-flip-on-per-case-means path), (b) cap re-runs and spend alpha per look, or (c) use an e-value / confidence-sequence test whose result does not depend on how many times it was looked at.
- CUPED-style regression adjustment (pre-period covariate) has an eval analogue: use the baseline model's per-case score (or historical per-case pass rate) as a covariate. The paired McNemar / sign-flip design already captures most of this, since pairing on cases is the extreme form of covariate adjustment. Miller's figure of 0.3-0.7 inter-model question-score correlation (Section 3) indicates how much pairing helps. (CUPED itself, Deng et al. 2013, was not re-verified this session.)
- Using judge or classifier confidence (a continuous score) as a secondary, advisory metric would raise sensitivity per Madaan/Miller, but it changes what is being gated; keep the binary verdict as the primary rule.

### Gaps
- No source found that measures how often teams re-run LLM eval CI until green, or the resulting miss rate.
- Thinking Machines/other provider guidance on how many repeats to use per case was not found; Miller's blog explicitly gives no count.
- Lakens' figure for 10 looks was not retrieved; a commonly quoted "~19% at 10 looks" could not be verified.

---

## 3. Power, sample size, small sets, Type I vs Type II asymmetry

### Takeaway
A 60-case set gives ±8-10-point 95% intervals around typical pass rates and its paired tests cannot detect drops below roughly 8-10 points (net 6+ cases flipping one way); CLT/normal intervals undercover at this size (use Wilson, exact or Bayesian), and the gate is therefore much better at producing false blocks from fixed thresholds than at catching real small regressions.

### Cited Findings
- Bowyer, Aitchison, Ivanova (ICML 2025 position, spotlight): CLT-based methods "perform very poorly" with fewer than a few hundred datapoints, "usually dramatically underestimating uncertainty"; Bayesian credible intervals and Wilson intervals achieve nominal coverage for small N; Beta-conjugate Bayesian methods consistently outperformed CLT intervals; library `bayes_evals` implements this — [PMLR v267, Bowyer et al.](https://proceedings.mlr.press/v267/bowyer25a.html); [GitHub bayes_evals](https://github.com/sambowyer/bayes_evals) [snippets; the "consistently outperformed" wording is from an automated summary, not verified against the paper].
- Madaan et al.: small benchmarks (COPA, HumanEval) show high variance in both seed variance and 95% CIs; seed variance was generally smaller than bootstrapped 95% CIs — [arXiv 2406.10229](https://arxiv.org/abs/2406.10229); [ResearchGate copy](https://www.researchgate.net/publication/381470978_Quantifying_Variance_in_Evaluation_Benchmarks) [snippets].
- Miller: power analysis relates number of questions, power, false-positive rate and effect size; example hypothesis "Model A outperforms Model B by 3 percentage points" — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read].
- Paired comparisons: frontier models' question-level score correlations are "between 0.3 and 0.7"; higher correlation gives a smaller SE of the mean difference — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read]. The `errorbars` package README gives an example where a 0.620 difference is not significant once paired (p = 0.11) — [PyPI errorbars](https://pypi.org/project/errorbars/) [snippet].
- [my calculation] Wilson 95% intervals at n=60: 48/60 (80%) → 68.2-88.2%; 51/60 (85%) → 73.9-91.9%; 54/60 (90%) → 79.9-95.3%. Naive Wald half-widths: 10.1, 9.0, 7.6 points.
- [my calculation] Exact two-sided McNemar (binomial on discordant pairs) at alpha=0.05: with 3-5 discordant pairs significance is impossible; with 6 or 8 discordant pairs all must go fail-ward (net drop of 6/8 cases = 10/13 points); with 10-12 discordant pairs, net drop of 8 cases (13 points) is needed. So on 60 cases McNemar cannot fire on drops below 10 points.
- [my calculation] Connor's normal-approximation MDE at n=60, 80% power, alpha=0.05 two-sided: with 20% discordance, MDE ≈ 16 points; at 5-10% discordance the formula hits its boundary (MDE equals the discordance rate), i.e. the approximation breaks down and the exact test cannot reach significance. Connor's formula is unreliable at small discordant counts and should be cross-checked against the exact test or simulation.

### Inferences
- Asymmetry in eval-gate-v2: the >5-point drop rule (fires at 4 net cases) is far more sensitive than McNemar (needs ≥6 one-way flips), so in practice the drop rule decides most blocks, and it is the rule with no alpha control. False blocks come mostly from the drop rule and floor; missed regressions of 3-8 points pass every inferential rule.
- Costs are asymmetric and context-dependent: a false block costs developer time and erodes trust (people learn to override), a missed regression ships a worse classifier. The literature agrees the trade-off must be set by choosing alpha, power and a minimum effect of interest up front (power analysis), not by defaulting to 0.05.
- To detect a 5-point paired drop at 80% power with ~10% discordance needs on the order of a few hundred cases (Connor-type formula; my estimate, not a sourced figure). With 60 cases, the honest options are: grow the set, add repeats per case (reduces within-case noise, not between-case sampling error), treat small drops as advisory, or state the MDE prominently so a green gate is not read as "no regression".
- The 54-draft judge calibration set has the same small-N problem: a TPR/TNR estimate on ~27 positives has a Wilson 95% interval about 27 points wide (e.g. 23/27 = 85% → 67.5-94.1%; my calculation), so judge accuracy claims need intervals.

### Gaps
- Bowyer et al.'s exact coverage figures (e.g. coverage of CLT intervals at N=50) were not retrievable (arxiv blocked).
- Madaan et al.'s per-benchmark seed-variance table values were not retrievable.
- No source quantifies real-world costs of false blocks vs missed regressions for eval gates.

---

## 4. Non-independence: clustered items, design effect, clustered SEs

### Takeaway
When several cases come from one template, email thread or source, the effective sample size is much smaller than the case count; clustered SEs on popular benchmarks are up to ~3x naive SEs, and the design effect DEFF = 1 + (m-1)·ICC can turn 60 cases into an effective 20-40.

### Cited Findings
- Miller: cluster standard errors on the unit of randomization when questions come in groups; "clustered standard errors on popular evals can be over three times as large as naive standard errors"; ignoring clustering can make a capability difference appear when none exists — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read].
- Per-benchmark ratios in Miller's paper: DROP clustered SE ≈ 3.05x naive, MGSM ≈ 1.88x, RACE-H ≈ 1.10x — [Miller 2024, arXiv 2411.00640](https://arxiv.org/abs/2411.00640) [snippet].
- `errorbars` implements cluster-robust paired SEs with a t-distribution on G-1 degrees of freedom for G clusters, citing Cameron and Miller (2015) — [PyPI errorbars](https://pypi.org/project/errorbars/) [snippet].
- Qiu (2026): on GSM-Symbolic, 100 problems drawn as 10 templates x 10 variants have SD 9.2 pp vs 2.7 pp from 100 distinct templates (ratio ~3.5); pilot data predicted the ratio as 3.49 vs 3.52 measured; dropping finite-population terms gave 13-21% errors (GSM-Symbolic) and 25-35% (SWE-bench); advises splitting pilot/held-out data by source, not by variant — ["How Many Sources, Not Just How Many Problems", arXiv 2611.33622](https://arxiv.org/pdf/2611.33622) [snippet; single-author preprint, not verified in full].
- Design effect DEFF = 1 + (m-1)ρ; m=10, ρ=0.1 gives 1.9; m=25, ρ=0.1 gives 3.4 — [What AI Red-Team Evaluations Can and Cannot Prove, arXiv 2607.21735](https://arxiv.org/pdf/2607.21735) [snippet]. A paired-LLM-evaluation paper applies a design-effect correction to leaderboard comparisons — [Resolution Diagnostics for Paired LLM Evaluation, arXiv 2605.30315](https://arxiv.org/pdf/2605.30315) [snippet].
- [my calculation] For 60 cases: clusters of m=3 at ICC 0.3 → DEFF 1.6, n_eff 37.5, SE x1.26; m=5, ICC 0.3 → DEFF 2.2, n_eff 27, SE x1.48; m=5, ICC 0.5 → DEFF 3.0, n_eff 20, SE x1.73.

### Inferences
- For an email-intent golden set, likely clusters: several cases derived from one source email/thread, one template with paraphrases, one sender/customer, or one intent label with near-duplicate phrasing. If such structure exists, Wilson intervals, McNemar and the MDE are all too optimistic by sqrt(DEFF), and the exact tests' per-case independence assumption is violated (a whole cluster flips together).
- Remedies: record a `cluster_id` per case; report cluster-robust SEs (or cluster bootstrap) alongside Wilson; for the paired gate, do the sign-flip test at the cluster level (flip signs of per-cluster mean differences), which stays exact under clustering; when growing the set, add new sources rather than more variants of existing ones (Qiu).
- With few clusters (e.g. <20), cluster-robust SEs themselves are biased downward; the cluster-level permutation/sign-flip test is safer than a CRSE z-test (Cameron and Miller's point, cited via errorbars; small-G caveat is standard but not re-verified here).

### Gaps
- No source estimates ICC for intent-classification golden sets specifically.
- Miller's paper's full DROP/RACE numbers were taken from search snippets, not the PDF.

---

## 5. LLM nondeterminism: temperature 0, batch effects, provider changes; repeats and pass^k

### Takeaway
Temperature 0 is not deterministic on hosted APIs: published measurements show up to ~15% accuracy swings across identical runs and 80 distinct completions out of 1000 identical requests; the main cause is lack of batch invariance in server kernels, and providers can also change model behaviour over months, so a gate needs repeats (or a measured flip rate), a fresh baseline run, and pinned model versions.

### Cited Findings
- Atil et al. (Eval4NLP 2025): 5 LLMs configured "deterministically", 8 tasks, 10 runs, zero- and few-shot; accuracy varied by up to 15% across naturally occurring runs, and the gap between best-possible and worst-possible performance (per-item best/worst across runs) reached up to 70%; ideal TARa@10/TAR@10 at temperature 0 would be 100% — [ACL Anthology 2025.eval4nlp-1.12](https://aclanthology.org/2025.eval4nlp-1.12.pdf); [arXiv 2408.04667](https://arxiv.org/abs/2408.04667) [snippets].
- A follow-up study reports gpt-4o-mini gives different outputs roughly a quarter of the time at temperature 0.0 [snippet, attribution to a specific paper unclear] — referenced in search results alongside [Quantifying non deterministic drift in LLMs, arXiv 2601.19934](https://arxiv.org/pdf/2601.19934). Treat as unverified.
- Thinking Machines (He et al., Sep 2025): sampling one prompt 1,000 times at temperature 0 gave 80 unique completions (completions identical for the first 102 tokens; 992 vs 8 split at token 103); with batch-invariant kernels, all 1,000 were identical. Cause: kernels are run-to-run deterministic but not batch-invariant, and server load changes batch size. Model reported as Qwen3-235B by most sources, Qwen3-8B by one — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (not fetched); [Simon Willison summary](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism); [Analytics India Mag](https://analyticsindiamag.com/ai-news-updates/mira-muratis-thinking-machines-cracks-the-code-on-llm-nondeterminism/) [secondary; the 992/8 split is from a secondary write-up].
- Cost of determinism: 26 s default vLLM vs 42 s deterministic for the Qwen3-8B test (~1.6x) [secondary]; LLM-42 reports a 63% slowdown for the batch-invariant matmul kernel — [LLM-42, arXiv 2601.17768](https://arxiv.org/pdf/2601.17768) [snippet].
- Provider-side drift: GPT-4 (March 2023) identified primes vs composites at 84% accuracy, GPT-4 (June 2023) at 51% on the same questions; partly linked to reduced chain-of-thought compliance — [Chen, Zaharia, Zou, arXiv 2307.09009](https://arxiv.org/abs/2307.09009) [snippet]. Press-reported 97.6% → 2.4% figures come from a different test setup — [Fortune](https://fortune.com/2023/07/19/chatgpt-accuracy-stanford-study/).
- pass^k (τ-bench): probability that all k i.i.d. trials of a task succeed, averaged over tasks; gpt-4o ≈ 61% single-trial on τ-retail but pass^8 ≈ 25% — [Yao et al., τ-bench, arXiv 2406.12045](https://arxiv.org/abs/2406.12045) [snippet].
- Miller: resample answers and average per question to reduce within-question variance (Inspect `epochs`) — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read].
- [my calculation] pass^k from a uniform per-case pass probability p: p=0.95 → pass^3 0.857, pass^8 0.663; p=0.90 → 0.729, 0.430; p=0.80 → 0.512, 0.168.
- [my calculation] A/A drop-rule false blocks from flakiness alone (60 cases, m flaky cases each passing w.p. 0.5 per run, rest deterministic, "drop >5 pts" = ≥4 net cases): m=6 → 1.9% per comparison, m=9 → 4.8%, m=12 → 7.6%. So with 15-20% flaky cases, the uncontrolled drop rule alone false-blocks at about the McNemar alpha or more.

### Inferences
- Single-run comparisons on a hosted model mix the PR's effect with batch noise. The existing design (repeats + paired sign-flip on per-case means + flaky-case tracking) matches Miller's advice; the remaining risk is when repeats are skipped (single-run path), where the drop and floor rules act on noise.
- pass^k estimated from n repeats should use the unbiased estimator (C(c,k)/C(n,k) per case, as in τ-bench) rather than (c/n)^k, and is only meaningful when k ≤ n. Report it as a reliability metric, not as a gate, unless the repeats are fixed across PRs (pass^k falls mechanically with k, so comparing pass^3 to pass^5 between runs is invalid; the gate already restricts flaky comparisons to equal repeats, which is correct).
- Provider drift means the baseline must be re-measured with the same model snapshot near the time of the PR run, or the gate measures drift instead of the PR. Pin dated model versions and record them in results; a content-hash cache (the project has one) freezes predictions and removes nondeterminism, but it also hides provider drift, so periodically run uncached.

### Gaps
- No published per-provider run-to-run flip rate for short-label classification (intent) tasks was found; the 15% figure is across mixed tasks and may overstate variance for a short-label classifier.
- Thinking Machines post not read directly (blocked); model identity for the 80-unique experiment is inconsistent across secondary sources.
- No source found on a recommended number of repeats for gating.

---

## 6. Gate threshold design: floors vs relative drops, ratcheting, baseline noise, regression to the mean, Goodhart, non-inferiority

### Takeaway
"No significant drop" is the wrong null for a regression gate because a small, noisy set fails to reject almost anything; clinical non-inferiority testing (a pre-set margin δ, pass only if the CI lower bound of new-minus-baseline lies above -δ) is the established alternative, and baselines must be stored with their own uncertainty rather than ratcheted up to the best noisy run.

### Cited Findings
- FDA guidance "Non-Inferiority Clinical Trials to Establish Effectiveness" (final, Nov 2016) covers choosing the margin, testing, and the need for assay sensitivity (the trial must be able to detect a difference if one existed), which relies heavily on external information when there is no placebo arm — [FDA guidance page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/non-inferiority-clinical-trials) [snippet]. EMA draft guideline EMA/301654/2025 would replace the 2005 margin guideline — [EMA draft](https://www.ema.europa.eu/en/documents/scientific-guideline/draft-guideline-non-inferiority-equivalence-comparisons-clinical-trials_en.pdf) [snippet].
- TOST: equivalence is shown when the (1-2α) CI for the difference lies inside (-δ, δ) (a 90% CI for α=0.05); non-inferiority uses only the lower bound; with δ=0 it reduces to a one-sided superiority test — [Understanding Equivalence and Noninferiority Testing (Dalhousie teaching note)](https://www.mathstat.dal.ca/~hcwang/Teaching/Phar3011/Understanding_Equivalence_and_Noninferiority_Test.pdf) [snippet]; [Trials journal review](https://trialsjournal.biomedcentral.com/track/pdf/10.1186/1745-6215-12-106) [snippet].
- Miller: report CIs on paired differences and use power analysis rather than only significance — [Anthropic blog](https://www.anthropic.com/research/statistical-approach-to-model-evals) [read].
- Seed variance below model differences but small benchmarks high variance — [Madaan et al.](https://arxiv.org/abs/2406.10229) [snippet] (relevant to how far a single baseline run can sit from its true value).

### Inferences
- Floors vs relative drops: an absolute floor (80%) on a 60-case set with true rate 85% sits inside the Wilson interval of a single run (73.9-91.9% for 51/60), so the floor will trip on noise; a floor is better tested as "lower CI bound < floor" (block only when confident it's below) or "upper CI bound < floor", chosen deliberately, rather than on the point estimate.
- The >5-point drop on 60 cases (4 cases) is smaller than both the Wilson half-width and the exact-McNemar detection threshold; it behaves as a noise detector. Either convert it into a non-inferiority test (δ=5 pts: pass if the lower bound of the paired-difference CI > -5 pts, which will usually be inconclusive at n=60, honestly showing the set is too small) or make it advisory.
- Non-inferiority reverses the burden: the PR must show it is not worse by more than δ. At n=60 most PRs will be inconclusive; that is the correct information. A pragmatic gate: block if significantly worse (current tests), pass if non-inferior, and mark "inconclusive" otherwise (advisory, human decision). This three-way outcome avoids both false comfort and false blocks.
- Baseline drift / ratcheting: if the baseline is updated to whichever run scored highest, regression to the mean guarantees subsequent runs look like drops (winner's curse). Store the baseline as per-case pass rates over several repeats, re-run it on the same model snapshot when the provider or prompt changes, and only ratchet on a statistically confirmed improvement. (Regression to the mean and winner's curse are standard concepts; no source fetched in this session.)
- Comparing against a single noisy baseline run doubles the noise of the comparison (two noisy estimates); the paired design removes between-case variance but not within-case flip noise on both sides, which is why repeats on the baseline matter as much as on the PR.
- Goodhart: a gate whose thresholds are visible and whose golden set is fixed invites tuning prompts to the 60 cases; signs are steadily rising pass rate with flat held-out performance. Remedy: a held-out slice not used in PR feedback, periodic refresh, and thresholds tied to an effect size that matters rather than to "beat last run".

### Gaps
- No LLM-eval-specific source on non-inferiority gates or ratcheting baselines was found; the transfer from clinical trials is an inference.
- No sourced quantitative evidence on Goodhart effects or winner's-curse magnitude in eval baselines was found in this session.

---

## 7. A/A testing and false-positive measurement, and its transfer to offline eval gates

### Takeaway
A/A testing is the standard way online experimentation platforms validate that their stated false-positive rate is real (expect ~5% significant results and uniform p-values); it transfers directly to eval gates by running baseline-vs-baseline (same commit, same model snapshot) many times and measuring how often each rule and the combined gate blocks.

### Cited Findings
- Run ~1,000 simulated A/A tests and check the p-value distribution is uniform; non-uniformity reveals metric or variance-estimation problems; skewed metrics and outliers cause it (clumping near p=0.32 indicates outlier dominance); the delta method can fix ratio metrics — [Kohavi pitfalls slides](https://exp-platform.com/Documents/2017-05-17EmetricsControlledExperimentsPitfallsKohaviNR.pdf); [Statsig A/A guide](https://www.statsig.com/blog/how-to-aa-test) [snippets]; book: Kohavi, Tang, Xu, *Trustworthy Online Controlled Experiments* (2020) (not read; [Scribd copy](https://www.scribd.com/document/711189937/Kohavi-Diane-Tang-Xu-Trustworthy-Online-Controlled-Experiments-A-Practical-Guide-to-AB-Testing-2020)).
- A KS test of A/A p-values against uniform is a formal validity check — [arXiv 2502.04793](https://arxiv.org/pdf/2502.04793) [snippet].
- Wish measured ~4.7% false positives in A/A tests without peeking — [Towards Data Science](https://towardsdatascience.com/wish-tackles-peeking-with-always-valid-p-values-8a0782ac9654/) [snippet].
- Naive pipelines' A/A false-positive rate reported up to 30% (secondhand) — [arXiv 2510.23666](https://arxiv.org/pdf/2510.23666) [snippet, unverified].

### Inferences
- Offline transfer: an A/A run is "baseline system vs itself" with the cache disabled (otherwise A/A is trivially identical and measures nothing). Report per rule: block rate with Wilson CI; for p-value rules, a histogram/KS of A/A p-values. Exact discrete tests (McNemar, sign-flip) give conservative, lumpy p-values, so expect a block rate below 5% and a non-uniform histogram even when valid; check "≤ alpha", not "= alpha".
- The A/A rate is conditional on the noise level at the time of measurement (provider load, model snapshot); re-run A/A when the model or provider changes and schedule it periodically.
- A/A measures Type I only. Pair it with an "A/A′" or planted-regression test (deliberately degrade k cases, or swap in a known-worse prompt) to measure power empirically at the effect sizes the team cares about; this validates the Connor MDE, which is unreliable at small discordant counts (Section 3).
- Number of A/A runs: to tell 5% from 10% block rates reliably needs hundreds of A/A comparisons; with LLM cost, resample from stored per-case repeat results (bootstrap over repeats) instead of new API calls where possible, noting this assumes repeats are exchangeable.

### Gaps
- No published example of A/A testing for an offline LLM eval gate was found; the transfer is inferred from the online-experimentation literature.
- Vendor documentation (Braintrust, LangSmith, Arize, Hugging Face, OpenAI) on A/A or false-block measurement was not found in this session's searches.
