# Statistics and compute efficiency for LLM eval regression gates (small labeled sets, stochastic systems), as of late 2026

Scope note for the report writer. The session's network blocked arxiv.org, web3.arxiv.org and proceedings.mlr.press, so I could not open most primary papers. Claims about them come from search-result summaries, the Anthropic engineering post (which I fetched), and conference and venue listings. Standard statistical formulas (McNemar, Connor sample size, Holm, BH, Chen pass@k, TOST) are well-established textbook results. I cite their canonical references, but I did not re-fetch them here. **All numeric power, Type-I and cost figures marked "SIM" are my own stdlib Python simulations** (scripts in the session scratchpad, reproducible) and are not source claims. The SIM generative model has 60–500 cases per suite, made up of 65% "solid pass" cases (p=0.98), 15% "solid fail" cases (p=0.03) and 20% "genuinely stochastic" cases (p ~ U(0.2, 0.8)). A regression of size d lowers p by up to 0.6 on a random subset of cases until the mean drops by d. The null is the same system run twice. Each cell ran 300–2000 simulations, so the Monte-Carlo error is about ±1–3 points.

---

## Q1. Majority vote then McNemar, or paired tests on per-case pass fractions across k repeats?

### Takeaway
Collapsing k repeats to a majority vote throws away most of the information the repeats paid for. A paired test on per-case mean scores (paired t-test, or the equivalent sign-flip permutation test) keeps nominal Type-I error at n≥60 and had roughly 1.5–3x the power of majority-vote McNemar in simulation. This matches Miller's (Anthropic) recommendation to average resamples per question and then analyse paired differences. Keep exact McNemar only for k=1.

### Cited Findings
- Miller's recommendations, per Anthropic's write-up of "Adding Error Bars to Evals" (arXiv 2411.00640):
  - (1) Use the CLT and report the SEM, with CI = mean ± 1.96·SEM.
  - (2) Cluster SEs on the unit of randomization. On popular evals, clustered SEs were "over three times as large" as naive SEs.
  - (3) Reduce within-question variance. With CoT, resample K answers per question, average them per question, and feed the question-level means into the CLT; Inspect's `epochs` parameter does this. Without CoT, use the next-token probability of the correct answer as the score.
  - (4) Analyse paired differences, because the shared question list cancels question-difficulty variance. The SE of the difference shrinks as the Pearson correlation of the per-question scores rises, and frontier models correlate at 0.3–0.7 on popular evals.
  - (5) Use power analysis to choose the number of questions and resamples.
  - [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals); [paper](https://arxiv.org/abs/2411.00640)
- The paired-difference SE formula in Miller (standard, not fetched here) is Var(s_A − s_B) = (Var(s_A) + Var(s_B) − 2·Cov(s_A, s_B))/n, where s are per-question means. Var(eval score) = SEM² — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- Bowyer, Aitchison & Ivanova, "Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints", ICML 2025, PMLR 267:81143–81184. CLT-based intervals "dramatically underestimate uncertainty" (error bars too narrow) on small specialized benchmarks. The authors recommend easy frequentist and Bayesian alternatives and released a simple Python library for the Bayesian methods — [ICML 2025 poster](https://icml.cc/virtual/2025/poster/40132); [PMLR](https://proceedings.mlr.press/v267/bowyer25a.html); [arXiv](https://arxiv.org/abs/2503.01747)
- A third-party PyPI package, `errorbars`, says it implements Miller's CLT and clustered SEs, paired comparisons and an exact McNemar test, with the Cameron & Miller (2015) small-sample cluster correction. Its example shows a paired p=0.11 for a difference that "looked meaningful" unpaired — [PyPI errorbars](https://pypi.org/project/errorbars/)
- Ai2's "Signal and Noise" (arXiv 2508.13144, NeurIPS 2025) defines signal as a benchmark's ability to separate better models from worse, and noise as its sensitivity to random variability. Benchmarks with a higher signal-to-noise ratio gave more reliable small-scale decisions. The study covered 465 models, 30 benchmarks and 14 sizes — [Ai2 blog](https://allenai.org/blog/signal-noise); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115712)
- Madaan et al., "Quantifying Variance in Evaluation Benchmarks" (arXiv 2406.10229, NeurIPS 2024 workshop), measure seed variance and compare it with bootstrapped 95% CIs. Benchmarks with fewer examples showed higher variance. Item analysis and IRT "struggle to meaningfully reduce variance", while simple changes such as cloze or completion framing for MCQ helped for ~7B models — [HF papers / abstract](https://huggingface.co/papers/2406.10229); [review](https://www.themoonlight.io/review/quantifying-variance-in-evaluation-benchmarks)

### Inferences
- **Sanity check of the current design (exact arithmetic).** At k=1, two-sided exact McNemar p = 2·Σ_{i≤min(b,c)} C(b+c, i)/2^{b+c}. The smallest significant configurations are 6:0 (p=0.031), 8:1 (0.039), 10:2 (0.039) and 12:3 (0.035). 5:0 gives 0.0625 and 7:1 gives 0.070. This confirms the project's "6 broken / 0 fixed" note.
- **SIM, one-sided α=0.025 (equivalent to two-sided 0.05 counting only "candidate worse"):**

| n | k | true drop | majority-vote McNemar | paired t on per-case means | Wilcoxon on means | McNemar k=1 |
|---|---|---|---|---|---|---|
| 60 | 3 | 0 (Type I) | 0.004 | 0.026 | 0.021 | 0.011 |
| 60 | 3 | 5 pt | 0.10 | 0.26 | 0.21 | 0.06 |
| 60 | 3 | 10 pt | 0.43 | 0.80 | 0.75 | 0.28 |
| 60 | 5 | 10 pt | 0.51 | 0.92 | 0.87 | 0.28 |
| 200 | 3 | 5 pt | 0.52 | 0.82 | 0.77 | 0.34 |
| 200 | 5 | 5 pt | 0.61 | 0.95 | 0.88 | 0.35 |
| 200 | 5 | 3 pt | 0.26 | 0.57 | 0.42 | 0.15 |
| 500 | 3 | 3 pt | 0.59 | 0.83 | 0.78 | 0.39 |
| 500 | 5 | 3 pt | 0.68 | 0.97 | 0.88 | 0.41 |

  - Majority vote is very conservative: Type I is 0.004 versus a 0.025 target. The "tie = fail" rule and the discreteness of the vote destroy information. The paired t-test on per-case means holds nominal size even at n=60 with these bounded [−1, 1] differences.
  - The Wilcoxon signed-rank test is slightly less powerful here because the differences are heavily tied (multiples of 1/k).
  - Recommended replacement for the k>1 path: d_i = mean_B,i − mean_A,i, and t = d̄ / (s_d/√n), with the p-value from the normal CDF (`statistics.NormalDist`) for n≥30.
  - For an exact, assumption-light version, use a **paired sign-flip permutation test**: p = (1 + #{perm: Σ±d_i ≤ Σd_i})/(1 + P), with P≈2000–10000. That costs O(nP) and runs in well under a second in pure Python for n=500, P=2000. It is about 15 lines of code.
  - A paired percentile bootstrap of d̄ gives an interval with similar behaviour.
- **On Bowyer's CLT warning.** Their concern is mainly coverage of *single-proportion* intervals near 0 or 1 at small n. The project already uses Wilson for single rates, which is one of the standard fixes. For the *paired difference*, the sign-flip permutation test is exact under the null of exchangeability, which sidesteps the CLT concern at n=60 without needing Bayesian machinery. A Beta-binomial posterior (e.g., Beta(1+s, 1+n−s) per system, with P(p_B < p_A − δ) by Monte Carlo using `random.betavariate`) can be written in stdlib, but it ignores pairing unless you model it, so its decision value over the permutation test is low.
- **Clustered SEs.** These matter only if cases share a source (same document, same conversation template, or generated variants of one seed case). Then the cluster-robust SE of the mean is sqrt(Σ_c (Σ_{i∈c} e_i)²)/n, where e_i are residuals. The permutation analogue is simple: **flip signs per cluster rather than per case**, which is a 2-line change. Add a `cluster_id` field to cases. Without one, assume independence.
- **Variance reduction via repeats has diminishing returns.** Var(per-case mean) = p_i(1−p_i)/k. Repeats shrink only the within-case component, not the between-case difficulty component, which pairing removes. Going from k=3 to k=5 raised power from 0.82 to 0.95 at n=200 / 5 pt (SIM). Adding cases also cuts between-case variance in the *difference*, so more cases usually beats more repeats once k≥3.

### Gaps
- I could not open the Miller, Bowyer or Madaan PDFs (arxiv.org was blocked). Bowyer's exact recommended frequentist intervals for paired comparisons, and the name of their library, are unverified.
- The simulations use an assumed mixture of per-case pass probabilities. Real gains depend on the share of genuinely stochastic cases in the golden set. The harness could estimate that share from its own repeat logs.

---

## Q2. pass@k vs pass^k: estimators and when to report each

### Takeaway
pass@k ("at least one of k succeeds") suits best-of-k or retry products. pass^k ("all k succeed") measures reliability and is the right metric for a CI regression gate on user-facing agents. Both have unbiased combinatorial estimators from n≥k trials, each a one-liner with `math.comb`.

### Cited Findings
- Chen et al. 2021 (Codex, arXiv 2107.03374) give the unbiased pass@k estimator per problem as 1 − C(n−c, k)/C(n, k), averaged over problems, where n is samples and c is correct. The naive 1 − (1 − c/n)^k is biased. One example gives 0.917 (unbiased) versus 0.832 (naive) at n=10, c=3, k=5 — [Codex paper](https://arxiv.org/abs/2107.03374); [Arize glossary](https://arize.com/glossary/pass-at-k/)
- pass^k per task = C(c, k)/C(n, k), which is 0 if c<k, averaged across tasks. It is the probability that a random k-subset of the n trials contains only successes. It was introduced by τ-bench (arXiv 2406.12045) and is used by several agentic benchmarks. Some libraries use the plug-in (c/n)^k instead — [benchmarkingagents.com](https://benchmarkingagents.com/pass-at-k); [dart_agent_core docs](https://pub.dev/documentation/dart_agent_core/1.0.13/eval/passCaretK.html)

### Inferences
- My computation: for n=5, c=4, k=3, the unbiased pass^k = C(4,3)/C(5,3) = 4/10 = 0.40, while the plug-in (0.8)³ = 0.512. The plug-in **overstates** reliability at small n.
- For eval-gate: with `--repeats k`, report the **all-trials-pass share** (pass^k at n=k, i.e., the share of cases with c=k) next to the mean pass rate. Gate on it only via a paired comparison, since "all k pass" is just another per-case binary, so exact McNemar applies directly. This catches the common regression where the mean is unchanged but consistency collapses.
- pass^k falls quickly with k for stochastic cases (p^k), so its gate threshold must be set *per k*. Never compare pass^3 to pass^5 across runs.
- pass@k is rarely what a production regression gate wants unless the product really does retry or sample-and-verify.

### Gaps
- I could not retrieve τ-bench's own published pass^k curves (e.g., retail pass^8), or confirm whether its code uses the combinatorial or the plug-in estimator.

---

## Q3. Non-inferiority / equivalence framing vs "significant drop"; TOST; fit with max_drop

### Takeaway
A "significant drop" test passes candidates by default whenever the data are too weak to show harm. At n=60 that is almost always (SIM: 6–10% power at 5 pt). A non-inferiority test ("block unless we can show the drop is smaller than δ") reverses the burden of proof. At n=60 it would block almost everything, so it only becomes practical at n≈200–500. The current max_drop rule is effectively an unadjusted point-estimate rule with a high false-block rate at n=60.

### Cited Findings
- Power analysis relates sample size, power, false positive rate and effect size, and small real differences often go undetected — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- TOST (two one-sided tests; Schuirmann 1987) declares equivalence within ±δ if both one-sided tests reject at α, which is equivalent to the (1−2α) CI lying inside (−δ, +δ). Non-inferiority is the single one-sided test H0: Δ ≤ −δ — standard reference: [Lakens 2017, "Equivalence Tests"](https://journals.sagepub.com/doi/10.1177/1948550617697177) (not fetched in this session)

### Inferences
- **Achievable non-inferiority margin when the true difference is 0.** The one-sided 95% bound is ≈ 1.645·√(p_disc/n), where p_disc is the per-case discordance rate (k=1):

| n | p_disc=0.05 | 0.10 | 0.20 |
|---|---|---|---|
| 60 | 4.7 pt | 6.7 pt | 9.5 pt |
| 200 | 2.6 | 3.7 | 5.2 |
| 300 | 2.1 | 3.0 | 4.2 |
| 500 | 1.6 | 2.3 | 3.3 |

  Computed as √(p_disc/n) because Var(d) ≈ p_disc − Δ² for binary paired data. At n=60, proving "not worse by more than 5 points" is achievable only if discordance is at most ~5%. Averaging over k repeats lowers the effective p_disc and helps.
- **False-block rate of max_drop at 5 pt under the null (SIM, same system twice):** 9.1% at n=60, k=1, and 5.2% with majority vote at k=3. It falls to ~2% at n=200 and ~0% at n=500. On the 60-case set, max_drop alone blocks roughly 1 in 11 no-op PRs. Its power at a true 5-pt drop is only 41–48%.
- **Recommended three-zone gate** (simple and explainable). Compute the one-sided 95% lower bound L of Δ = pass_B − pass_A from the paired test, and the point estimate Δ̂.
  - PASS if L > −δ (non-inferior).
  - BLOCK if the upper bound U < 0 (significant drop), or Δ̂ < −δ (point estimate beyond the margin; this keeps today's max_drop semantics).
  - Otherwise WARN/INCONCLUSIVE: suggest more repeats, run the adaptive top-up (Q4), or require human override.
  - This replaces the max_drop and McNemar pair with one interval and makes "insufficient evidence" explicit instead of silently passing. It is about 20 lines of code on top of the permutation test or bootstrap.
- Choose δ from the business tolerance, not from what n allows. Then use the table above to choose n.

### Gaps
- I did not find any published LLM-eval tooling (OpenAI Evals, Inspect, promptfoo, Braintrust) that documents a non-inferiority gate. Practitioner use of this framing in LLM CI is unverified.

---

## Q4. Sequential testing / adaptive repeats to save API calls

### Takeaway
The simplest sound scheme is a fixed two-stage design. Run k=1 for baseline and candidate on all cases, then top up extra repeats **only on discordant cases**, and analyse with a paired sign-flip permutation test. Because the top-up rule is symmetric in A and B, the permutation test stays valid. In SIM this cost ~44% of the calls of full k=3, at roughly 64–80% of its power. Full anytime-valid e-process machinery (2026 literature) is sound, but it is overkill for 60–500 cases.

### Cited Findings
- Hsu & Shekhar, "Efficient Sequential Evaluation of Large Language Models" (arXiv 2607.17409, NeurIPS 2026) build an anytime-valid confidence sequence for mean correctness over a fixed question bank. This allows stopping once the target accuracy is reached, using reverse-information-projection and testing-by-betting e-values with active question selection — [NeurIPS 2026 listing](https://neurips.cc/virtual/2026/172182); [alphaXiv](https://www.alphaxiv.org/overview/2607.17409)
- CELEUS (NeurIPS/ICML 2026) argues that repeatedly recomputing fixed-n CIs and stopping on them inflates error. It uses e-processes with uncertainty-guided sampling and reports reaching target precision with 54–62% fewer samples than baselines — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148283)
- Rank Confidence Sequences (arXiv 2609.32211) certify top-3 membership for 395 Open LLM Leaderboard models using 6.2% of the full MMLU evaluation — [arXiv listing](https://arxiv.org/pdf/2609.32211)
- Caveat: these are 2026 preprints or conference listings, and I did not verify their numbers against full texts — same sources.

### Inferences
- **Why naive "rerun until it passes" is unsound.** It is optional stopping, and it biases toward PASS. Any adaptive rule must be either (a) pre-registered and symmetric in A and B, or (b) anytime-valid.
- **Recommended two-stage scheme (my design, SIM-checked):**
  1. Stage 1: run A and B once per case and cache both.
  2. For each case with outcome_A ≠ outcome_B, and optionally cases flaky in the stored history, run r more repeats for *both* A and B (r=2 gives k=3 on those cases).
  3. d_i = mean_B,i − mean_A,i (d_i=0 for concordant cases); apply the paired sign-flip permutation test.
  - Validity: under H0 (A and B exchangeable within a case), swapping labels maps the dataset to an equally likely one, and the selection rule "A≠B at stage 1" is invariant to the swap. The permutation null is therefore exact. Type I in SIM was 0.003–0.013 against a nominal 0.025, which is slightly conservative.
  - SIM results:

| n | drop | full k=3 t-test power | two-stage power | calls (vs full k=3) |
|---|---|---|---|---|
| 60 | 5 pt | 0.31 | 0.12 | 44% |
| 60 | 10 pt | 0.76 | 0.54 | 47% |
| 200 | 5 pt | 0.80 | 0.64 | 44% |
| 200 | 10 pt | 1.00 | 0.99 | 47% |

  - For comparison, plain k=1 (33% of calls) had McNemar power 0.34 at n=200 / 5 pt. The two-stage scheme sits between k=1 and full k=3 on both cost and power, and is the best power per API call.
  - Most of the saving comes from caching: baseline results on unchanged cases come from the cache (Q10), so the real cost per PR is often only the candidate's calls.
- **SPRT on a single gate decision.** A Wald SPRT on discordant pairs (H0: P(broken | discordant)=0.5 vs H1: =θ1, e.g., 0.75, with log-likelihood-ratio thresholds log((1−β)/α) and log(β/(1−α))) is ~15 lines. It can stop a full-suite run early when the regression is obvious. It is useful only if cases are executed in a random order and streamed, and the savings matter only for large suites. It is a reasonable later add-on, not a priority.
- **Simplest anytime-valid fallback.** A betting confidence sequence for a mean in [0,1] is about 30 lines of stdlib code, but I would not implement it at n≤500, because the fixed two-stage design captures most of the benefit.

### Gaps
- I found no source that evaluates symmetric two-stage top-up designs specifically for LLM CI gates. The validity argument and the numbers above are my own derivation and simulation.

---

## Q5. Efficient subset selection (tinyBenchmarks, anchor points, Metabench, active evaluation)

### Takeaway
IRT and anchor-point subset methods are built to estimate *one model's* score on 10k+ item benchmarks from ~100 items, and they need many previously evaluated models to fit item parameters. At 200–500 cases with a paired regression design they add complexity and possibly variance for little gain. A **stratified random smoke subset** (plus "recently flipped" cases) is the right tool.

### Cited Findings
- tinyBenchmarks (Polo et al. 2024, arXiv 2402.14992):
  - 100 curated examples per scenario estimate full-benchmark accuracy within ~2% average error. On MMLU (14K items), the best method, IRT++, was within 1.9% for recent LLMs.
  - The approach builds on Anchor Points, treating models as test-takers and fitting IRT on many models' responses.
  - Tiny versions of MMLU, GSM8K, ARC and others are released, with code on GitHub.
  - [arXiv html](https://arxiv.org/html/2402.14992); [GitHub](https://github.com/felipemaiapolo/tinybenchmarks)
- The ~2% figure is an *average* error, so individual estimates can deviate more — [tinyBenchmarks](https://arxiv.org/html/2402.14992)
- Madaan et al.: item analysis and IRT "struggle to meaningfully reduce variance", and the authors caution about artificial variance these methods introduce — [HF papers](https://huggingface.co/papers/2406.10229); [review](https://www.themoonlight.io/review/quantifying-variance-in-evaluation-benchmarks)

### Inferences
- A 2% *absolute-score* error is as large as the 3-point regressions the gate wants to detect, so IRT subsets are the wrong instrument for paired regression detection at this scale.
- **Smoke subset recipe.** Stratify the golden set by tag or category and draw a fixed, seeded proportional sample of about 15–20% (e.g., 40 of 250). Always add cases that flipped in the last N runs and cases tagged `critical`.
  - Use it on every push and run the full suite pre-merge or nightly.
  - Report the smoke result as non-blocking, or blocking only for crashes and critical tags, since its power is low (n≈40 is worse than the n=60 numbers above).
  - Implementation is about 20 lines with `random.Random(seed)`.
- **Disagreement-focused allocation.** Allocating repeats to discordant cases (Q4) is the "active evaluation" idea at the scale that matters here.

### Gaps
- I could not fetch Metabench or newer active-evaluation papers. Their applicability at 200–500 items is not verified.

---

## Q6. Power analysis: cases and repeats needed to detect 3/5/10-point drops

### Takeaway
Power is driven by the number of *discordant* pairs, not by n. At the current n=60, the gate can reliably detect only ~10+ point drops, even with k=5 and a per-case-mean test. A 5-point drop needs about n≈200 with k=3–5 and per-case means, or about n≈300–500 with k=1. A 3-point drop needs about n≈500 with k=5.

### Cited Findings
- Miller recommends power analysis to decide the number of questions and resamples, and whether an eval is worth running at all — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- McNemar sample size (Connor 1987, Biometrics 43:207–211), standard formula: n = [z_{1−α/2}·√ψ + z_{1−β}·√(ψ − Δ²)]² / Δ², where ψ is the discordance probability and Δ is the difference in marginal pass rates. The number of discordant pairs needed is ≈ nψ — [Connor 1987, JSTOR](https://www.jstor.org/stable/2531961) (not fetched in this session)

### Inferences
- **My computations with Connor's formula (α=0.05 two-sided, 80% power; one-sided in parentheses):**

| ψ (discordance) | Δ=3 pt | Δ=5 pt | Δ=10 pt |
|---|---|---|---|
| 0.05 | 434 (342) | — (Δ must be <ψ; 5 pt needs ψ>0.05) | — |
| 0.10 | 870 (685) | 312 (246) | — |
| 0.20 | 1742 (1372) | 626 (493) | 155 (122) |

  Example: ψ=0.10, Δ=0.05 gives n = [1.96·√0.10 + 0.8416·√(0.0975)]²/0.0025 = [0.6198 + 0.2628]²/0.0025 = 311.6 → 312 cases, i.e., ~31 discordant pairs.
- **Exact McNemar power by simulation (k=1, SIM):**
  - n=60: 10% power at Δ=5 pt (ψ=0.10) and 39% at Δ=10 pt (ψ=0.15).
  - n=200: 53% at Δ=5 pt and 96% at Δ=10 pt.
  - n=500: 94% at Δ=5 pt and 52% at Δ=3 pt (ψ=0.10).
- **How repeats change this.** Averaging over k shrinks the within-case variance p(1−p)/k. In SIM (Q1 table), k=5 with per-case means reached 95% power at n=200 / 5 pt, versus 35% for k=1 McNemar. That is roughly a 2.7x reduction in required cases, for 5x the calls per case. Since cached baselines make extra repeats cheap only on the candidate side, the cheapest path to power is usually more cases (planned 200–500) plus k=3 per-case means.
- **Practical rule to implement** (about 10 lines): `required_n(delta, psi_hat, alpha, power)` using `statistics.NormalDist().inv_cdf`, with ψ estimated from the last baseline-vs-baseline run. Print the "minimum detectable drop" (MDD) in every report: MDD ≈ (z_{1−α/2} + z_{1−β})·√(ψ/n). This tells users what the gate cannot see.

### Gaps
- I did not find a published power formula for the per-case-mean (k>1) paired design specific to LLM evals. The general one is n = (z_α + z_β)²·σ_d²/Δ², with σ_d² estimated empirically. This is a standard paired-t result, not from a fetched source.

---

## Q7. Multiple comparisons across suites, graders and gate rules

### Takeaway
Every independent blocking rule tested at α adds false blocks: with m rules the false-block rate is about 1−(1−α)^m. Five rules at 5% each block ~23% of no-op PRs. Use Holm for the family of "regression" tests across suites, keep crash and cost rules as hard guardrails with low false-positive rates by design, and use Benjamini–Hochberg only for exploratory per-tag reporting.

### Cited Findings
- Holm (1979): sort p-values ascending, p_(1) ≤ … ≤ p_(m). Reject H_(i) while p_(i) ≤ α/(m−i+1), and stop at the first failure. This controls the FWER under any dependence and is uniformly more powerful than Bonferroni — [Holm 1979, JSTOR](https://www.jstor.org/stable/4615733) (not fetched)
- Benjamini–Hochberg (1995): find the largest i with p_(i) ≤ (i/m)·q and reject H_(1..i). This controls the FDR under independence or positive dependence — [BH 1995, JSTOR](https://www.jstor.org/stable/2346101) (not fetched)

### Inferences
- My computation: FWER = 1 − 0.95^m gives 14.3% (m=3), 22.6% (m=5) and 33.7% (m=8).
- Combined with SIM: max_drop alone has a ~9% null false-block rate at n=60. So the current gate (McNemar + max_drop + flaky + crash + cost) plausibly blocks well over 10% of no-op PRs at n=60. **Measure this directly** by running baseline-vs-baseline (A/A) and reporting the gate's false-block rate. This is the single most informative cheap experiment.
- Recommendations:
  - (a) Apply Holm across suites and graders for the *regression* family only. This is about 8 lines of code.
  - (b) Crash rate and cost are not hypothesis tests of quality. Keep them as guardrails, but give them interval-based thresholds (Q8, Q9) so each has a known, small false-positive rate.
  - (c) Use BH for "which tags regressed" diagnostics in the report, not for blocking.
  - (d) Pre-declare one *primary* metric per suite, and treat the others as secondary and non-blocking, as in clinical trials.

### Gaps
- No source quantified false-block rates of multi-rule LLM CI gates in practice.

---

## Q8. Flakiness: CI practice and statistically sound flaky thresholds

### Takeaway
Software CI handles flaky tests by detecting them (pass and fail on the same code), quarantining them out of the blocking path while still running them non-blocking, and limiting retries. For LLM evals, a raw "flaky share ≤ 10%" threshold is **not k-invariant**: the expected flaky share rises with k even for an unchanged system. It should be gated as a *paired change* versus baseline at the same k, with an interval.

### Cited Findings
- Google defines a flaky test as one that "exhibits both a passing and a failing result with the same code". John Micco favoured repetition, statistics, and runs that don't block CI — [Google Testing Blog 2016](https://testing.googleblog.com/2016/05/flaky-tests-at-google-and-how-we.html); [Micco label page](https://testing.googleblog.com/search/label/John%20Micco)
- Reported Google figures: ~63k (1.5%) of 4.2M tests flaked in a week, and ~16% of tests show some flakiness. These two numbers are secondhand and not obviously consistent — [Trunk blog](https://trunk.io/blog/what-we-learned-from-analyzing-20-2-million-ci-jobs-in-trunk-flaky-tests-part-2); [Google Testing Blog](https://testing.googleblog.com/2016/05/flaky-tests-at-google-and-how-we.html)
- Gradle retries failed test classes and quarantines "too-flaky" tests into a nightly job, so coverage is kept — [Gradle blog](https://blog.gradle.org/how-we-handle-flaky-tests-in-gradle)
- Bitrise passes the build if a test passes on retry and marks it flaky; quarantined tests are skipped until removed — [Bitrise docs](https://docs.bitrise.io/en/bitrise-ci/testing/detecting-and-quarantining-flaky-tests)
- Datadog offers an "attempt-to-fix" mode that retries a test a set number of times on the fixing commit — [Datadog docs](https://docs.datadoghq.com/ko/cicd/features/flaky_management/)
- Whole-job retries hide which tests failed the first time and should be limited to infrastructure failures — [DevOps.com](https://devops.com/your-ci-retries-are-hiding-real-bugs)
- GitHub reported reducing flaky builds by 18x — [GitHub blog](https://github.blog/engineering/infrastructure/reducing-flaky-builds-by-18x/)

### Inferences
- **The k-dependence (my computation).** P(case flaky | p, k) = 1 − p^k − (1−p)^k.
  - A "solid" case with p=0.98 is flaky with probability 3.9% at k=2, 5.9% at k=3, 9.6% at k=5 and 18.3% at k=10.
  - For the SIM mixture, the expected flaky share is 12.2% (k=2), 18.3% (k=3), 25.5% (k=5) and 35.3% (k=10).
  - So a fixed 10% threshold fires more often just because the user asked for more repeats. That is a design bug.
- **Fix (about 15 lines).** Compute flaky share for baseline and candidate *at the same k*, and test the paired change. Each case is a binary flaky/not-flaky pair, so exact McNemar applies. Alternatively, block if the Wilson lower bound of the candidate's flaky share exceeds the baseline's Wilson upper bound. Better still, gate on the mean per-case variance p̂(1−p̂), which is k-normalized.
- **Separate infrastructure flakiness from model stochasticity.** Crashes, timeouts and 5xx errors should be retried with a capped retry count (e.g., ≤2, logged) and counted in the crash rate. Wrong answers must never be retried away.
- **Quarantine list.** Keep cases with high historical flakiness and no clear signal in a `quarantine` tag. Run them and report them, but exclude them from blocking rules, and review them periodically, as Gradle does with its nightly job.
- **Crash-rate threshold with an interval.** Use the Wilson upper bound or an exact binomial test against the 5% guardrail rather than the point estimate. At n=60 a single extra crash moves the rate by 1.7 points.

### Gaps
- No LLM-eval-specific published flaky-threshold guidance was found. The k-normalization argument is my own derivation.

---

## Q9. Cost and latency comparisons with uncertainty; Pareto gating

### Takeaway
Use a paired bootstrap over cases for the cost ratio mean_B/mean_A, and block on the lower CI bound exceeding the threshold, not on the point estimate. For p95 latency at n≤200, use distribution-free order-statistic CIs or a bootstrap, and treat latency as a warning, because p95 from 60 samples rests on about 3 observations. Pareto framing (block only if the candidate is worse on quality and not better on cost or latency) is a clean replacement for "cost up >25% unless pass rate rose significantly".

### Cited Findings
- Paired resampling and power analysis are the recommended uncertainty tools for eval comparisons — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- Batch API usage is charged at 50% of standard prices, which changes the cost metric when evals are run via batch — [Anthropic batch docs](https://docs.anthropic.com/en/docs/build-with-claude/batch-processing)

### Inferences
- **Cost ratio CI (my recommendation, about 20 lines).** Resample case indices with replacement B=2000 times using `random.Random(seed)`. For each resample compute R* = Σ cost_B / Σ cost_A over the resampled cases, then take the 2.5% and 97.5% percentiles. Block if the lower bound is above 1.25. Pairing by case cancels input-length variation, so the CI is typically much tighter than unpaired.
  - Cost is often near-deterministic per case (token counts), so the CI will be narrow. The real issue is ensuring cost is computed from *uncached list price*, or consistently from billed price, on both sides. Otherwise a cache hit on one side fakes a regression.
- **p95 latency.** A distribution-free CI for the q-quantile uses order statistics X_(l), X_(u), where l and u come from Binomial(n, q) quantiles. At n=60, q=0.95, the upper bound is essentially the maximum. Recommend comparing **median latency per case paired** (sign test or permutation on log-latency differences), and reporting p95 only descriptively unless n≥200. Latency is also confounded by provider load, so run A and B interleaved in time, or block on latency only with a large margin.
- **Pareto gate.** Define the candidate as "dominated" if quality is non-inferior-failing (Q3) AND cost or latency is not significantly better. This generalizes the current cost rule and keeps one decision table, at about 10 lines.

### Gaps
- No published LLM-eval cost-gating methodology was found. These are standard bootstrap and quantile results applied by me.

---

## Q10. Efficiency: caching, seeds, batch APIs, prompt caching, storage

### Takeaway
The largest real-world saving is not statistical. It is **never re-running the baseline**: a content-hash cache of model and grader calls keyed on everything that affects the output, plus a repeat index. Batch APIs halve cost for non-urgent runs (nightly or full suites), and prompt caching cuts the cost of shared system prompts and few-shot prefixes. For storage, use stdlib JSONL (gzip) for run logs and stdlib `sqlite3` for the cache; Parquet and DuckDB are unnecessary below ~10^6 rows and add dependencies.

### Cited Findings
- Anthropic's Message Batches API charges all usage at 50% of standard prices. Batches are asynchronous; the docs recommend the 1-hour prompt-cache duration for batches with shared context, and batching and prompt caching can be combined — [Anthropic batch docs](https://docs.anthropic.com/en/docs/build-with-claude/batch-processing); [Anthropic news](https://anthropic.com/news/message-batches-api); [Simon Willison](https://simonwillison.net/2024/Oct/8/anthropic-batch-mode)
- Cache reads are reported as a further ~90% discount on cached input tokens (i.e., ~0.1x base input price). This comes from secondary sources only, and sources conflict on exactly how batch and cache discounts stack — [DEV guide](https://dev.to/jangwook_kim_e31e7291ad98/anthropic-message-batches-api-production-guide-cut-llm-costs-50-at-scale-54e); [DEV guide 2](https://dev.to/gabrielanhaia/anthropic-message-batching-when-50-off-is-worth-the-latency-4jfc)
- Inspect's `epochs` parameter is the reference implementation of per-question resampling — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)

### Inferences
- **Cache key design.** Use sha256 over canonical JSON (`json.dumps(sort_keys=True, separators=(",", ":"))`) of: provider, model id/snapshot, all sampling params, the full rendered messages and tool schemas, the system-under-test version or prompt-file hash, the grader id/prompt hash, and the **repeat index r**.
  - Including r makes k repeats produce k distinct cache entries that replay deterministically, so reruns of CI are reproducible and free.
  - Excluding r would silently collapse repeats into one sample and destroy the stochasticity being measured. That is the main pitfall.
  - Cache grader (LLM-judge) calls separately, keyed on the judged output's hash plus the grader config, so a candidate that produces identical outputs costs zero grader calls.
- **Baseline reuse.** Store baseline per-case results keyed by (case hash, system hash). When the PR changes only some prompts or tools, unchanged-system cases hit the cache for both arms. Combined with the two-stage top-up (Q4), steady-state PR cost is roughly the candidate's first pass plus top-ups on discordant cases.
- **Seeds.** Use a seeded `random.Random` for case sampling, bootstrap and permutation so the gate decision is reproducible from the logs. Provider-side "seed" parameters are best-effort at most and should not be relied on for determinism (from memory, not verified this session; see Gaps). The cache is the determinism mechanism.
- **Storage sizing (my estimate).** One row per (case, arm, repeat) with ids, verdict, score, cost, latency and an output hash is ~200–500 bytes as JSON, so 10^6 rows ≈ 0.2–0.5 GB of raw JSONL. gzip typically shrinks repetitive JSON several-fold (not measured here).
  - Store full model outputs content-addressed (by hash) once, not per row.
  - Up to ~10^5 rows, JSONL plus streaming aggregation (one pass, O(#cases) memory) is ideal.
  - For the cache and cross-run history queries ("cases flipped in the last N runs"), stdlib `sqlite3` with an index on (case_id, system_hash) handles 10^6 rows easily with zero new dependencies.
  - Parquet and DuckDB give columnar speed but violate the stdlib-only constraint, and are not needed at this scale.
- **Streaming summaries.** Maintain running counts (b, c, n), per-case sums and sum-of-squares for the paired t-test, and a running cost sum while consuming JSONL. Bootstrap and permutation need only the per-case d_i vector, which is O(n) memory (n ≤ 500).
- **Batch API fit.** Use it for nightly full-suite and baseline-refresh runs where hours-scale latency is fine. Keep interactive PR smoke runs on the synchronous API.

### Gaps
- I could not fetch Anthropic's or OpenAI's current pricing pages. The exact cache-read multiplier, the cache-write premium, how batch and cache discounts stack, OpenAI's batch discount, and provider seed-determinism guarantees as of late 2026 need verification.
- Compression ratios for JSONL eval logs were not measured.

---

## Q11. Method scorecard: stdlib implementability, size, and decision value at n=60–500

### Takeaway
The highest-value, lowest-complexity changes are listed below. Every item fits in a pure-stdlib module.
1. A paired permutation or t-test on per-case means for k>1, replacing majority vote.
2. An A/A false-block-rate check and an MDD readout.
3. A k-normalized, paired flaky rule.
4. A repeat-index-aware content-hash cache.
5. A three-zone (pass / inconclusive / block) non-inferiority decision.

Skip IRT subsets, full e-process machinery, Bayesian hierarchical models, and Parquet or DuckDB.

### Cited Findings
- Per-question resampling plus paired differences plus power analysis is the Anthropic-recommended core — [Anthropic engineering](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- IRT subset methods target ~100-item estimates of 10k+ benchmarks with ~2% average error — [tinyBenchmarks](https://arxiv.org/html/2402.14992). IRT struggles to reduce variance — [Madaan et al.](https://huggingface.co/papers/2406.10229)
- Anytime-valid sequential evaluation is an active 2026 research area (Hsu & Shekhar; CELEUS) — [NeurIPS 2026](https://neurips.cc/virtual/2026/172182); [CELEUS](https://neurips.cc/virtual/2026/poster/148283)

### Inferences
All LOC (lines of code) figures are my estimates. All decision-value figures come from the SIM and computations above.

| Method | Stdlib? | ~LOC | Decision value at n=60 | Value at n=200–500 | Priority |
|---|---|---|---|---|---|
| Paired sign-flip permutation (or t) on per-case means, k>1 | yes (`random`, `statistics`) | 15–25 | power at 10 pt: 0.43→0.80 (k=3) | 5 pt: 0.52→0.82 (k=3, n=200) | **1** |
| A/A run: measured gate false-block rate + MDD in report | yes | 20 | exposes ~9% max_drop false blocks | calibrates thresholds | **1** |
| k-normalized / paired flaky rule | yes | 15 | removes spurious blocks as k grows | same | **1** |
| Content-hash cache incl. repeat index (sqlite3) | yes (`hashlib`, `sqlite3`, `json`) | 60–100 | baseline calls → ~0 | same, bigger absolute savings | **1** |
| Three-zone non-inferiority decision (replaces max_drop + McNemar pair) | yes | 20 | mostly "inconclusive" (honest) | NI margin 2–4 pt feasible | 2 |
| Two-stage top-up repeats on discordant cases | yes | 30 | ~44% of k=3 calls | 0.64 vs 0.80 power at 44% calls | 2 |
| pass^k / all-trials-pass share (unbiased) + McNemar on it | yes (`math.comb`) | 10 | catches consistency regressions | same | 2 |
| Holm across suites/graders; BH for tag diagnostics | yes | 10–15 | cuts compounded false blocks | essential with many suites | 2 |
| Paired bootstrap CI on cost ratio; paired median-latency test | yes | 20–30 | avoids noise-driven cost blocks | same | 2 |
| Required-n / MDD calculator (Connor) | yes (`NormalDist`) | 10 | tells you 60 is too small for 5 pt | sizes the 200–500 set | 2 |
| Stratified seeded smoke subset + recent flips | yes | 20 | fast feedback, non-blocking | same | 3 |
| Cluster-level sign flips (needs `cluster_id`) | yes | 5 | only if cases share sources (clustered SE can be 3x larger) | same | 3 (if clustered) |
| Batch API path for nightly/full runs | yes (HTTP client) | 50+ (adapter) | 50% cost on non-urgent runs | same | 3 |
| SPRT early stop on streamed discordant pairs | yes | 15 | minor | modest | 4 |
| Beta-binomial Bayesian posterior (Bowyer-style) | yes (`random.betavariate`) | 20 | duplicates Wilson + permutation | low | 4 |
| Anytime-valid confidence sequences / e-processes | yes but subtle | 30–60 | low at this n | low–medium | skip for now |
| IRT / tinyBenchmarks / anchor points | no (needs fitting libs, many models) | 200+ | negative | negative | skip |
| Parquet / DuckDB storage | no | — | none | none below 10^6 rows | skip |

### Gaps
- The SIM numbers depend on my assumed case-difficulty mixture. The project should re-run them with per-case pass probabilities estimated from its own repeat logs (a 50-line script) before fixing thresholds.
- Primary-source verification of Miller's exact power formulas, Bowyer's recommended small-n paired method, and τ-bench's estimator was blocked by the network (arxiv.org and proceedings.mlr.press not resolvable from this session).
