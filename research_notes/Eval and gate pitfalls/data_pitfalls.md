# Data and benchmark-design pitfalls of LLM evaluation sets (golden sets, calibration sets, benchmarks)

Method note for the report writer: arxiv.org and hamel.dev could not be fetched from this session (the network blocks them). The only full page read was Anthropic's "Demystifying evals for AI agents". Every other finding comes from search-result summaries of the primary sources, and the URLs point at those primary sources. Numbers are quoted as the search results gave them, with version differences noted. Anything not confirmed is marked UNVERIFIED or listed under Gaps.

Project facts these notes are applied to (from the assignment, not from research): golden set = 60 synthetic support emails, 5 intents, one author and labeler. Judge-calibration set = 54 drafts as 27 pass/fail pairs: 30 drafts (15 pairs) human-labeled, 24 drafts (12 pairs) written and labeled by an AI and marked "ai-unreviewed". The gate compares candidate and baseline on the same fixed set on every PR.

## Q1. Overfitting to a fixed eval set through repeated use (adaptive reuse, leaderboards, Goodhart)

### Takeaway
Reusing a holdout adaptively breaks the independence that makes its score valid; that is a theorem, not a hunch. Measured in practice, though, the damage on large, rotating benchmarks has been small (Kaggle) or overshadowed by distribution shift (ImageNet). The damage grows as the set gets smaller and as the feedback per query gets richer. A 60-item set read on every PR, with per-case results visible, is the risky case: few items and rich feedback. Defenses: keep a holdout that developers don't look at, release coarse feedback, rotate fresh cases in, and run a held-out "fresh sample" check now and then (GSM1k-style).

### Cited Findings
- **Mechanism.** Standard holdout validation assumes the model is independent of the holdout data. Once a team changes the model based on a holdout score it has seen, that assumption breaks, and repeated reuse leads to overfitting the holdout. — [Dwork, Feldman, Hardt, Pitassi, Reingold, Roth, "The reusable holdout", Science 2015 (Google Research blog summary)](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/); [arXiv 1506.02629](https://arxiv.org/abs/1506.02629)
- **Thresholdout remedy.** The analyst reads the holdout only through a mechanism that returns the training-set value unless it differs from the holdout value by more than a threshold, and adds calibrated noise (differential privacy). The number of queries it can answer is exponential in the holdout size, provided the number of "overfitting events" is at most quadratic in that size. — [Dwork et al., UPenn project page](https://cis.upenn.edu/~aaroth/reusable.html); [arXiv 1506.02629](https://arxiv.org/abs/1506.02629)
- **Ladder.** A related "Ladder" algorithm gives better accuracy for leaderboards: it reports a new score only when the improvement is significant. — referenced in the [Google Research blog](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/). Authorship (Blum & Hardt, ICML 2015) and the exact rule come from background knowledge: UNVERIFIED this session.
- **Kaggle evidence.** A meta-analysis of more than 100 Kaggle competitions used the public-versus-private leaderboard gap as the measure of adaptive overfitting and found "little evidence of substantial overfitting" in classification competitions. — [Roelofs et al., "A Meta-Analysis of Overfitting in Machine Learning", NeurIPS 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning). Caveat: Kaggle test sets usually hold thousands of examples, and teams see only an aggregate public score. This is background knowledge, UNVERIFIED for specific competitions.
- **ImageNet and CIFAR-10 recreated.** Accuracy dropped 11–14% on a recreated ImageNet test set and 3–15% on CIFAR-10. The authors attribute this to the new images being slightly "harder" (distribution shift), not to adaptive overfitting: model rankings were largely preserved. — [Recht et al., "Do ImageNet Classifiers Generalize to ImageNet?", ICML 2019](https://arxiv.org/abs/1902.10811). Later work disputes the cause (statistical bias in the replication, multi-label prevalence). — [search summary citing arXiv 2005.09619 and 2412.18409](https://arxiv.org/pdf/2412.18409)
- **Fresh-sample check on LLMs (GSM1k).** GSM1k is a newly written, human-authored set that mirrors GSM8K. Some models dropped up to 13% on it relative to GSM8K, and the Phi and Mistral families showed near-10% gaps "across almost all model sizes". Frontier models (Gemini, GPT, Claude) showed minimal overfitting. The gap correlated with how likely a model was to generate GSM8K items, which points to partial memorization. The authors withheld GSM1k from release to prevent future contamination. — [Zhang et al., "A Careful Examination of LLM Performance on Grade School Arithmetic", NeurIPS 2024 D&B](https://arxiv.org/abs/2405.00332); [Scale summary](https://labs.scale.com/papers/llm-performance-grade-school-arithmetic)
- **Saturation as a Goodhart symptom.** Anthropic: "SWE-Bench Verified scores started at 30% this year, and frontier models are now nearing saturation at >80%." It also warns, "we do not take eval scores at face value until someone digs into the details". — [Anthropic, "Demystifying evals for AI agents"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

### Inferences
- Thresholdout's guarantee grows with holdout size, and n=60 is tiny. A developer who reads the per-case diffs on every PR is effectively running unlimited, unnoised, fine-grained queries. That is the regime where adaptive overfitting is cheapest. The benign Kaggle result does not transfer: those sets were large, and feedback there was a single aggregate number.
- Overfitting a prompt to a golden set looks like this: prompt edits that fix the specific failing emails (named products, exact phrasings) without generalizing. On 60 items, each fixed case moves accuracy by 1.67 points.
- Practical defenses that scale down to this project:
  - (a) Split the golden set into a "dev" part, which developers may inspect and iterate on, and a "holdout" part, where the gate reports only the aggregate or pass/fail and per-case outputs stay hidden.
  - (b) Hold a small sealed set, GSM1k-style, written fresh and run only at milestones. A large drop relative to dev means overfitting.
  - (c) Rotate: add new cases, ideally from real failures, on a schedule, and retire cases that every system passes.
  - (d) Canary cases: a few items whose expected answer is deliberately unusual but correct, to detect prompts that memorize set-specific patterns. This idea is an inference; no source was found that tests it.

### Gaps
- No source found that quantifies how many iterations it takes to invalidate a small (under 100 item) LLM golden set. Dwork et al. give asymptotic bounds, not practitioner rules of thumb.
- Could not open the Ladder paper or Thresholdout parameters to give concrete threshold and noise values for n=60.
- No public evidence found on "canary cases" as an overfitting detector for prompt iteration. The term is used mainly for contamination canary strings, such as the BIG-bench canary GUID (background knowledge, UNVERIFIED).

## Q2. Label quality: error rates, single labelers, ambiguity, effect on a gate

### Takeaway
Even heavily curated benchmarks carry a few percent of label errors, and some subsets far more. Errors concentrate in ambiguous or poorly specified items. They can flip model rankings when the gap is small, and they make up much of the apparent "failure" on near-saturated sets. A one-person, unreviewed labeling pass should be assumed to contain errors. The remedy is a second independent labeler, or model-flagged review (Platinum-style), plus an explicit "ambiguous" bucket.

### Cited Findings
- **Classic test sets.** At least 3.3% of labels are wrong on average across 10 widely used test sets (lower bound; earlier arXiv versions say 3.4%). The ImageNet validation set has at least 2,916 errors (about 6%). The errors were found with confident learning, then validated by crowdsourced human review. — [Northcutt, Athalye, Mueller, "Pervasive Label Errors in Test Sets Destabilize ML Benchmarks", NeurIPS 2021 D&B](https://arxiv.org/abs/2103.14749)
- **Ranking flips.** On corrected ImageNet labels, ResNet-18 outperforms ResNet-50 once the prevalence of originally mislabeled test examples rises by just 6%. Small label noise can therefore reverse which model "wins". — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- **MMLU.** An estimated 6.49% of MMLU questions contain errors (MMLU-Redux, manual re-annotation; v1 covered 3,000 questions in 30 subjects, a later version 5,700 in all 57). 57% of the analysed Virology items contain errors, many on simple questions, which points to parsing errors during dataset construction. — [Gema et al., "Are We Done with MMLU?", NAACL 2025](https://aclanthology.org/2025.naacl-long.262)
- **GSM8K and Platinum benchmarks.**
  - About 5% of GSM8K has errors.
  - "For the majority of benchmarks we investigate, more than half of model failures can be attributed to label noise."
  - GSM8K-Platinum: of 1,319 original test items, models flagged 219. After manual review, 110 were rejected, 10 relabeled and 99 verified, leaving 1,209.
  - Method: run several strong models, flag every item that any model gets "wrong", then manually review only the flagged items.
  — [Vendrow et al., "Do Large Language Model Benchmarks Test Reliability?", 2025](https://arxiv.org/abs/2502.03461); [GSM8K-Platinum dataset card](https://huggingface.co/datasets/madrylab/gsm8k-platinum/blob/main/README.md)
- **Ranking effect on GSM8K.** Before the revision, DeepSeek-R1 ranked third-lowest on GSM8K. After it, R1 was among the top performers. — [Stanford AI Lab blog "Fantastic bugs"](https://ai.stanford.edu/blog/fantastic-bugs) (secondary source)
- **SWE-bench.** OpenAI's SWE-bench Verified filtered out a large share of the original samples as underspecified or having invalid tests. The often-quoted figure is 68.3% filtered, from background knowledge: UNVERIFIED this session.
- **Unambiguous-task standard.** "A good task is one where two domain experts would independently reach the same pass/fail verdict." Each task should have "a known working output that passes all graders". "A 0% pass rate across many trials (i.e. 0% pass@100) is most often a signal of a broken task, not an incapable agent." — [Anthropic, "Demystifying evals for AI agents"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **The single-labeler view from practitioners.** Husain & Shankar's FAQ endorses a single domain expert as the quality decision-maker (a "benevolent dictator") as the minimum viable setup, for consistency and speed. — [Hamel Husain & Shreya Shankar, AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) (from search summary; page not fetched)
- **Criteria drift.** Users "need criteria to grade outputs, but grading outputs helps them define criteria". Participants kept refining criteria while grading, even going back to change earlier grades. The authors conclude it is "impossible to completely determine evaluation criteria prior to human judging of LLM outputs." — [Shankar et al., "Who Validates the Validators?", UIST 2024](https://people.eecs.berkeley.edu/~bjoern/papers/shankar-validators-uist2024.pdf)

### Inferences
- **Applying published error rates to this set.** Applying the 3–6% curated-benchmark error rates to a 60-item, single-labeler golden set implies roughly 2–4 wrong labels. Single-labeler, unreviewed sets plausibly sit at or above that range, because Northcutt's and MMLU's sets had at least some curation. This is an extrapolation, not a measurement.
- **Effect on a paired gate.** A wrong label penalizes whichever system gives the *correct* answer. If the candidate fixes a case the baseline got "right" under a wrong label, the gate records a regression. On 60 items, 2–3 such cases (3–5 points) can be the whole difference between candidate and baseline. Northcutt's ranking flip and the R1/GSM8K reversal show this happens in practice.
- **Platinum-style audit (cheap and directly applicable).** Run several diverse systems or models over the golden set. Every item that one or more of them gets "wrong" is a candidate label error, so have a second person review only those items. Keep a "contested/ambiguous" flag, so contested items are either fixed, dropped or reported separately, not silently counted.
- **Ambiguity in this project.** The intent taxonomy (order_status / artwork_problem / reprint_request / refund / other) has natural overlaps: "artwork is wrong, please reprint" and "reprint or refund?". These are exactly the items where independent labelers will disagree. Agreement on a double-labeled sample (even 15–20 items) measures how much of the gate's signal is label noise.
- **Criteria drift in the calibration set.** One person's 30 calibration labels were probably written with criteria that evolved during labeling. Re-grading the earliest-labeled items blind, after finishing, is a cheap check. This is an inference from Shankar et al.

### Gaps
- No published inter-annotator agreement figure was found for customer-support intent classification specifically.
- No study found that measures label-error rates of *single-author synthetic* eval sets compared with crowd-labeled ones.
- The SWE-bench Verified filtering percentage could not be verified this session.

## Q3. Synthetic, AI-written and AI-labeled eval data

### Takeaway
LLM-generated eval data works acceptably for simple tasks; intent detection is the best-supported case. It degrades for harder tasks, is longer and more homogeneous than real data, and can favor the generator's own model family, especially for smaller models. LLM-generated labels tend to be lenient and favor LLM-based systems. Relative comparisons (A vs B) are more robust than absolute scores, which matters for a candidate-vs-baseline gate. Unreviewed AI-written-and-labeled calibration items are circular when a model of the same family is the judge or the system under test.

### Cited Findings
- **Synthetic benchmarks by task.** Synthetic data works well as a stand-in benchmark for simple tasks such as **intent detection**. It is less representative for NER, and its effectiveness diminishes as tasks get more complex. — [Maheshwari, Ivanov, El Haddad, "Efficacy of Synthetic Data as a Benchmark", 2024](https://arxiv.org/abs/2409.11968)
- **Generator bias.** The same paper defines a "bias factor": a model's score on its own generated data compared with its score on data from other LLMs. Smaller models tend to do better on their own data; larger models show little to no bias. Recommendation: average performance across synthetic data **from several generators** for a more robust benchmark. Caveat: 6 datasets and 3 tasks only. — [Maheshwari et al. 2024](https://arxiv.org/abs/2409.11968)
- **Synthetic test collections (IR).** Synthetic queries are longer than real ones. LLM judges assign slightly higher relevance than humans (Bland–Altman analysis). LLM-based systems score higher when judged with synthetic judgments. The bias "could be significant" for absolute performance but "may not be as significant" for relative comparisons. — [Rahmani, Ramineni, Yilmaz, Craswell, Mitra, "Towards Understanding Bias in Synthetic Data for Evaluation", 2025](https://arxiv.org/abs/2506.10301). An earlier preliminary analysis by the same group found "little to no bias" towards systems built on the generating LLM. — [Rahmani et al., "Synthetic Test Collections for Retrieval Evaluation", SIGIR 2024](https://arxiv.org/pdf/2405.07767). The two sources partly disagree; the later paper is the more thorough analysis.
- **Machine translation.** LLM-generated MT benchmarks show strong self-bias toward the generating model. The bias arises from both test generation and LLM-based evaluation. — 2025 paper surfaced in [search results (ACL Anthology 2026.acl-long.1661)](https://aclanthology.org/2026.acl-long.1661.pdf). Title and numbers not verified: UNVERIFIED detail.
- **Self-recognition and self-preference.** GPT-3.5 Turbo, GPT-4 and Llama 2 disproportionately favor summaries they wrote themselves over those by other LLMs and humans. Out of the box, they distinguish their own outputs at above 50% accuracy, and at above 90% after fine-tuning on 500 examples. Self-preference strength correlates linearly with self-recognition ability. — [Panickssery, Bowman, Feng, "LLM Evaluators Recognize and Favor Their Own Generations", NeurIPS 2024](https://arxiv.org/abs/2404.13076). A 2025 follow-up argues part of the apparent self-preference may reflect genuine quality differences. — [Do LLM Evaluators Prefer Themselves?](https://arxiv.org/html/2504.03846v3). (Judge-bias mechanics are out of scope here. This is cited only for the circularity of AI-written calibration data.)
- **Practitioner synthetic-data method.** Husain & Shankar:
  - Define *dimensions* first (persona, scenario, feature and so on) and generate combinations ("tuples"), then turn them into natural-language inputs.
  - Naive "give me test queries" prompting yields generic, repetitive output.
  - Synthetic data cannot tell you how *common* a failure is in production.
  — [AI Evals FAQ: synthetic data](https://hamel.dev/blog/posts/evals-faq/what-is-the-best-approach-for-generating-synthetic-data.html) (search summary)
- **Balanced cases.** "Test both the cases where a behavior *should* occur and where it *shouldn't*. One-sided evals create one-sided optimization." — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

### Inferences
- **Golden set.** Intent detection is the task type where synthetic benchmarks held up best (Maheshwari et al.), so a synthetic intent set is defensible as a *starting point*. Its main risks:
  - It is cleaner, longer and more explicit than real customer email. Real email has typos, multiple intents in one message, missing order numbers, forwarded threads, angry tone and non-English text.
  - That "easier-than-real" distribution inflates absolute accuracy and hides failure modes.
- **"ai-unreviewed" calibration drafts.** The 24 drafts are a circularity risk on three counts:
  - (i) The AI chose what a "fail" looks like, so the failures may be the kinds that AI judges detect easily: obvious, stylized defects rather than subtle real ones.
  - (ii) If the judge is from the same family, it may recognize and favor that family's prose (Panickssery).
  - (iii) The labels have no independent human check.
  - Judge TPR/TNR measured on these items is plausibly optimistic. Report calibration metrics separately for the human-labeled 30 and the AI-labeled 24. Do not let the 24 count toward a gate threshold until a human reviews them blind, labeling before seeing the AI's label.
- **Relative vs absolute.** The finding that bias matters less for relative comparisons (Rahmani et al.) favors this project's paired candidate-vs-baseline design. The caveat: if the candidate is a different model family than the baseline, generator-family bias can masquerade as a relative difference too.
- **Review process.** Synthesized from sources:
  - Generate from explicit dimension tuples, and use more than one generator family.
  - A human labels blind first, then compares with the AI label and adjudicates disagreements.
  - Tag provenance per item (human-written, AI-written, AI-labeled, reviewed-by, date).
  - Periodically replace synthetic items with real or realistic ones from observed failures.

### Gaps
- No quantitative study found on how much *easier* LLM-generated customer-support emails are than real ones.
- No source found that measures how much judge-calibration metrics inflate when the calibration items are AI-generated rather than human-written.
- The MT self-bias paper's numbers could not be confirmed.

## Q4. Distribution shift and staleness (offline vs production; building sets from failures; refresh cadence)

### Takeaway
Offline sets drift away from real traffic. Even a faithful recreation of a test set (ImageNet v2) costs 11–14 points from slight shifts in difficulty. The consensus among practitioners is to build and grow eval sets from observed failures through error analysis, and to treat synthetic data as a bootstrap. No source gives a fixed refresh cadence; guidance is event-driven: refresh on significant changes and when failures appear in production or the support queue.

### Cited Findings
- **Sensitivity to small shifts.** Recreating ImageNet with the same process caused 11–14% accuracy drops, attributed to slightly harder images. Benchmark scores are sensitive to small distribution shifts even when the construction process is copied. — [Recht et al. 2019](https://arxiv.org/abs/1902.10811)
- **Sourcing from real failures.** "20-50 simple tasks drawn from real failures is a great start." "Begin with the manual checks you run during development." If in production, "look at your bug tracker and support queue." "Converting user-reported failures into test cases ensures your suite reflects actual usage"; prioritize by user impact. "Evals get harder to build the longer you wait." — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **Graduation.** Capability evals with high pass rates can "graduate" into a regression suite, run continuously to catch drift. Regression evals "should have a nearly 100% pass rate." — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **Error analysis.** Husain & Shankar call error analysis the most important eval activity. Build a dataset of representative traces (synthetic if none exist), open-code them, and build a failure taxonomy from the notes. Review 20–50 outputs (about 30 minutes) whenever you make significant changes. — [AI Evals FAQ: error analysis](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html); [AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) (search summaries)
- **Prevalence.** Synthetic data cannot show how common a failure is in production, so prevalence estimates need real traffic. — [AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/what-is-the-best-approach-for-generating-synthetic-data.html) (search summary)
- **Criteria evolve.** Criteria change as people see outputs (criteria drift), so a set's labels can go stale even when the inputs do not. — [Shankar et al., UIST 2024](https://people.eecs.berkeley.edu/~bjoern/papers/shankar-validators-uist2024.pdf)

### Inferences
- With no production traffic yet, the 60 synthetic emails are a *bootstrap* set. The gate's verdicts are only as valid as the match between those emails and the real inbox. Once real emails exist, even a small sample (20–50) of real, de-identified emails labeled by the owner gives a check. If accuracy on the real sample falls well short of the golden-set number, the golden set is stale or too easy.
- **Event-driven refresh triggers:**
  - (a) a new failure category appears in error analysis;
  - (b) a new intent, product or policy is introduced;
  - (c) the gate passes but users report a regression;
  - (d) a slice reaches 100% for both systems.
- Keep "date added" and "source" (synthetic / real-failure / user-reported) per item, so the share of real-derived items can be tracked over time.

### Gaps
- No source found that gives an empirically grounded refresh cadence (for example, monthly) for LLM application eval sets.
- Could not read Eugene Yan's posts on eval data refresh; not covered.

## Q5. Construct validity and coverage (does it measure what matters; slices; rare costly cases)

### Takeaway
Benchmark scores are often read as measuring something broader than the items support: the "everything museum" problem. A 2025 review of 445 LLM benchmarks found widespread construct-validity weaknesses in phenomenon definition, task choice and scoring. For a small gate, construct validity means: state what "good" means for this support bot, make sure each intent and each costly failure mode has enough items to be seen at all, and report per-slice results instead of one pooled number.

### Cited Findings
- **The general-benchmark myth.** A few influential benchmarks are treated as "general" measures of progress. Benchmarks are specific, finite and contextual, like Grover's "Everything in the Whole Wide World Museum", so they cannot support claims of general capability. This is a construct-validity failure. — [Raji, Bender, Paullada, Denton, Hanna, "AI and the Everything in the Whole Wide World Benchmark", NeurIPS 2021 D&B](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/084b6fbb10729ed4da8c3d3f5a3ae7c9-Paper-round2.pdf)
- **Review of 445 LLM benchmarks.** 29 expert reviewers examined 445 LLM benchmarks from leading NLP and ML venues. They found patterns in the measured phenomena, tasks and scoring metrics that undermine validity claims. The paper offers eight recommendations and an operational checklist, with a codebook covering face, content, ecological, predictive, convergent and discriminant validity. — [Bean et al., "Measuring what Matters: Construct Validity in LLM Benchmarks", NeurIPS 2025 D&B](https://arxiv.org/abs/2511.04703); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1967e0fc3aa6cbbace562f5cb8e3954e-Abstract-Datasets_and_Benchmarks_Track.html). The text of the eight recommendations was not retrieved (full text unavailable).
- **Coverage.** "Test both the cases where a behavior should occur and where it shouldn't". "One-sided evals create one-sided optimization." — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **Dimension-based generation.** Dimension-based synthetic generation (personas × scenarios × features) is the practitioner method for systematic coverage. — [AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/what-is-the-best-approach-for-generating-synthetic-data.html) (search summary)
- **Subsets can be much worse than the whole.** MMLU's overall error rate is 6.49% while Virology's is 57%. Pooled numbers hide bad slices. — [Gema et al. 2025](https://aclanthology.org/2025.naacl-long.262)

### Inferences
- **Arithmetic for n=60 with 5 intents.** If balanced, that is about 12 per intent. One item is about 8 percentage points of a slice and 1.67 points overall. An intent with only 3–5 items cannot show a regression on that intent with any confidence. (Formal power calculations are another researcher's scope.)
- **Practical minimums.** Set a floor per intent, plus a floor per *costly* behavior. Examples for this domain:
  - a refund promised that policy doesn't allow;
  - a wrong order number echoed back;
  - a reprint promised for an out-of-policy case;
  - escalation needed (angry customer, legal threat, chargeback);
  - multi-intent emails;
  - a missing order number;
  - a non-English email.
  
  Rare but costly items deserve over-representation relative to traffic, reported as their own slice, possibly as hard "must-pass" cases rather than averaged in.
- **Construct question for this gate.** Does "intent label + order number extracted + judged draft passes" match what the business cares about: a correct, safe, policy-compliant reply that resolves the ticket? If the judge's pass criteria don't encode policy compliance, the set can't measure it however many items it holds.
- **"other" intent.** A catch-all class is heterogeneous by design. Its items should be deliberately varied (spam, vendor email, a thank-you note, an out-of-scope question), or the class will measure one narrow thing.

### Gaps
- Could not retrieve Bean et al.'s eight recommendations or checklist items verbatim.
- No source found that gives evidence-based per-slice minimum counts for LLM app eval sets. Minimum counts are a statistical-power question (out of scope here).

## Q6. Contamination and leakage

### Takeaway
Public-benchmark contamination is real and measurable: up to 13 points on GSM8K for some model families. It is mostly a concern for public sets. For a private, synthetic golden set, the larger risks are *internal* leakage:
- golden-set emails or close paraphrases ending up as few-shot examples in prompts;
- prompt instructions written to match specific test cases;
- calibration items overlapping the golden set;
- the same author writing the prompt and the test.

### Cited Findings
- **GSM8K contamination.** The gap between GSM8K and freshly written GSM1k (up to 13%) correlates positively with a model's probability of generating GSM8K examples, which is evidence of partial memorization. Many of the most overfit models can still reason on new problems. — [Zhang et al., NeurIPS 2024](https://arxiv.org/abs/2405.00332)
- **Remedy: keep the test set private.** GSM1k's authors withheld it from public release to prevent future contamination. — [Zhang et al. 2024](https://arxiv.org/abs/2405.00332)
- **Synthetic data for leakage-sensitive evals.** GSM1k was deliberately written by human annotators *without LLM assistance*, partly to avoid LLM-generated text resembling training data. — [Zhang et al. 2024 (search summary)](https://arxiv.org/abs/2405.00332)

### Inferences
- **Checks for this project:**
  - (a) Diff few-shot examples, prompt templates and system prompts against golden-set emails for exact and near-duplicate text (n-gram overlap or embedding similarity).
  - (b) Make sure judge-calibration drafts don't reuse golden-set emails in a way that lets prompt tuning on one leak into the other. Calibration is drawn from the same emails (one pass/fail pair per email), so it is not independent of the golden set. That is acceptable for measuring the judge, but call it out.
  - (c) Keep a sealed holdout the prompt author never reads.
  - (d) If an LLM wrote any golden emails, the same family as the system may find them "in-distribution" and easier (see Q3).
- LLM providers' pretraining cannot have seen a private synthetic set. So *training* contamination is negligible unless the set or its source templates were posted publicly. Do not commit the sealed holdout to a public repo.

### Gaps
- No 2024–2025 contamination survey was opened this session, so survey-level statistics (share of benchmarks contaminated, detection-method accuracy) are not included.
- No source found that quantifies few-shot-example and test-case overlap effects in application eval sets.

## Q7. Saturation and ceiling effects

### Takeaway
When a set is near 100%, it stops discriminating. Remaining "failures" are disproportionately label errors (more than half, per Platinum benchmarks), and progress looks like it stalls. A gate on a near-saturated set mostly measures label noise and flakiness. The remedy is to split the suites: a near-100% *regression* suite with every failure inspected, and a *capability* suite with headroom, fed with harder cases. Also fix or drop wrong-label items, because at the ceiling they dominate.

### Cited Findings
- **Definition and slowdown.** "Eval saturation occurs when an agent passes all of the solvable tasks, leaving no room for improvement." "As evals approach saturation, progress will also slow, as only the most difficult tasks remain." Example: SWE-bench Verified went from 30% to over 80% within a year. — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- **Regression vs capability suites.** Capability evals "should start at a low pass rate". Regression evals "should have a nearly 100% pass rate". The post gives no numeric saturation threshold. A secondary summary states 90–95% as the saturation zone: this figure is NOT in Anthropic's text. — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents); [Stanford CS329Z slides (secondary)](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf)
- **Platinum benchmarks.** Saturated benchmarks are usually "retired" while performance is still imperfect. "Platinum" versions, with label errors removed, stay useful for measuring *reliability*: on most benchmarks studied, more than half of remaining model failures came from label noise. After cleaning, frontier models still made genuine errors on simple tasks. — [Vendrow et al. 2025](https://arxiv.org/abs/2502.03461)
- **Ranking reversals after cleaning.** Cleaning near-saturated sets can reorder models (DeepSeek-R1 went from third-lowest to among the top on GSM8K). — [Stanford AI Lab blog](https://ai.stanford.edu/blog/fantastic-bugs)
- **Failure rates that look too high.** A 0% pass@100 usually means a broken task, not an incapable system. — [Anthropic, "Demystifying evals"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

### Inferences
- If baseline and candidate both score about 55–60 out of 60 on intent, the handful of disagreeing items decides the gate. Under the Platinum finding, a large share of those are likely label problems or ambiguous items. Every gate failure on a near-saturated set should trigger a label check of the disagreeing items before anyone concludes a regression.
- **Per-class ceiling.** A class with about 5 items at 100% for both systems contributes zero discriminating signal. It only guards against catastrophic regression. Track "items where baseline and candidate disagree" as the effective sample size of the gate.
- **When both systems pass everything:**
  - promote the set to a regression suite (must stay at 100%);
  - start a separate harder capability set built from error analysis: multi-intent, noisy, adversarial and policy-edge emails.

### Gaps
- No source found that gives empirical thresholds for "saturated" in small application eval sets. The 90–95% figure is secondary and unverified.
