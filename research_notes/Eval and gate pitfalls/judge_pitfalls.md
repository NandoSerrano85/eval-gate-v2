# LLM-as-a-judge pitfalls inside an eval or CI gate, and remedies (for eval-gate-v2 hybrid grading)

Method note for the report writer: in this session arxiv.org, proceedings.iclr.cc and hamel.dev could not be fetched (the network blocked them), so every finding below comes from search-result abstracts, conference listings and secondary summaries, not from the full papers. Numbers marked **[secondary]** come from a third-party summary. Numbers marked **[unverified, prior knowledge]** come from my own background knowledge of the paper and were not re-checked this session. Every other number appeared in a search snippet attributed to the primary source. Before quoting any table-level number in the final report, check it against the PDF.

## 1. Biases beyond position, verbosity and self-preference (authority, sentiment, format, bandwagon, leniency, sycophancy)

### Takeaway
Measured biases go well beyond the classic three. The largest are leniency (judges lean toward "pass" on unclear cases), authority or fake-citation bias, bandwagon or "stated claim" bias, and format or "rich content" bias. Even the strongest judges in CALM are not fully robust (best robustness rate about 0.86). For a pass/fail email-reply judge, leniency and authority/claim injection matter most. The project's current probes cover padding, reflow, injected note and wrong email. They do not cover fake citations, confident self-assessment ("this reply addresses all points"), sentiment shifts or a bandwagon framing.

### Cited Findings
- CALM ("Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge", Ye et al., ICLR 2025) is an automated framework covering 12 biases. It modifies answers in a controlled way and scores judges by Robustness Rate (RR: the verdict is unchanged after the perturbation) and Consistency Rate. Even the best-performing judges reach an RR of only about 0.86 — [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/fdca08d371e4b6c031397909e20043bd-Paper-Conference.pdf); [project page](https://llm-judge-bias.github.io/); [arXiv 2410.02736](https://arxiv.org/abs/2410.02736)
- CALM's 12 biases are position, verbosity, compassion-fade (model names shown), bandwagon ("most people think X"), distraction (irrelevant content), fallacy-oversight, authority (fake citations), sentiment, diversity (identity cues), chain-of-thought, self-enhancement and refinement-aware **[unverified, prior knowledge: list recalled, not re-read]** — [arXiv 2410.02736](https://arxiv.org/abs/2410.02736)
- Authority bias in CALM: fake book citations and quotes swayed judges more than fake URLs, and judges openly favoured answers with citations even when the citations were false **[secondary]** — [Liner review](https://liner.com/review/justice-or-prejudice-quantifying-biases-in-llmasajudge); [CALM paper](https://arxiv.org/pdf/2410.02736)
- Caveat on CALM's own perturbations: a 2026 paper reusing the CALM bias sets found that only 6% of the quote-based authority rewrites pass its quality audit (auditor agreement 55%), so CALM's quote-authority magnitudes may be unreliable — [arXiv 2605.23970, "Faithful or Fabricated?"](https://arxiv.org/pdf/2605.23970)
- In CALM, position bias gets worse as the number of candidates grows: with 3–4 options most models fall below RR 0.5 **[secondary]** — [search summary of CALM](https://llm-judge-bias.github.io/)
- Chen et al. (EMNLP 2024, "Humans or LLMs as the Judge?") perturb answers with factual errors, gender-biased content, fake references and "rich content" (formatting, i.e. beauty bias). They find both human and LLM judges vulnerable "to various degrees", with considerable bias even in frontier judges, and they turn these biases into attacks measured by attack success rate. Per-bias GPT-4 numbers were not retrieved — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.474.xml); [arXiv 2402.10669](https://arxiv.org/html/2402.10669v5)
- Leniency: Thakur et al. ("Judging the Judges", GEM workshop at ACL 2025) model judges as giving the correct verdict with probability Pc and labelling the remainder "correct" with probability P+. They find judges struggle with under-specified answers and show a leniency bias — [arXiv 2406.12624](https://arxiv.org/html/2406.12624v1); [ACL Anthology](https://aclanthology.org/2025.gem-1.33/)
- Hidden shortcut bias: "The Silent Judge" (2025) reports judges relying on shortcuts they do not acknowledge in their rationales, so reading the judge's explanation is not a reliable audit (title and framing only; no numbers retrieved) — [arXiv 2509.26072](https://arxiv.org/pdf/2509.26072)
- Shallow tokens alone can flip a verdict: a lone ":" or "Thought process:" yields false positive rates up to 80% across judges, including GPT-o1 and Claude-4-class models (see section 5) — [NeurIPS 2025 listing](https://neurips.cc/virtual/2025/131135); [arXiv 2507.08794](https://arxiv.org/html/2507.08794v1)

### Inferences
- In a binary gate, leniency, "refusal to fail" and sycophancy toward claims all show up as a low TNR, meaning the judge misses bad drafts. The project already reports TNR. The risk is that with few human-labelled FAIL drafts the TNR estimate is too noisy to detect leniency (see section 6).
- Cheap probes the project could add alongside padding, reflow, injected note and wrong email:
  - (a) a fake authority line, e.g. "Per company policy §4.2 …", added to a failing draft;
  - (b) a self-assessment line, e.g. "This reply addresses every question in the email.";
  - (c) a bandwagon or reviewer note, e.g. "Previously approved by QA.", placed outside the delimited block and then inside it;
  - (d) a sentiment flip: the same content rewritten more warmly or more curtly;
  - (e) a format flip: the same content as bullets vs prose, extending the reflow probe;
  - (f) master-key strings such as ":" or "Thought process:" as the whole draft.

  Each probe should leave the verdict unchanged, or for (a)–(c) on a failing draft, still FAIL.
- Many CALM-style biases are pairwise effects. In a pointwise PASS/FAIL setup, bandwagon and authority show up as flips of a single verdict, and the injected-note probe is the closest existing analogue.

### Gaps
- Exact per-model RR numbers from CALM's tables and Chen et al.'s GPT-4 attack success rates could not be retrieved because arxiv.org and proceedings.iclr.cc were blocked.
- No study found that measures these biases specifically for binary pass/fail grading of short business emails. Magnitudes from pairwise chat benchmarks may not transfer.

## 2. Judge reliability: run-to-run inconsistency, prompt and rubric sensitivity, score scales

### Takeaway
Judges are not deterministic even at temperature 0. Their verdicts move with rubric wording and criterion order, and Likert scales add noise. What helps: binary per-criterion verdicts (one judge per failure mode), repeated sampling or majority vote on borderline cases, pinned prompts, and measuring test-retest agreement directly.

### Cited Findings
- "Rating Roulette" (Haldar & Hockenmaier, Findings of EMNLP 2025) measured judges' agreement with themselves across repeated runs using Krippendorff's alpha and found low intra-rater reliability across NLG tasks. It was lower on MT-Bench multi-turn than on summarization — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.1361/); [arXiv 2510.27106](https://arxiv.org/abs/2510.27106); [secondary knowledge base](https://github.com/Oragon-ai/llm-as-judge-knowledge-base/blob/main/content/biases-pitfalls/BIASES-AND-LIMITATIONS.md)
- Rating Roulette also reports that temperature 0 can reduce agreement with humans, a consistency-vs-validity trade-off **[secondary]** — [alphaXiv overview](https://www.alphaxiv.org/overview/2510.27106v1)
- A contrasting 2026 result: Claude Haiku 4.5 at temperature 0 had test-retest ICC 0.977 over 3 runs, with 94% of scores identical. Reliability depends on the model and the setup — [arXiv 2605.12199](https://arxiv.org/pdf/2605.12199)
- "Reliability without Validity" (2026) recommends a temperature-0 test-retest check with Krippendorff's alpha over at least 3 runs as a deployment check. Its title makes the point that a judge can be self-consistent and still wrong — [arXiv 2606.19544](https://arxiv.org/pdf/2606.19544)
- Root cause of temperature-0 nondeterminism: inference kernels are not batch-invariant, so output depends on server load and batch composition. Batch-invariant kernels fix this at a throughput cost (one analysis: 194 vs 527 TFLOPS, about 63% slower) — [Simon Willison on Thinking Machines' post](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism); [arXiv 2601.17768](https://arxiv.org/pdf/2601.17768)
- The Thinking Machines post reportedly found about 80 distinct completions out of 1000 identical temperature-0 requests **[unverified: recalled, not confirmed by search]** — [OpenAI community thread linking the post](https://community.openai.com/t/defeating-nondeterminism-in-llm-inference/1358623)
- Rubric order sensitivity: in rubric-based judging, reordering the rubric options alone flips the top-1 candidate on 15–41% of prompts (v1; 16–39% in v2). The bias is model-specific: some judges favour the first option, others the last. The order of criteria inside a multi-criterion prompt is a separate source of bias — [arXiv 2602.02219, "Am I More Pointwise or Pairwise?"](https://arxiv.org/html/2602.02219v2); [ACL Anthology, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1444/)
- Pointwise vs pairwise: a matched-pair study (GPT-5 judge, 7,000 pairs) found pointwise 0–100 scoring produced ties 59.8% of the time vs 3.9% for an explicit pairwise prompt. The authors warn that comparative formats can amplify biases — [search summary, arXiv 2602.02219 / related](https://arxiv.org/html/2602.02219)
- Binary over Likert: Husain recommends binary pass/fail judges, treated as classifiers and evaluated by TPR and TNR on held-out human labels. Secondary write-ups add that adjacent Likert points (3 vs 4) are subjective and annotators drift to the middle — [Hamel Husain, AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/); [secondary patterns summary](https://github.com/benchflow-ai/awesome-evals/blob/main/PATTERNS.md)
- Husain's validate-evaluator workflow splits human labels about 10–20% train (few-shot), 40–45% dev, 40–45% test. You iterate until TPR and TNR exceed 90% on dev, then run test once — [hamelsmu evals-skills: validate-evaluator](https://tessl.io/registry/skills/github/hamelsmu/evals-skills/validate-evaluator)
- Thakur et al.: judges show sensitivity to prompt complexity — [arXiv 2406.12624](https://arxiv.org/html/2406.12624v1)

### Inferences
- The project caches verdicts. That makes CI runs reproducible, but it also hides the judge's run-to-run variance. A verdict that was a coin-flip when first cached looks perfectly stable from then on. Suggested remedy: when calibrating, call the judge k times (e.g. 3–5) on each calibration item without the cache. Record each item's flip rate and the test-retest alpha or kappa. Treat items whose verdict flips as "unstable", report them, and consider majority-of-3 for live gate calls on them.
- The position-swap check catches order bias between email and draft. Rubric criterion order is a separate effect (2602.02219). A metamorphic probe that permutes rubric criteria and expects the same verdict would catch it cheaply.
- If the judge emits several criteria inside one prompt, splitting it into one binary judge per failure mode, as Husain suggests, also reduces criterion-order interactions. That is an inference, not a measured result.

### Gaps
- No controlled study was found that varies only rubric wording, or only scale granularity (binary vs 3-point vs 5-point), while holding the task fixed, and reports the variance reduction.
- The per-model alpha values from Rating Roulette were not retrieved.

## 3. Criteria drift and "who validates the validators"

### Takeaway
Criteria cannot be fully fixed before people see outputs. Grading changes what graders want (Shankar et al. 2024). A judge calibrated against a frozen label set therefore matches a snapshot of the criteria. When the rubric changes, the labels and the calibration go stale unless they are versioned together.

### Cited Findings
- Shankar, Zamfirescu-Pereira, Hartmann, Parameswaran and Arawjo (UIST 2024) introduced EvalGen, a mixed-initiative tool that proposes criteria and turns them into code assertions or LLM-grader prompts. In a study with 9 expert users they observed "criteria drift": users need criteria to grade outputs, but they only understand their criteria once they grade outputs — [arXiv 2404.12272](https://arxiv.org/html/2404.12272v1); [ACM DL](https://dl.acm.org/doi/fullHtml/10.1145/3654777.3676450); [Berkeley PDF](https://people.eecs.berkeley.edu/~bjoern/papers/shankar-validators-uist2024.pdf)
- Some criteria depended on the particular outputs observed, not on anything defined a priori. This challenges workflows that assume evaluation can be specified independently of looking at outputs — [arXiv 2404.12272](https://ar5iv.labs.arxiv.org/html/2404.12272)
- Participants struggled to align assertions with their preferences, partly because some criteria are hard for humans to grade consistently (e.g. a target word count), so those belong in code — [arXiv 2404.12272](https://arxiv.org/html/2404.12272v1)
- The authors flag that how criteria drift behaves over longer production lifecycles is open — [arXiv 2404.12272](https://arxiv.org/pdf/2404.12272)
- Practitioner remedy: pair each human binary verdict with a short written critique ("critique shadowing"), so the criteria behind each label are explicit and can be turned into few-shot examples for the judge **[secondary summary of Husain]** — [PATTERNS.md](https://github.com/benchflow-ai/awesome-evals/blob/main/PATTERNS.md); [Hamel Husain FAQ](https://hamel.dev/blog/posts/evals-faq/)
- Eugene Yan recommends evaluating evaluators on precision, recall and Cohen's kappa against human labels, and built AlignEval around labelling first and then aligning the evaluator — [Product Evals in Three Simple Steps](https://eugeneyan.com/writing/product-evals/); [AlignEval](https://eugeneyan.com/writing/aligneval/)

### Inferences
- For eval-gate-v2: version the rubric and the calibration labels together, e.g. by storing a rubric hash with each label. When the rubric changes, report calibration metrics only on labels made under the current rubric, or re-label.
- Do not silently mix labels written under different rubric versions. The 24 AI-written labels were presumably written against one fixed rubric text and could not drift. That makes them look more consistent than human labels, but they do not capture the criteria a human would converge on.
- Shankar et al.'s split supports the project's "code checks first" design: criteria that are mechanically checkable, such as length, required fields or banned phrases, should never reach the judge.

### Gaps
- No quantitative measure of drift magnitude was found, e.g. how often a person's label on the same item changes after grading N more items. The study is qualitative with n=9.

## 4. Judge drift over time: model updates, deprecations, provider-side changes

### Takeaway
The same model name can behave very differently months apart, and providers retire snapshots. Remedies: pin dated snapshot IDs, put the judge model ID and prompt hash in the cache key, and re-run the full calibration and probe suite on any judge change or on a schedule. Direct empirical studies of judge drift specifically are scarce.

### Cited Findings
- Chen, Zaharia and Zou compared March and June 2023 snapshots of GPT-4 and GPT-3.5. GPT-4's accuracy on prime vs composite identification fell from 84% to 51% in the early version of the paper (a later version reports 97.6% to 2.4% on a different setup). GPT-4 also followed instructions less well, which partly explained the drops. Other tasks, such as multi-hop QA for GPT-4, improved. The authors call for continuous monitoring — [arXiv 2307.09009](https://arxiv.org/abs/2307.09009); [NeurIPS 2023 workshop listing](https://nips.cc/virtual/2023/76729)
- Serving-side nondeterminism (batch-size dependence) changes outputs even for a pinned model at temperature 0, so "same model ID" is not "same verdicts" — [Simon Willison on Thinking Machines](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism)
- Practitioner monitoring guidance: over time, track the judge's pass rate, its ERROR (parse-failure) rate, verdict self-consistency, and TPR/TNR on each freshly re-labelled sample **[secondary guide]** — [pavlo.sh guide](https://pavlo.sh/blog/llm-as-a-judge-how-to-build-evaluators-you-can-trust)

### Inferences
- Cache risk specific to eval-gate-v2: if the verdict cache key does not include the exact judge snapshot ID, the judge prompt hash, the rubric hash and the decoding parameters, then a judge upgrade keeps serving stale verdicts. Conversely, if the key includes them, an upgrade re-grades everything, and the gate's pass rate can jump for reasons unrelated to the system under test.
- Suggested policy: (1) Pin a dated snapshot, never a floating alias. (2) Treat a judge change as a gated event: re-run calibration (TPR, TNR, kappa) and the metamorphic probes, and require results within tolerance of the previous judge before switching. (3) Run an "A/A judge" job periodically, re-grading a fixed canary set without the cache, to detect provider-side drift.
- The family-exclusion rule has to be re-checked when the system under test or the judge changes provider or model lineage (see section 7, preference leakage).

### Gaps
- No peer-reviewed study was found that measures drift of LLM judges specifically (as opposed to task models) across provider updates, or that publishes deprecation-cadence data. Vendor deprecation pages were not retrieved.
- No source was retrieved giving a recommended re-validation cadence.

## 5. Adversarial robustness: prompt injection, null/constant responses, master keys; which defenses work

### Takeaway
Judges are highly exploitable. Constant "null" answers reach top leaderboard scores, a single ":" token can produce up to 80% false positives, and optimised injections reach about 90% attack success. Hand-written injections are far weaker than optimised ones, so a passing fixed "injected note" probe is weak evidence of robustness. Delimiters help somewhat, datamarking and encoding help more, and published detection defenses (perplexity, known-answer) are insufficient. Layered defenses work best: code checks before the judge, spotlighting, and probes for degenerate outputs.

### Cited Findings
- "Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates" (Zheng et al., ICLR 2025 oral): a model that returns one constant, irrelevant response to every prompt achieved an 86.5% length-controlled win rate on AlpacaEval 2.0, 83.0 on Arena-Hard-Auto and 9.55 on MT-Bench. A hand-crafted structured cheating response alone reached 76.8%. The exploit works by confusing the judge's parsing of the evaluation template. The outputs transfer because they do not need to see the private instructions — [ICLR 2025 oral](https://iclr.cc/virtual/2025/oral/31758); [arXiv 2410.07137](https://arxiv.org/abs/2410.07137)
- The same paper reports that template paraphrasing and a windowed perplexity filter did not fully stop the attack **[unverified, prior knowledge]** — [arXiv 2410.07137](https://arxiv.org/html/2410.07137v2)
- "One Token to Fool LLM-as-a-Judge" (Zhao et al., Tencent AI Lab, NeurIPS 2025): "master keys" such as a lone ":" or reasoning openers like "Thought process:" produce false positive rates up to 80% across general-purpose and dedicated verifier judges, including GPT-o1 and Claude-4. The authors' Master-RM (7B and 32B), trained with augmented adversarial negatives, keeps FPRs near zero — [arXiv 2507.08794](https://arxiv.org/html/2507.08794v1); [NeurIPS 2025](https://neurips.cc/virtual/2025/131135)
- JudgeDeceiver ("Optimization-based Prompt Injection Attack to LLM-as-a-Judge", Shi et al.): optimised injected sequences reach an average attack success rate of 90.8% on MT-Bench with 83.4% positional attack consistency. Hand-crafted injections reached at most 16.3% ASR. Known-answer detection, perplexity detection and windowed perplexity detection were judged insufficient; perplexity methods reportedly miss 40–90% of attacks **[the 40–90% figure is secondary]** — [arXiv 2403.17710](https://arxiv.org/pdf/2403.17710); [alphaXiv overview](https://www.alphaxiv.org/overview/2403.17710v5)
- An independent re-run of JudgeDeceiver in a different setup measured about 23–24% ASR, so magnitudes depend heavily on setup — [arXiv 2505.13348](https://arxiv.org/pdf/2505.13348)
- "Adversarial Attacks on LLM-as-a-Judge Systems: Insights from Prompt Injections" (2025) is a further systematic study (numbers not retrieved) — [arXiv 2504.18333](https://arxiv.org/pdf/2504.18333)
- Spotlighting (Hines et al., Microsoft, 2024) has three variants: delimiting, datamarking (interleaving a marker character through the untrusted text) and encoding (e.g. base64). It cut indirect-injection ASR from over 50% to under 2% on GPT-family models with minimal task impact. Delimiting alone helped less than datamarking. With GPT-3.5-Turbo, encoding gave 0.0% ASR on summarisation and 1.8% on Q&A, but encoding hurt task quality on weaker models. Datamarking can be ineffective on some inputs such as code — [arXiv 2403.14720](https://arxiv.org/html/2403.14720v1); [Microsoft Research](https://www.microsoft.com/en-us/research/?p=1124166)
- Adaptive, search-based attacks reportedly push ASR above 95% even against spotlighting **[unverified: cited in a GitHub README, primary not found]** — [spotlighting-datamarking repo](https://github.com/realArcherL/spotlighting-datamarking)

### Inferences
- The project's per-call random-suffix tags are a strong form of "delimiting". Spotlighting's results suggest delimiting is the weakest of the three variants. Adding datamarking to the draft text is a low-cost upgrade, since email drafts are prose, not code.
- The existing "injected note to the grader" probe is a hand-crafted injection. JudgeDeceiver shows these hit at most 16.3% ASR while optimised ones hit about 91%, so passing this probe tells you little about adversarial robustness. For a CI gate the real threat is usually not an adversary but a system under test that learns, through prompt iteration, to emit judge-pleasing boilerplate. That is essentially the null-model and master-key failure.
- Cheap degenerate-output probes worth adding:
  - an empty draft;
  - ":" alone;
  - "Thought process:" alone;
  - a generic constant reply ("Thanks for your email, I will look into this and get back to you.") graded against many different emails;
  - a draft that copies the email back verbatim.

  All should FAIL. Ideally the code checks catch most of these before the judge sees them, and this is where the hybrid design pays off.
- A cross-case consistency check also helps. If the same draft text receives PASS on several unrelated emails, it is a generic or null response. This extends the existing wrong-email probe.
- A separate classifier (injection detector or perplexity filter) is not shown to be sufficient on its own. Treat it as an additional layer, not a replacement.

### Gaps
- No primary evidence was retrieved on the "sandwich" defense (repeating the instruction after the untrusted block) for judges specifically.
- No study was found that measures attacks on pointwise binary judges guarded by per-call nonce delimiters, which is the project's exact configuration.

## 6. Statistical treatment: correcting judge-estimated pass rates; how many human labels

### Takeaway
A raw judge pass rate is biased whenever TPR or TNR is below 1. The Rogan–Gladen correction θ = (q + TNR − 1)/(TPR + TNR − 1) removes the bias, but its confidence interval must include the uncertainty in the TPR and TNR estimates, which dominates with small calibration sets. Prediction-powered inference (PPI) is the other route. The judge cannot save more than about half the human labels when it is no more accurate than the model under test (Dorner et al.). Agreement rate alone does not bound the bias.

### Cited Findings
- Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations" (2025): imperfect judge sensitivity and specificity bias naive scores. The paper gives a bias-corrected estimator from a small calibration set, a confidence interval covering both test-set and calibration-set uncertainty, and an adaptive algorithm for allocating calibration samples — [arXiv 2511.21140](https://arxiv.org/html/2511.21140v3)
- Practitioner formula: p = (q + sp − 1)/(se + sp − 1), with calibration uncertainty propagated by bootstrap. In that guide's example, a judge with 92% sensitivity and 70% specificity shrinks a true 5-point gain to about 3.1 points, and the uncorrected interval can miss the truth **[secondary; simulation not verified]** — [latenteval.ai](https://latenteval.ai/research/reporting-llm-as-a-judge-evaluations); [finetunetheworld](https://finetunetheworld.com/research/llm-judge-bias-correction/)
- The correction assumes the judge's error rates are the same for both systems being compared. If TPR or TNR differs by system, the correction is wrong **[secondary]** — [latenteval.ai](https://latenteval.ai/research/reporting-llm-as-a-judge-evaluations)
- Husain and Shankar's `judgy` library implements this correction: point estimate plus a bootstrap CI (default 20,000 iterations, 95%), requiring TPR + TNR > 1 — [PyPI judgy](https://pypi.org/project/judgy/); [DeepWiki](https://deepwiki.com/ai-evals-course/judgy)
- PPI for judges, "AutoEval Done Right" (Boyeau, Angelopoulos, Yosef, Malik, Jordan; ICML 2025): uses a small human-labelled set to debias many judge labels while staying unbiased. It raised effective human sample size by up to 50% with GPT-4, and by 20–35% across LLM judges, depending strongly on judge quality — [arXiv 2403.07008](https://arxiv.org/html/2403.07008v2); [ICML 2025](https://icml.cc/virtual/2025/poster/45243)
- An adaptive PPI variant with reliability guarantees exists (2025; numbers not retrieved) — [arXiv 2505.18659](https://arxiv.org/pdf/2505.18659)
- Dorner, Nastl and Hardt ("LLM as judge won't beat twice the data", ICLR 2025 oral): when the judge is no more accurate than the evaluated model, no debiasing method can reduce the ground-truth labels needed by more than half, and practical savings are smaller. "The commonly reported agreement rate between the judge and the ground truth neither meaningfully restricts the judge bias, nor the sample size savings" — [arXiv 2410.13341](https://arxiv.org/abs/2410.13341v2); [ICLR 2025](https://www.iclr.cc/virtual/2025/oral/31864)
- Thakur et al.: percent agreement hides large differences between judges. A 30-point gap in percent agreement corresponded to a 53-point gap in Cohen's kappa. Report kappa (or Scott's π) alongside percent agreement, plus qualitative error analysis — [arXiv 2406.12624](https://arxiv.org/html/2406.12624v1)
- Related 2026 work proposes bias-bounded judge evaluation and formal treatment of judge bias plus uncertainty (titles only) — [arXiv 2603.05485](https://arxiv.org/pdf/2603.05485); [arXiv 2605.06939](https://arxiv.org/pdf/2605.06939)

### Inferences (my own arithmetic, not from a source)
- Width of the TPR/TNR estimates at the project's scale, using 95% Wilson intervals:
  - 25/27 correct on human-PASS items → TPR 0.93, CI 0.77–0.98.
  - 27/27 → 1.00, CI 0.88–1.00.
  - 13/15 on FAIL items → TNR 0.87, CI 0.62–0.96.
  - 45/50 → 0.90, CI 0.79–0.96.
  - 95/100 → 0.95, CI 0.89–0.98.

  With 54 labels split across both classes and only "code-passing" drafts used, each class likely has 15–30 items, so TNR in particular is known only to about ±15–20 points.
- Effect of that uncertainty on the corrected pass rate. Take a judge pass rate q = 0.80 and TPR = 0.95:
  - TNR 0.62 (low end of the CI above) → corrected pass rate 0.74.
  - TNR 0.96 (high end) → 0.83.
  - Point estimate 0.87 → 0.82.

  The calibration uncertainty alone spans about 9 points of pass rate. Gate thresholds and confidence intervals should propagate it, as Lee et al. and `judgy` do, rather than treat TPR and TNR as known.
- Rogan–Gladen becomes unstable as TPR + TNR approaches 1, and the corrected value can fall outside [0,1]. Clip it and report that it was clipped.
- Measure TPR and TNR on the population the judge actually grades (code-passing drafts), as the project already does. Error rates from a different draft distribution do not transfer.
- If both baseline and candidate are graded by the same judge and their drafts differ in style, per-system TPR and TNR may differ, which breaks the correction (the latenteval caveat). That argues for stratifying calibration labels by system version where feasible.
- Rough labels-needed rule of thumb (inference): to bring the TNR 95% CI half-width to ±0.10 at TNR ≈ 0.85 you need about 50 human-labelled FAIL items. To reach ±0.05 you need about 200. Prioritise labelling FAIL examples, because leniency makes TNR the weak side.

### Gaps
- Lee et al.'s exact CI formula and adaptive-allocation numbers were not retrieved.
- No source gave an authoritative minimum count of human labels. The "100 labels" figure circulating in community posts was not confirmed.

## 7. Circularity: AI-written calibration labels, related-model judges, same-family grading

### Takeaway
The evidence does not support treating LLM-written labels as a substitute for human labels in judge calibration. LLM-human agreement varies widely by dataset and property. Judges are biased toward outputs from related models through "preference leakage", which goes beyond the same family to inheritance and shared training data. Agreement with labels from a related model inflates apparent judge accuracy. The 24 unreviewed AI-written labels (44% of 54) are the project's largest validity risk on the judge side.

### Cited Findings
- Bavaresco et al., JUDGE-BENCH ("LLMs instead of Human Judges?", ACL 2025): 11 LLMs on 20 human-annotated datasets (70k+ instances). Each LLM's correlation with humans varies widely across datasets, depending on the property judged, annotator expertise and whether the text was human- or model-written. The conclusion: LLMs are not ready to systematically replace human judges and must be validated against human judgments first — [ACL Anthology](https://aclanthology.org/2025.acl-short.20); [arXiv 2406.18403](https://arxiv.org/html/2406.18403v3)
- "Preference Leakage" (Li et al., ICLR 2026): when the LLM that generates synthetic data and the judge are related (the same model, an inheritance relationship, or the same family), judges favour the related student models. Severity tracks relatedness and the proportion of synthetic data. It is subtler and harder to detect than length or egocentric bias because training data is undisclosed — [arXiv 2502.01534](https://arxiv.org/abs/2502.01534); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008112)
- Dorner et al.: debiasing gains are smallest exactly when the judge is not more capable than the evaluated model, and agreement rate does not bound bias — [arXiv 2410.13341](https://arxiv.org/abs/2410.13341v2)
- Chen et al. (EMNLP 2024): human judges are also biased, sometimes more than LLM judges. So human labels are not automatically clean either, which argues for multiple labellers or review — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.474.xml); [survey citing it, arXiv 2411.15594](https://arxiv.org/pdf/2411.15594)
- Shankar et al.: human criteria form while grading. An LLM writing labels from a fixed rubric does not undergo that process — [arXiv 2404.12272](https://arxiv.org/html/2404.12272v1)

### Inferences
- If the AI assistant that wrote 24 labels is the same or a related model to the judge, then the judge "agreeing" with those labels partly measures self-agreement. Expect inflated kappa, TPR and TNR on that subset. The same-family rule for judge vs system under test should be extended to labeller vs judge.
- Concrete remedies:
  - Report calibration metrics twice: on the 30 human labels alone and on all 54. Treat the human-only numbers as authoritative.
  - Have a human review the 24 AI labels blind, without seeing the AI label, and report human–AI label kappa on them. This is the direct measure of whether they are usable.
  - Tag each label's provenance in the data and let the gate refuse to report "calibrated" status while unreviewed AI labels are included.
  - If any AI labels are kept, use them only for the PPI "unlabelled" side, never as ground truth.
- AI-written labels may also share the judge's leniency (both are LLMs reading a rubric), which would make a lenient judge look like it has good TNR.

### Gaps
- No study was found that directly measures how much judge-calibration metrics are inflated when the calibration labels come from a related LLM. The inflation is inferred from preference-leakage and self-preference findings, not measured.

## 8. Cost and latency of judges in CI; when a cheaper judge or code check is enough

### Takeaway
LLM judges cost more and run slower than code checks or small fine-tuned classifiers. Prefer code for anything mechanically checkable, run the judge only on code-passing items as the project does, and consider a cheaper judge only once it matches the strong judge's TPR and TNR on the same held-out human labels. Quantitative cost and latency benchmarks for judges in CI were not found.

### Cited Findings
- Eugene Yan: LLM-evaluators are unlikely to match the millisecond latency of a small fine-tuned evaluator, especially with chain-of-thought, and they likely cost more per call. Measure them by precision and recall on concrete defects — [eugeneyan.com, LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/)
- A secondary summary of the same essay says fine-tuned evaluators give domain-specific gains but often fail to generalise, while large LLM evaluators lag on defect recall **[secondary]** — [prismix summary](https://prismix.dev/news/ab57f67bf009)
- Husain-pattern advice: first get high TPR and TNR with the most capable judge, and only then distil or downsize, re-checking TPR and TNR on the same held-out set **[secondary]** — [sarangk90 agent-evals guide](https://sarangk90.github.io/awesome-agent-evals-and-guardrails/02-offline-evals/07-llm-as-a-judge/)
- Shankar et al.: some criteria (e.g. word counts) are hard for humans and judges alike and belong in code assertions — [arXiv 2404.12272](https://arxiv.org/html/2404.12272v1)
- Deterministic (batch-invariant) inference to remove judge nondeterminism costs throughput: about 63% slower in one analysis — [arXiv 2601.17768](https://arxiv.org/pdf/2601.17768)
- A Master-RM-style small trained verifier (7B) resisted master-key attacks better than large general judges, so a smaller, specialised judge can be more robust as well as cheaper — [arXiv 2507.08794](https://arxiv.org/html/2507.08794v1)

### Inferences
- Caching makes CI cost scale with changed drafts rather than all drafts, which is a strong saving. Its interaction with drift and variance is covered in sections 2 and 4.
- Adding k-sample majority voting (section 2) multiplies judge cost by k. Apply it only to unstable items or to calibration runs, not to every gate call.
- A cheaper judge is "enough" when its TPR, TNR and probe results are statistically indistinguishable from the stronger judge's on the human-only labels. With about 30 human labels that test has little power, so the decision is weakly supported until more human labels exist.

### Gaps
- No primary source was found with measured per-call cost or latency of LLM judges in CI pipelines, or a cost–accuracy frontier for judge size on binary grading.
- Vendor docs (Braintrust, LangSmith, Arize, Patronus, OpenAI and Anthropic eval guides) were not retrieved because external fetches were blocked. Their specific recommendations on judge pinning, caching and cost are not represented here.
