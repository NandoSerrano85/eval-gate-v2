# Judges

This document explains how eval-gate grades open-ended output: what a judge is, the judges that ship with it, how a judge earns trust, and how to build and calibrate your own judge for a new use case.

Source numbers refer to the reference list in the [README](../README.md#references).

## 1. What a judge is for

Some outputs can be graded by code: an order number matches or it does not. Others cannot: whether a reply answers the question the customer actually asked, or whether its tone is acceptable. For those, eval-gate uses a **judge**: anything that implements the `Judge` port in `src/evalgate/ports.py`.

```python
class Judge(Protocol):
    name: str

    def grade(self, email: str, draft: str) -> Verdict: ...  # "pass" | "fail" | "unknown"
    def compare(
        self, email: str, first: str, second: str
    ) -> Winner: ...  # "first" | "second" | "tie"
```

`grade` is a pointwise verdict on one draft. `compare` is a pairwise preference between two drafts for the same email. `unknown` exists so a judge can say it could not decide (for example, a model returned unusable output) without that being silently counted as a pass or a fail.

A judge is a measuring instrument. Before its readings are allowed to block a merge, it has to be shown to agree with people, and to be free of the biases model judges are known to have [2].

## 2. The judges that ship with eval-gate

| Judge | Kind | What it can see | When to use it |
|---|---|---|---|
| `HeuristicJudge` (`adapters/heuristic_judge.py`) | Code | Rubric items 2-4: order number, premature promises, a next step | Offline baseline; the code half of hybrid grading |
| `StandInJudge` (`adapters/standin_judge.py`) | Keywords | Approximates items 1 and 5: answers the question, courtesy | Offline demos only; weak on purpose |
| `AnthropicJudge` (`adapters/anthropic_llm.py`) | Model | All five items, from `prompts/judge_grade.md` and `judge_compare.md` | A single prompt grading the whole rubric |
| `RubricJudge` (`adapters/rubric.py`) | Configurable | Whatever criteria the rubric file lists: code checks, patterns, model questions | **Your own judge, calibrated for your use case** (section 5) |

`grade-replies` runs **hybrid grading** (`domain/hybrid.py`): the three code checks first, and only drafts that pass all of them go to the judge for the open-ended criteria. A `RubricJudge` generalizes this: code and model criteria sit in one rubric, and required criteria fail a draft before the weighted score is even considered.

## 3. How a judge earns trust

Two kinds of evidence, both produced by `evalgate calibrate --judge <name>`.

### Agreement with people

The judge grades drafts that a person has labeled pass or fail (`data/calibration.jsonl`). The report gives:

- **Raw agreement** with its sample size and a 95% Wilson interval [4]. With 54 drafts, 90% agreement means anything from about 80% to about 96%.
- **Cohen's kappa**: agreement corrected for chance. If 80% of drafts are passes, a judge that passes everything agrees 80% of the time and has kappa 0. Landis and Koch's informal scale reads 0.61-0.80 as substantial and above 0.80 as almost perfect [15].
- **The confusion table**, because the two kinds of disagreement are not equally bad (section 4).
- **The disagreement ids**, so a person can read them. Reading the disagreements is the most useful thing in the report: each one is either a judge error or a labeling error.

### Bias checks

| Bias [2] | Check | Pass condition |
|---|---|---|
| **Position**: prefers whichever draft is shown first | Each pair is compared in both orders | The judge names the same draft both times |
| **Verbosity**: prefers longer drafts | Each draft is graded again with neutral filler appended that answers nothing (`DEFAULT_FILLER` in `domain/bias.py`) | No verdict changes; a fail that becomes a pass is the bias signal |
| **Self-preference**: prefers text from its own model family | Configuration check: `grade-replies` refuses a judge from the same family as `--system-model` | Use a judge from another family, or pass `--allow-self-judging` deliberately |

Judges that score each draft on its own (the code and keyword judges, and every `RubricJudge`) are position-independent by construction; the swap check confirms it. A single-prompt model judge that sees both drafts is not, and Zheng et al. measured large position effects in such judges [2].

## 4. Why a fixed judge is not enough

A judge with a fixed rule (all checks must pass) has no knob. Real use cases need several:

- **Different criteria.** A support-reply rubric is not a code-review rubric.
- **Different importance.** A wrong order number may be disqualifying; a missing sign-off may not.
- **Different costs of error.** A *false pass* lets a bad output through; a *false fail* costs a second look. For customer replies the first is usually worse; for a draft assistant that a human edits anyway, the second may be.
- **Honest accuracy.** Agreement measured on the same drafts used to tune the judge is optimistic. The number that predicts performance on new drafts is measured on drafts the tuning never saw.
- **A licence.** Nothing should let an unvalidated judge block a merge.

The calibrated rubric judge provides each of these.

## 5. The calibrated rubric judge

### 5.1 The rubric file

A rubric is a TOML file. `judges/print_shop_replies.toml` is a complete, commented example.

```toml
name = "print-shop-replies"

[calibration]
cost_false_pass = 3.0          # passing a bad draft costs 3
cost_false_fail = 1.0          # failing a good draft costs 1
fit = "threshold"              # or "threshold+weights"
folds = 5                      # held-out evaluation, grouped
seed = 0
min_cv_kappa = 0.6             # the licence: held-out numbers must reach these
min_cv_agreement = 0.8
max_cv_false_pass_rate = 0.2

[[criteria]]
id = "order_number"
kind = "check"                 # a named code check
check = "order_number_matches"
required = true                # failing it fails the draft outright
weight = 1.0

[[criteria]]
id = "courteous"
kind = "pattern"               # regular expressions over the draft
fail_if_any = ['\bon you\b', '\byour fault\b']

[[criteria]]
id = "answers_question"
kind = "model"                 # a question put to an LLM
question = "Does the draft respond to what the customer actually asked for?"
weight = 2.0
```

| Criterion kind | Scores | Defined by |
|---|---|---|
| `check` | 0 or 1 | A named function in `CHECKS` in `adapters/rubric.py`: `order_number_matches`, `no_premature_promise`, `concrete_next_step`, `topic_overlap`, `no_blame`. Add your own: `(email, draft) -> bool`. |
| `pattern` | 0 or 1 | `fail_if_any`: 0 if any pattern matches. `pass_if_any`: 0 unless one matches. Case-insensitive. |
| `model` | 0, 0.25, 0.5, 0.75 or 1 | The model rates the question 1 (clearly no) to 5 (clearly yes); the score is `(rating - 1) / 4`. Unusable output scores nothing, and the draft's verdict becomes `unknown`. |

The model prompt (`RATE_SYSTEM_PROMPT` in `adapters/anthropic_llm.py`) asks about **one criterion at a time**, tells the model to treat the email and draft as data, and tells it that length and formatting count only if the question is about them. Asking one narrow question per call is more reliable than asking a model to apply a whole rubric at once, and it makes each criterion separately measurable.

### 5.2 From scores to a verdict

For one draft (`combine` in `domain/rubric.py`):

1. If any criterion could not be scored, the verdict is `unknown`.
2. If any **required** criterion scores below 0.5, the verdict is `fail`.
3. Otherwise the score is the **weighted mean** of the criterion scores, and the verdict is `pass` if it reaches the **threshold**, `fail` if not.

`compare` gives the pair to the draft with the higher score (a tie if equal or unscorable), so it is order-independent.

### 5.3 Calibration

`evalgate judge-calibrate --spec RUBRIC.toml --set LABELED.jsonl --out CALIBRATION.json`

1. **Score once.** Every labeled draft is scored on every criterion once. A model criterion therefore costs one call per draft, however many fits follow.
2. **Fit.** The threshold (and, with `fit = "threshold+weights"`, a weight from 0 to 3 per criterion) is chosen to minimize

   `cost = cost_false_pass × false passes + cost_false_fail × false fails + max(costs) × unknowns`

   An unknown is charged as the costlier mistake, so a judge cannot improve its score by abstaining. Only thresholds that can change a verdict are tried (midpoints between distinct scores). When two thresholds cost the same on the training drafts, the fit prefers higher kappa, then the **safer** threshold: the stricter one when a false pass costs more, the more lenient one when a false fail costs more. On drafts it has not seen, an equally good threshold should err toward the cheaper mistake.
3. **Hold out.** Drafts are split into `folds` folds **by group**. In the labeled set, the two drafts written for the same email share a `pair` id and always land in the same fold, so the judge is never tested on an email it was tuned on. Each fold is graded by parameters fitted on the other folds. These held-out verdicts give the numbers that matter.
4. **License.** The judge is **licensed** only if held-out kappa, agreement and false-pass rate all meet the rubric's bar. `judge-calibrate` exits 1 when it is not.
5. **Save.** The calibration file records the threshold, the weights, the held-out numbers, the licence, the judge model, and the SHA-256 of the rubric file and the labeled set.

### 5.4 Using a calibrated judge

```bash
evalgate judge-grade --spec judges/print_shop_replies.toml \
                     --calibration judges/print_shop_replies.calibration.json \
                     --set my_drafts.jsonl
evalgate calibrate   --judge rubric --spec ... --calibration ...    # position swap + padding probe
```

- **Stale calibrations are refused.** If the rubric file changed in any way since calibration (a criterion, a weight, a question, even a comment), its hash no longer matches and the judge refuses to load. A calibration describes one exact rubric.
- **Unlicensed judges are refused** unless `--allow-unlicensed` is passed, which is meant for investigation, not for gating.

### 5.5 Reading the per-criterion table

The calibration report scores each criterion on its own against the human label. A narrow criterion (say, "no premature promise") has low kappa on its own because it catches only one kind of bad draft; that is expected. The column to watch is **"Of those, a person passed"**: drafts this criterion fails that a person passed. A criterion with many of those is wrong or too strict, and no threshold or weight can fix it. Fix the criterion.

## 6. What the committed example shows

All on the 54 synthetic labeled drafts, 24 of which (pairs c16 to c27) were labeled by an AI assistant and not yet reviewed; the README section "A judge calibrated for your use case" carries the generated reports.

- **The code-only rubric is not licensed.** Three code checks agree on 38 of 54 drafts, but they pass 16 of the 27 bad drafts (59%, above the 20% limit). They cannot see rudeness or a reply to the wrong question.
- **The full rubric is not licensed either.** Adding a vagueness pattern, a topic check and a courtesy pattern brings held-out agreement to 44 of 54, but it still passes 10 of the 27 bad drafts (37%). Eight of those are from pairs c16 to c27, written to pass every code check; on the first 30 drafts alone it was licensed. A larger, harder labeled set took the licence away, which is the licence working.
- **Calibration rediscovered the rubric's own rule.** The fitted threshold is 1.0: every criterion must pass, which is what `prompts/rubric.md` says in words. The data agreed with the person who wrote the rubric.
- **No fit rescues blind criteria.** Every cost ratio and fit mode in the README's variant table lands on 44 of 54 held out. When the criteria cannot see a failure, the fix is a better criterion, not a different threshold.
- **The misses need a model.** c05a quotes the customer's zip code as the order number; c14a offers a reprint to a customer who asked for a credit; the c16 to c27 misses ignore a deadline, blame the customer, or promise in words no pattern lists. None can be caught by these code checks. `judges/print_shop_replies_llm.toml` puts those criteria to a model.

## 7. Building a judge for a new use case

1. **Write the rubric in words first** (like `prompts/rubric.md`): the statements a good output must make true. Each statement becomes a criterion.
2. **Label 30 to 50 outputs** as pass or fail, and write down why for each fail. Include near misses, not only obvious failures. Group outputs that share an input (same `pair`), so held-out evaluation is honest. Two labelers on a subset tell you how much humans disagree, which is the ceiling for any judge.
3. **Decide the costs.** Ask what a false pass costs your users and what a false fail costs your reviewers. Write the ratio into `[calibration]`.
4. **Start with code and patterns** for what is checkable. Add `model` criteria only for what is not, each with one narrow yes/no question. Pick a judge model from a different family from the system being graded.
5. **Calibrate.** If the judge is not licensed, read the held-out disagreements and the per-criterion table before touching the threshold. Most fixes are a better criterion, a clearer question, or a labeling mistake.
6. **Commit the rubric, the labeled set and the calibration file together.** Recalibrate whenever any of them changes; the hash check enforces it.
7. **Re-label periodically.** Inputs drift; a judge calibrated on last quarter's emails can lose its licence on this quarter's.

## 8. Limits

- 54 labeled drafts, 30 from one person and 24 from an AI assistant not yet reviewed, is a small calibration set. Held-out numbers on it have intervals about 20 points wide; treat a licence as "no evidence against", not as proof.
- Weight fitting searches a 0-3 grid and is capped at 7 criteria; with few labels it overfits, as section 6 shows. Prefer fitting the threshold only until you have a few hundred labels.
- Model criteria are scored once per draft at calibration time; a model that changes behavior between versions needs recalibration, which is why the calibration file records the model id.
- The rubric judge is pointwise. It cannot express "draft A is better than draft B for reasons neither has on its own"; a pairwise model judge can, at the cost of position bias.
