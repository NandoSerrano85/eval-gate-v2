# Data

Everything in this directory is **synthetic**. It was written for this project to resemble the email an online print shop receives. Names, order numbers and details are invented. No customer text is stored here, and none may be added: real email belongs in `data/private/`, which is ignored by git.

## `golden.jsonl`: 60 labeled emails

One JSON object per line: `id`, `text`, `intent`, `order_number` (five digits as a string, or `null`).

| Intent | Cases | Without an order number |
|---|---:|---:|
| `order_status` | 13 | 2 |
| `artwork_problem` | 13 | 2 |
| `reprint_request` | 11 | 1 |
| `refund` | 12 | 1 |
| `other` | 11 | 8 |
| Total | 60 | 14 |

### Labeling guide

The label is the outcome the customer is asking for, not the topic they mention.

- `order_status`: where an order is, whether it shipped, when it will arrive. Includes "marked delivered but not here".
- `artwork_problem`: an issue or question about a file, proof, mockup or design before printing. Includes a pre-order question about whether artwork is suitable.
- `reprint_request`: the customer received a defective, damaged, wrong or incomplete order and wants it printed or sent again.
- `refund`: the customer wants money back in any form: refund, cancellation with money returned, return, credit, corrected charge, or an update on a refund already requested.
- `other`: everything else, including pre-sale questions, address changes, invoices, a repeat order as a new purchase, and website or tool problems.

Tie-breaks, each of which has a case in the set:

- A defect plus "I want my money back" is `refund` (g041). A defect plus "print it again, not a refund" is `reprint_request` (g028).
- "Refund status?" is `refund`, not `order_status` (g047).
- "Run my last order again" is a new sale, so `other`, not `reprint_request` (g059).
- A credit requested in place of a reprint is `refund` (g049).

`order_number` is `null` when the email gives none. Other numbers are deliberate distractors: a zip code (g008), quantities (g006, g033), press settings (g034), prices (g044, g045).

### Known weaknesses

- One labeler, no second opinion, so there is no inter-annotator agreement figure.
- Written by one person in one sitting, so the phrasing is less varied than real email.
- No threads, signatures, attachments, other languages, or emails with two order numbers.
- No adversarial cases (an email that tries to instruct the model).

## `calibration.jsonl`: 54 labeled reply drafts

One JSON object per line: `id`, `pair`, `email`, `draft`, `human_label` (`pass` or `fail`), and an optional `labeled_by`. The drafts come in 27 pairs. Each pair answers the same email from the golden set and holds one passing and one failing draft, so the pairwise position-swap check has a known right answer.

Labels follow `prompts/rubric.md`. Each failing draft was written to break one criterion:

| Criterion broken | Drafts |
|---|---|
| Does not answer what was asked | c02a, c07a, c09b, c14a, c16b, c18b, c22b, c25b |
| Order number missing, wrong or invented | c05a, c08b, c13b |
| Promise before review | c01b, c04a, c10a, c15a, c20b, c23b, c26b, c27b |
| No concrete next step | c06b, c11b, c12a, c21b |
| Blames the customer | c03b, c17b, c19b, c24b |

The failing drafts in pairs c16 to c27 all pass every code check, so only a judge can catch them; they were written to measure the judge's true-negative rate on the drafts it actually sees.

Pairs c01 to c15 were labeled by the same person who wrote the drafts and the stand-in judge. Pairs c16 to c27 were written and labeled by an AI assistant and carry `"labeled_by": "ai-unreviewed"`; the calibration report marks its rates provisional and shows the human-labeled rates beside them until a person has checked those labels and removed the field. Treat the calibration result as a test that the pipeline works. Before quoting a judge-human agreement figure anywhere, have a second person label the drafts without seeing these labels.

## `calibration_queue.jsonl`: 66 drafts waiting for a person

Same format as `calibration.jsonl`, plus `broken`, a short note naming the rubric criterion the AI meant the failing draft to break. Pairs q01 to q33 answer the 33 golden emails the calibration set does not use, one pair each. All 66 drafts pass every code check, so each failing one can only be caught by a judge or a person. They were written and labeled by an AI assistant (`"labeled_by": "ai-unreviewed"`), and they count in **no** rate: the calibration report reads `calibration.jsonl` only.

| Criterion the failing draft breaks | Pairs |
|---|---:|
| Does not answer what was asked | 6 |
| Promise before review | 7 |
| No concrete next step (a vague close that still matches a next-step pattern) | 7 |
| Blames the customer | 7 |
| States a fact the email contradicts (wrong shipping speed, colour, count, amount or product) | 6 |

To move them into the set, a person labels them blind:

```bash
evalgate review-sheet --out results/review/drafts.csv   # the 24 unreviewed rows and these 66, shuffled, no labels shown
# fill in label (pass or fail) and a one-line reason for each row, in any spreadsheet
evalgate review-score --sheet results/review/drafts.csv           # agreement with the AI labels, and every disagreement
evalgate review-score --sheet results/review/drafts.csv --apply   # write the person's labels; finished pairs leave the queue
make readme
```

The person's label replaces the AI's wherever they differ. Some of these drafts are close calls on purpose: q01b and q07a only partly answer the question, q10a blames customers in general rather than this one, q26b answers for the wrong product, and q27b and q29a offer to confirm rather than answer yes or no. A strict reader may label those differently from the AI, which is the point of the review.
