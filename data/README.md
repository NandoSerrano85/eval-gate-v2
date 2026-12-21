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

## `calibration.jsonl`: 30 labeled reply drafts

One JSON object per line: `id`, `pair`, `email`, `draft`, `human_label` (`pass` or `fail`). The drafts come in 15 pairs. Each pair answers the same email from the golden set and holds one passing and one failing draft, so the pairwise position-swap check has a known right answer.

Labels follow `prompts/rubric.md`. Each failing draft was written to break one criterion:

| Criterion broken | Drafts |
|---|---|
| Does not answer what was asked | c02a, c07a, c09b, c14a |
| Order number missing, wrong or invented | c05a, c08b, c13b |
| Promise before review | c01b, c04a, c10a, c15a |
| No concrete next step | c06b, c11b, c12a |
| Blames the customer | c03b |

The labels were assigned by the same person who wrote the drafts and the stand-in judge. Treat the calibration result as a test that the pipeline works. Before quoting a judge-human agreement figure anywhere, have a second person label the drafts without seeing these labels.
