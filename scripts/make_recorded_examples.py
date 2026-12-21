"""Write the two SYNTHETIC recorded runs used by the cost-gate demo.

    python scripts/make_recorded_examples.py

No model was called to make these files. They take the keyword-rules predictions and
attach made-up usage, so the cost side of the gate can be shown offline:

- ``small_model.jsonl``: the rules predictions, labeled as model ``demo-small``.
- ``large_model.jsonl``: the same predictions with two misses corrected, labeled as
  model ``demo-large``, which the placeholder price table makes five times dearer.

Token counts are a fixed prompt size plus one token per four characters of email; the
latencies are a fixed formula. Both are invented. The point is the gate's arithmetic,
not any claim about a real model.
"""

from __future__ import annotations

import json
from pathlib import Path

from evalgate.adapters.jsonl import load_cases
from evalgate.adapters.rules import RulesSystem, load_rules

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "recorded"
PROMPT_TOKENS = 420
OUTPUT_TOKENS = 24
# Cases the "large" model gets right that the rules get wrong (expected labels).
CORRECTED = {"g004": "order_status", "g010": "order_status"}


def main() -> None:
    cases = load_cases(ROOT / "data/golden.jsonl")
    rules = RulesSystem(load_rules(ROOT / "systems/rules.toml"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, model, fix, base_latency in (
        ("small_model", "demo-small", False, 380.0),
        ("large_model", "demo-large", True, 1150.0),
    ):
        lines = []
        for case in cases:
            prediction = rules.predict(case.id, case.text)
            intent = CORRECTED.get(case.id, prediction.intent) if fix else prediction.intent
            lines.append(
                json.dumps(
                    {
                        "case_id": case.id,
                        "intent": intent,
                        "order_number": prediction.order_number,
                        "usage": {
                            "calls": 1,
                            "input_tokens": PROMPT_TOKENS + len(case.text) // 4,
                            "output_tokens": OUTPUT_TOKENS,
                            "latency_ms": base_latency + 2.0 * len(case.text),
                            "model": model,
                        },
                    },
                    sort_keys=True,
                )
            )
        (OUT / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
