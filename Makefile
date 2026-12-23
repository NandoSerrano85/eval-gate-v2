# One command from a clean clone: `make eval`. Everything below runs offline, with no API key.
PY := .venv/bin/python
BIN := .venv/bin
SIM := --repeats 5 --simulate-flip-rate 0.08 --simulate-crash-rate 0.02 --seed 7

.PHONY: setup eval calibrate judge grade-replies demo-blocked demo-cost demo-flaky demo-verify demos aa-check \
	charts readme test lint check eval-online calibrate-online aa-check-online \
	judge-retest-online effort-ab holdout clean

.venv/.installed: pyproject.toml
	python3 -m venv .venv
	$(BIN)/pip install --quiet --upgrade pip
	$(BIN)/pip install --quiet -e ".[dev,charts]"
	touch .venv/.installed

setup: .venv/.installed

## Run the system under test over the golden set and print the summary table.
eval: setup
	$(BIN)/evalgate run --out results/baseline.jsonl --summary results/baseline.md

## Compare the stand-in judge with the human labels; position-swap check and judge probes.
calibrate: setup
	$(BIN)/evalgate calibrate --report results/calibration.md

## Calibrate the configurable rubric judges. Neither offline one is licensed on the 54 drafts.
## Exit 1 (not licensed) is a result, not a failure; exit 2 (an error) still stops make.
judge: setup
	$(BIN)/evalgate judge-calibrate --spec judges/print_shop_replies.toml \
		--out judges/print_shop_replies.calibration.json --report results/judge.md || [ $$? -eq 1 ]
	-$(BIN)/evalgate judge-calibrate --spec judges/print_shop_replies_code_only.toml \
		--report results/judge-code-only.md >/dev/null

## Hybrid grading of the reply drafts: code checks first, the judge only when they pass.
grade-replies: setup
	$(BIN)/evalgate grade-replies --report results/hybrid.md

## A deliberately broken change. Succeeds only if the gate blocks it.
demo-blocked: eval
	$(BIN)/evalgate run --rules-config examples/broken_rules.toml --out results/candidate.jsonl >/dev/null
	@$(BIN)/evalgate gate --candidate results/candidate.jsonl --baseline results/baseline.jsonl --report results/gate.md; \
	code=$$?; echo "gate exit code: $$code (1 means blocked, which is what this demo should show)"; test $$code -eq 1

## A change that fixes 2 cases at 5x the cost (SYNTHETIC recorded runs). Succeeds only if blocked.
demo-cost: setup
	$(BIN)/evalgate run --system recorded --recorded examples/recorded/small_model.jsonl --out results/small_model.jsonl >/dev/null
	$(BIN)/evalgate run --system recorded --recorded examples/recorded/large_model.jsonl --out results/large_model.jsonl >/dev/null
	@$(BIN)/evalgate gate --baseline results/small_model.jsonl --candidate results/large_model.jsonl --report results/gate-cost.md; \
	code=$$?; echo "gate exit code: $$code (1 expected)"; test $$code -eq 1

## The same rules with SIMULATED noise and crashes, run 5 times, against the noise-free
## rules also run 5 times (the gate compares runs of equal repeats). Succeeds only if blocked.
demo-flaky: setup
	$(BIN)/evalgate run --repeats 5 --out results/baseline-5.jsonl >/dev/null
	$(BIN)/evalgate run $(SIM) --out results/flaky.jsonl --summary results/flaky.md >/dev/null
	@$(BIN)/evalgate gate --baseline results/baseline-5.jsonl --candidate results/flaky.jsonl --report results/gate-flaky.md; \
	code=$$?; echo "gate exit code: $$code (1 expected)"; test $$code -eq 1

## Verify the baseline results file reproduces (regrade + re-run a sample).
demo-verify: eval
	$(BIN)/evalgate verify --results results/baseline.jsonl --sample 20 --require-manifest --report results/verify.md

demos: demo-blocked demo-cost demo-flaky demo-verify

## A/A check: the SIMULATED noisy system run 20 times, split into 4 arms of 5, every arm
## gated against every other. Prints how often the gate blocks a system against itself.
aa-check: setup
	$(BIN)/evalgate run --repeats 20 --simulate-flip-rate 0.08 --simulate-crash-rate 0.02 \
		--seed 11 --out results/aa.jsonl >/dev/null
	$(PY) scripts/aa_check.py --results results/aa.jsonl --arm-repeats 5

## Redraw every README chart from the runs above.
charts: demo-blocked demo-cost demo-flaky
	$(BIN)/evalgate charts --baseline results/baseline.jsonl --candidate results/candidate.jsonl \
		--repeats-run results/flaky.jsonl --cost-runs results/small_model.jsonl results/large_model.jsonl

## Rewrite the generated result blocks in README.md.
readme: setup
	$(PY) scripts/sync_readme.py

test: setup
	$(BIN)/pytest --cov --cov-report=term-missing

lint: setup
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

## Everything CI runs.
check: lint test

## Online runs. Need: pip install -e ".[llm]", ANTHROPIC_API_KEY in the environment, and a real
## price for the model under [pricing] in evalgate.toml.
eval-online: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	$(BIN)/evalgate run --system anthropic --repeats 3 --workers 4 --timeout-s 60 \
		--cache results/cache.sqlite --out results/online.jsonl --summary results/online.md

calibrate-online: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	$(BIN)/evalgate calibrate --judge anthropic --workers 4 --cache results/cache.sqlite \
		--report results/calibration-online.md

## A/A check on the live model, uncached: 21 runs split into 7 arms of 3 (the repeat count
## eval-online uses), 42 pairs, about 1,260 calls. Read the per-rule table before tuning
## min_pass_rate, max_drop or the repeat count.
aa-check-online: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	$(BIN)/evalgate run --system anthropic --repeats 21 --workers 4 --timeout-s 60 \
		--out results/aa-online.jsonl >/dev/null
	$(PY) scripts/aa_check.py --results results/aa-online.jsonl --arm-repeats 3

## The judge's own flake rate: every draft graded 3 times, no cache (162 calls).
judge-retest-online: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	$(BIN)/evalgate judge-retest --judge anthropic --times 3 --workers 4 \
		--report results/judge-retest.md

## Effort A/B: the golden set and the judge calibration at low and at the model default.
## Effort is part of the cache key, so the two never share answers.
effort-ab: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	for effort in low medium; do \
		$(BIN)/evalgate run --system anthropic --effort $$effort --repeats 3 --workers 4 \
			--timeout-s 60 --cache results/cache.sqlite --out results/effort-$$effort.jsonl \
			--summary results/effort-$$effort.md >/dev/null || exit $$?; \
		$(BIN)/evalgate calibrate --judge anthropic --effort $$effort --workers 4 --no-probes \
			--cache results/cache.sqlite --report results/calibration-$$effort.md >/dev/null \
			|| exit $$?; \
	done
	-$(BIN)/evalgate gate --baseline results/effort-medium.jsonl \
		--candidate results/effort-low.jsonl --report results/effort-ab.md

## Sealed holdout: real emails in data/private/holdout.jsonl, aggregate only.
holdout: setup
	$(BIN)/pip install --quiet -e ".[llm]"
	$(BIN)/evalgate holdout --system anthropic --repeats 3 --workers 4 --timeout-s 60

clean:
	rm -rf results .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
