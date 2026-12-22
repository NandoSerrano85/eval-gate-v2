#!/usr/bin/env bash
# Evaluate the working tree against a base revision and apply the gate.
#
#   scripts/ci_gate.sh <base-ref>
#
# The candidate is the system config in the working tree. The baseline is the system
# config at <base-ref>, run over the SAME golden set (the working tree's), so a change
# to the golden set and a change to the system are never confused. The gate policy is
# read from <base-ref> when it exists there, so a pull request cannot loosen the
# threshold it is judged by.
#
# Because both runs use the working tree's golden set, a change could also delete,
# relabel or rewrite the cases it fails. The golden set is therefore compared with
# <base-ref> as well, and any such edit blocks unless EVALGATE_GOLDEN_REVIEWED=1 (set by
# the workflow when the pull request carries the `golden-set-reviewed` label).
#
# Exit code: 0 passed, 1 blocked, 2 error. The report is written to $EVALGATE_OUT/report.md.
set -euo pipefail

base_ref="${1:?usage: scripts/ci_gate.sh <base-ref>}"
out="${EVALGATE_OUT:-results/ci}"
mkdir -p "$out"

evalgate run --out "$out/candidate.jsonl" >/dev/null

# The candidate results must regrade cleanly and a seeded sample must reproduce
# before they are allowed to decide anything.
evalgate verify --results "$out/candidate.jsonl" --sample 10 --require-manifest \
  --report "$out/verify.md" >/dev/null

gate_args=(--candidate "$out/candidate.jsonl" --report "$out/report.md")

if git cat-file -e "$base_ref:systems/rules.toml" 2>/dev/null; then
  git show "$base_ref:systems/rules.toml" >"$out/base_rules.toml"
  evalgate run --rules-config "$out/base_rules.toml" --out "$out/baseline.jsonl" >/dev/null
  gate_args+=(--baseline "$out/baseline.jsonl")
fi

if git cat-file -e "$base_ref:evalgate.toml" 2>/dev/null; then
  git show "$base_ref:evalgate.toml" >"$out/base_policy.toml"
  gate_args+=(--policy "$out/base_policy.toml")
fi

golden_status=0
if git cat-file -e "$base_ref:data/golden.jsonl" 2>/dev/null; then
  git show "$base_ref:data/golden.jsonl" >"$out/base_golden.jsonl"
  golden_args=(--base "$out/base_golden.jsonl" --head data/golden.jsonl --report "$out/golden.md")
  if [ "${EVALGATE_GOLDEN_REVIEWED:-0}" = "1" ]; then
    golden_args+=(--allow-changes)
  fi
  evalgate golden-diff "${golden_args[@]}" >/dev/null || golden_status=$?
fi

gate_status=0
evalgate gate "${gate_args[@]}" || gate_status=$?

if [ -f "$out/golden.md" ] && [ -f "$out/report.md" ]; then
  printf '\n' >>"$out/report.md"
  cat "$out/golden.md" >>"$out/report.md"
fi

# An error anywhere wins over a block, and a block anywhere wins over a pass.
if [ "$gate_status" -ge 2 ] || [ "$golden_status" -ge 2 ]; then
  exit 2
elif [ "$gate_status" -ne 0 ] || [ "$golden_status" -ne 0 ]; then
  exit 1
fi
