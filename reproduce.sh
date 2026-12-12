#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python -B fetch_inputs.py
cd artifact
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d ./rerun.XXXXXX)
printf 'Writing outputs to %s\n' "$out"
logs=(inputs/CollegeMsg.txt.gz inputs/email-Eu-core-temporal.txt.gz inputs/sx-mathoverflow-a2q.txt.gz)

python experiment.py --self-test > "$out/sampler_selftest.json"
python experiment.py --data-dir inputs --out-dir "$out/samplers" --draws 256 --max-nodes 150 --seed 20261123
python frontier.py --self-test > "$out/frontier_selftest.json"
python frontier.py --data "${logs[@]}" --out "$out/frontier_rows.csv" --seed 1729 --max-nodes 35 > "$out/frontier_counts.json"
python histograms.py --self-test --data "${logs[@]}" --outdir "$out/hist" --seed 1729 --validation-nodes 35 --large-nodes 6
python replay_sampler.py --data-dir inputs --out-dir "$out/replay" --draws 8192 --seed 20261123
python learned_feature.py --data "${logs[@]}" --outdir "$out/learned"
python parallel_audit.py --data "${logs[@]}" --reference results/hist/endpoints.csv --out "$out/parallel.json"
python revision/change_decision.py --self-test
python revision/change_decision.py --data-dir inputs --out-dir "$out/decision_results"
python revision/temporal_windows.py --data-dir inputs --out-dir "$out/temporal_results"
python revision/endpoint_decision.py --data-dir inputs --reference revision/decision_results/per_anchor.csv --out-dir "$out/endpoint_results"
python revision/temporal_paired.py --cases "$out/temporal_results/cases.csv" --out "$out/temporal_results/paired_first_email.json"
python revision/numerical_validation.py --data-dir inputs --results-dir results/hist --out "$out/numerical_results/checks.json"
python revision/count_comparison.py --data-dir inputs --out-dir "$out/count_results"
python revision/decision_audit.py --out-dir "$out/audit_results"
python revision/fanout8_checks.py --data-dir inputs --out "$out/numerical_results/fanout8.json"
python revision/verify_rerun.py --hist "$out/hist" --endpoints "$out/endpoint_results" --windows "$out/temporal_results" --out "$out/numerical_results/rerun.json"
printf 'Completed run in %s\n' "$out"
