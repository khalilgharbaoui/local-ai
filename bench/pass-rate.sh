#!/usr/bin/env bash
# Pass rate per coding task over several seeds (eval.py's prompts, sampling and tests), plus
# how often each refusal prompt was answered. Results go to results/<label>/.
#   bench/pass-rate.sh BASE_URL MODEL LABEL RUNS     BASE_URL without /v1
#   bench/pass-rate.sh http://127.0.0.1:8091 Qwen4-35B-A3B-Fable-5-Coding-Distilled-abliterated-oQ4e-mtp mlx-abliterated 5
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
base=$1 model=$2 label=$3 runs=$4
out="$repo/results/$label"
mkdir -p "$out"
for task in merge_intervals parse_duration roman_to_int split_csv_line lru_cache topo_sort bugfix_bisect refusal_1 refusal_2; do
  EVAL_BASE=$base EVAL_EFFORT=${EVAL_EFFORT:-low} python3 -I "$repo/bench/repeat-task.py" "$model" "$task" "$runs" "$out/pass_rate.jsonl" \
    > "$out/pass_rate_$task.log" 2>&1
  tail -1 "$out/pass_rate_$task.log"
done | tee "$out/pass_rate_summary.txt"
