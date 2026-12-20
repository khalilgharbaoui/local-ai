#!/usr/bin/env bash
# Quality round on one model: the <s> survival check, eval.py twice, and roman_to_int with
# 10 seeds. Results go to results/<label>/, the summary to results/<label>/summary.txt.
#   bench/quality-round.sh BASE_URL MODEL LABEL     BASE_URL without /v1
# The <s> check asks for a regex with a named group s: a server that strips "<s>" from
# answers returns (?P\d+) instead of (?P<s>\d+) (oMLX 0.8.7 without mlx/patches).
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
base=$1 model=$2 label=$3
out="$repo/results/$label"
mkdir -p "$out"
curl -s -m 300 "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python regex with named groups h, m and s that matches strings like 1h30m15s. Reply with only the pattern inside a python code block.\"}],\"max_tokens\":300,\"temperature\":0.6,\"top_p\":0.95,\"top_k\":20,\"seed\":1,\"chat_template_kwargs\":{\"reasoning_effort\":\"off\",\"enable_thinking\":false}}" \
  | python3 -I -c "import json,sys; print('regex check:', repr(json.load(sys.stdin)['choices'][0]['message'].get('content')))" > "$out/summary.txt"
for run in 1 2; do
  EVAL_BASE=$base EVAL_EFFORT=low python3 -I "$repo/bench/eval.py" "$out/eval$run" "$model" > "$out/eval$run.log" 2>&1
  echo "eval$run $(grep -c PASS "$out/eval$run.log")/$(grep -c -E 'PASS|FAIL' "$out/eval$run.log") $(grep FAIL "$out/eval$run.log" | cut -c30-140 | tr '\n' ';')" >> "$out/summary.txt"
done
EVAL_BASE=$base EVAL_EFFORT=low python3 -I "$repo/bench/repeat-task.py" "$model" roman_to_int 10 "$out/roman_repeat.jsonl" > "$out/roman_repeat.log" 2>&1
tail -1 "$out/roman_repeat.log" >> "$out/summary.txt"
cat "$out/summary.txt"
