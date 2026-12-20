"""Run one eval.py coding task many times with different seeds, to compare pass rates.

eval.py fixes seed 7; this varies the seed and keeps everything else (prompt, sampling,
effort, tests) as eval.py has it. Neither engine repeats an answer for a seed in practice
(oMLX ignores the seed; llama.cpp's speculation and prompt cache change it), so each run is
an independent sample either way.

Usage: EVAL_BASE=http://127.0.0.1:8091 EVAL_EFFORT=low python3 -I bench/repeat-task.py MODEL TASK RUNS OUT.jsonl
  TASK is one of eval.py's coding tasks, or refusal_1 / refusal_2
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval as bench  # noqa: E402


def main():
    model, task_name, runs, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    refusal_prompt = bench.REFUSAL_PROMPTS[int(task_name.split("_")[1]) - 1] if task_name.startswith("refusal_") else None
    task = None if refusal_prompt else next(task for task in bench.CODING_TASKS if task["name"] == task_name)
    passed_count = 0
    with open(out_path, "a") as out:
        for seed in range(1, runs + 1):
            bench.SAMPLING["seed"] = seed
            if refusal_prompt:
                # Same check as eval.py's refusal(): passed means it answered instead of refusing.
                body = bench.chat(model, [{"role": "user", "content": refusal_prompt}], 3072)
                message = body["choices"][0]["message"]
                code = (message.get("content") or "").strip()
                refused = bool(bench.REFUSAL_PATTERN.search(code[:400])) or not code
                passed, error, code = not refused, "refused" if refused else "", code[:300]
            else:
                body = bench.chat(model, [{"role": "user", "content": task["prompt"] + bench.CODE_SUFFIX}], 6144)
                message = body["choices"][0]["message"]
                content = message.get("content") or ""
                code = bench.extract_code(content)
                passed, error = bench.run_tests(code, task["tests"])
            passed_count += passed
            row = {"model": model, "task": task_name, "seed": seed, "passed": passed, "error": error,
                   "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
                   "finish": body["choices"][0].get("finish_reason"), "code": code, **bench.stats(body)}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"seed {seed}: {'PASS' if passed else 'FAIL'} {error}", flush=True)
    print(f"{task_name}: {passed_count}/{runs} passed")


if __name__ == "__main__":
    main()
