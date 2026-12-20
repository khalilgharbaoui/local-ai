"""Engine-neutral speed test for llama.cpp and oMLX, timed the same way for both.

Usage: python3 -I bench/engine-bench.py BASE_URL MODEL LABEL OUT_JSONL [TASKS] [PID_PATTERN]
  BASE_URL like http://127.0.0.1:8091/v1 (oMLX) or http://127.0.0.1:8090/v1 (llama.cpp)
  TASKS comma list of prompt5k,prompt20k,prompt90k,prompt125k,code,edit,think (default all)
  PID_PATTERN a pgrep -f pattern for the process that holds the model, or pid:N (peak memory)
  BENCH_REPEATS=2, BENCH_TEMP=0.6, BENCH_THINK_EFFORT=high (the think task's reasoning_effort;
  Qwen3.8's template takes xhigh, medium or low, so the 27B needs medium)

Prompt reading: a fresh prompt (random nonce first, so no prefix is reused), one output
token, prompt tokens / wall seconds. Writing: streamed, (tokens - 1) / time from the first
to the last token. The code, edit and think tasks are the ones the speculation tests in
RESULTS.md used. When the server also reports its own rates (llama.cpp's "timings", oMLX's
"usage"), they are kept beside the measured ones.
"""
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request

LIMIT_FIELD = "max_tokens"
PROMPT_FIELD = "prompt_tokens"
OUTPUT_FIELD = "completion_tokens"
TEMPERATURE = float(os.environ.get("BENCH_TEMP", "0.6"))
REPEATS = int(os.environ.get("BENCH_REPEATS", "2"))
FILLER_UNIT = ("The archive keeps every invoice for seven years. Each record has a number, a customer, a date, "
               "lines with a quantity and a unit price, and a status that moves from draft to sent to paid. ")
EDIT_SOURCE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-timings.rb")).read()
THINKING_OFF = {"enable_thinking": False, "reasoning_effort": "off"}
TASKS = {
    "prompt5k": {"prompt_tokens": 5000},
    "prompt20k": {"prompt_tokens": 20000},
    "prompt90k": {"prompt_tokens": 90000},
    "prompt125k": {"prompt_tokens": 125000},  # 128k-context fit check
    "code": {"content": "Write a Ruby class Invoice with lines, a total in BigDecimal, and a credit_note method, with RSpec examples. Code only.",
             "template": THINKING_OFF, "limit": 700},
    "edit": {"content": "Rename the method `describe` to `format_line` everywhere in this file and return the whole file, unchanged otherwise, in one ruby code block.\n\n```ruby\n" + EDIT_SOURCE + "```",
             "template": THINKING_OFF, "limit": 1600},
    "think": {"content": "Explain the difference between a mutex and a condition variable, with a short Ruby example of a bounded queue.",
              "template": {"reasoning_effort": os.environ.get("BENCH_THINK_EFFORT", "high")}, "limit": 900},
}


class MemorySampler(threading.Thread):
    """Peak footprint of the model process and swap-outs during the run."""

    def __init__(self, pattern):
        super().__init__(daemon=True)
        self.pattern = pattern
        self.peak_bytes = 0
        self.running = True
        self.swapouts_start = swapouts()

    def pid(self):
        if not self.pattern:
            return None
        if self.pattern.startswith("pid:"):  # oMLX renames its process, so pgrep -f cannot find it
            return self.pattern[4:]
        found = subprocess.run(["pgrep", "-f", self.pattern], capture_output=True, text=True).stdout.split()
        return found[0] if found else None

    def run(self):
        while self.running:
            pid = self.pid()
            if pid:
                output = subprocess.run(["footprint", "-p", pid, "-f", "bytes"], capture_output=True, text=True).stdout
                match = re.search(r"Footprint: (\d+) B", output)
                if match:
                    self.peak_bytes = max(self.peak_bytes, int(match.group(1)))
            time.sleep(3)

    def stop(self):
        self.running = False
        return {"peak_footprint_gib": round(self.peak_bytes / 2**30, 2) if self.peak_bytes else None,
                "swapouts_during_run": swapouts() - self.swapouts_start}


def swapouts():
    text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Swapouts:\s+(\d+)", text).group(1))


def request(base, payload, stream):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base + "/chat/completions", data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=7200)


def server_rate(llama_cpp_value, omlx_value):
    """The server's own rate: llama.cpp puts it in "timings", oMLX in "usage"."""
    value = llama_cpp_value or omlx_value
    return round(value, 1) if value else None


def prompt_task(base, model, tokens):
    filler = (FILLER_UNIT * (tokens * 4 // len(FILLER_UNIT) + 1))[: tokens * 4]
    payload = {"model": model, "messages": [{"role": "user", "content": f"{secrets.token_hex(8)}\n{filler}\nSummarise in one sentence."}],
               LIMIT_FIELD: 1, "temperature": TEMPERATURE, "top_p": 0.95, "stream": False, "chat_template_kwargs": THINKING_OFF}
    started = time.time()
    with request(base, payload, False) as response:
        body = json.loads(response.read())
    seconds = time.time() - started
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}
    count = usage.get(PROMPT_FIELD)
    return {"prompt_n": count, "seconds": round(seconds, 2), "prompt_tps": round(count / seconds, 1) if count else None,
            "server_prompt_tps": server_rate(timings.get("prompt_per_second"), usage.get("prompt_tokens_per_second"))}


def write_task(base, model, spec):
    payload = {"model": model, "messages": [{"role": "user", "content": spec["content"]}], LIMIT_FIELD: spec["limit"],
               "temperature": TEMPERATURE, "top_p": 0.95, "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": spec["template"]}
    started = time.time()
    first = last = None
    pieces, chunks, usage, timings, finish = [], 0, {}, {}, None
    with request(base, payload, True) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                piece = (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "") + (delta.get("content") or "")
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    chunks += 1
                    pieces.append(piece)
    count = usage.get(OUTPUT_FIELD) or chunks
    text = "".join(pieces)
    return {"out_n": count, "ttft": round((first or time.time()) - started, 2),
            "out_tps": round((count - 1) / (last - first), 1) if first and last and last > first else None,
            "server_out_tps": server_rate(timings.get("predicted_per_second"), usage.get("generation_tokens_per_second")),
            "digest": hashlib.sha256(text.encode()).hexdigest()[:12], "finish": finish, "text_head": text[:80].replace("\n", " ")}


def main():
    base, model, label, out_path = sys.argv[1:5]
    tasks = (sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else ",".join(TASKS)).split(",")
    sampler = MemorySampler(sys.argv[6] if len(sys.argv) > 6 else None)
    sampler.start()
    write_task(base, model, {"content": "Say ok.", "template": THINKING_OFF, "limit": 8})  # warm up, loads the model
    rows = []
    for task in tasks:
        spec = TASKS[task]
        for round_number in range(1, REPEATS + 1):
            row = prompt_task(base, model, spec["prompt_tokens"]) if "prompt_tokens" in spec else write_task(base, model, spec)
            row.update({"label": label, "model": model, "task": task, "round": round_number, "temperature": TEMPERATURE})
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(out_path, "a") as handle:
                handle.write(json.dumps(row) + "\n")
    memory = sampler.stop()
    memory.update({"label": label, "model": model, "task": "memory"})
    print(json.dumps(memory), flush=True)
    with open(out_path, "a") as handle:
        handle.write(json.dumps(memory) + "\n")


if __name__ == "__main__":
    main()
