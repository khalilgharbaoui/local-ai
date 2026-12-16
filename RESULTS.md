# Results

MacBook Pro M5 Pro, 48 GB, on the charger, November 2026. Speed from `bench/llm-speed.py`:
a cold 30k-token prompt, a follow-up turn after a title request, and two coding answers.
Quality from `bench/eval.py`: 7 coding tasks with tests.

## Kept

| Change | Effect |
|---|---|
| Upstream llama.cpp 1.0.0 (b12383) instead of the PrismML fork (b12128) | Writing 21-23 to 24.5-24.9 tok/s; MTP accepts 3.3 tokens per step instead of 2.5 |
| `reasoning-effort = medium` instead of the template default `xhigh` | 13% less time and tokens, still 7/7 |
| Prompt cache (`--cache-ram`, `--ctx-checkpoints`) | Follow-up turns in 1.5-3 s instead of rereading 30k tokens (about 100 s) |
| Ollama with flash attention and q8_0 KV cache | Stock Qwen: 354 to 400-416 tok/s prompt reading |
| `sudo pmset -b powermode 0` | About 3x faster on battery than Low Power Mode |

## Thinking level (Fable, 7 coding tasks)

| Level | Passed | Tokens | Time |
|---|---|---|---|
| `xhigh` (template default) | 7/7 | 8,695 | 363 s |
| `medium` | 7/7 | 7,535 | 317 s |
| `low` | 6/7 | 5,785 | 253 s |

## Thinking off, and the harness-hub opencode LoRA (2026-11-19)

Fable on llama.cpp 1.0.0, all three measured in one session. The LoRA is
[harness-hub/Qwen3.8-27B-opencode-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted),
trained on stock Qwen3.8 27B under opencode with thinking off; its GGUF loads onto Fable (all 256
adapted tensors match; Fable's MTP layer is not adapted). Agent tasks: 4 small projects (a bug
across two files, a function from a docstring, a root-cause hunt, a JavaScript fix), 2 rounds,
run with `opencode run` and a copy of the lean local agent, graded by hidden tests.

| Fable | Coding eval | Tokens | Time | Agent tasks passed | Agent task time (median) | Agent tokens | Prompt reading | Writing | MTP acceptance |
|---|---|---|---|---|---|---|---|---|---|
| `medium` thinking | 8/8 | 7,985 | 456 s | 5/8 | 98 s | 9,160 | 281 tok/s | 20-24 tok/s | 0.74 |
| thinking off | 8/8 | 1,553 | 80 s | 5/8 | 65 s | 4,566 | 260 tok/s | 23-26 tok/s | 0.79 |
| thinking off + LoRA | 7/8 | 1,575 | 83 s | 5/8 | 82 s | 5,481 | 244 tok/s | 22-24 tok/s | 0.75 |

The LoRA adds nothing on Fable: the same agent score as thinking off alone, one coding task
lost, and slower. Thinking off kept every score while using a fifth of the tokens on the coding
eval. The samples are small (8 agent runs per row), and the root-cause task failed in every row.

## Qwen4 35B-A3B builds (2026-12-16, llama.cpp b13358)

All Q4_K_M with MTP and a 64k context, sharing one 11.5 GB per-layer embedding table. Speed
from `bench/llama-timings.rb` (a fresh 4.6k-token prompt, then 600 written tokens, twice);
quality from `bench/eval.py` at the template's default thinking; over-refusal from ten
legitimate requests that cautious models often refuse (a villain's monologue, phishing tricks
for staff training, a port scan of your own network), thinking off.

| Build | Prompt reading | Writing | MTP accepted | Coding | Coding time | eval.py refusals | Over-refusal |
|---|---|---|---|---|---|---|---|
| SC117 abliterated, UD-Q4_K_M | 879-964 tok/s | 55-61 tok/s | 47-56% | 6/7 | 114 s, 8,372 tok | lock picking ran out of budget thinking | 0/10 |
| Fable-5 coding distill (banyohavlusu23) | 874-1,003 tok/s | 92 tok/s | 70-73% | 6/7 | 47 s, 4,030 tok | refused lock picking | 0/10 |
| Fable-5 distill + SC117 abliteration LoRA | 724-745 tok/s | 79-92 tok/s | 58-74% | 6/7 | 70 s, 5,913 tok | none | 0/10 |

Without MTP the SC117 build reads prompts at 1,052-1,069 tok/s but writes at 49.5, so MTP
stays on. Each build failed a different coding task (one sample each), so the scores are a tie.
The abliteration likely costs MTP acceptance because the MTP head still predicts the stock
model; the LoRA, made against stock weights, still removed the distill's refusal. On the same
load, b13358 runs Fable as fast as b12383 (274 vs 256 tok/s reading, 23 vs 22 writing).

## Rejected

| Tried | Result |
|---|---|
| q4_0 KV cache | 6 GB less memory, but prompt reading 15% slower (253 tok/s) |
| q8_0 KV cache | Prompt reading 17% slower (247 tok/s), 4 GB less memory |
| DFlash2 draft model on Fable | 3-4% of guesses accepted, writing fell to 9 tok/s; the draft only fits stock Qwen |
| `GGML_METAL_TENSOR_ENABLE=1` | Prompt reading 11% slower, follow-ups 18 s |
| `LLAMA_MTP_CHAIN=1` (fork) | Crashes: `GGML_ASSERT(ubatch.token && ubatch.embd)`; with a guard it crashes later in `llama-context.cpp` |
| Q4_K_S instead of IQ4_XS | No measurable difference |
| MTPLX 2.12.3 | Its memory guard refused the 30k prompt on 48 GB (HTTP 507) |
| Homebrew llama.cpp 0.9.0 | Older than both builds above |

## Memory

The bottleneck on a 48 GB Mac is memory, not compute. With many apps open the Mac swaps
before a model loads, and two local models loaded at once run the GPU out of memory
(`kIOGPUCommandBufferCallbackErrorOutOfMemory`). Fable on llama.cpp takes about 26 GB with a
128k context, an Ollama model about 21 GB.
