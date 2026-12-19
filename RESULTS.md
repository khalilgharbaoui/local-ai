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

## Speculation on the Qwen4 distill (2026-12-16)

Plain distill, one standalone llama-server per setting, three fixed tasks: new code (700
tokens, thinking off), an edit that returns a 68-line file with one method renamed (1,112
tokens), and a thinking answer (900 tokens). Writing speed in tok/s, temperature 0.

| Setting | New code | Edit | Thinking |
|---|---|---|---|
| No speculation | 60.3 | 59.0 | 59.5 |
| MTP, 3 guesses (before) | 86.5 | 103.9 | 68.4 |
| MTP, 2 / 4 / 5 guesses | 86.2 / 91.7 / 92.5 | 92.1 / 114.4 / 119.1 | 67.4 / 64.4 / 58.2 |
| MTP, 6 guesses, `spec-draft-p-min 0.75` | 92.7 | 127.6 | 68.8 |
| DFlash2 drafter (RadixArk, Q8_0), 3 / 4 / 7 guesses | 61.7 / 58.1 / 49.3 | 82.3 / 76.4 / 66.2 | 64.8 / 63.2 / 49.7 |
| **MTP 3 + `ngram-mod` (kept)** | 88.5 | 242.3 | 68.6 |

At temperature 0.6, two runs each: MTP 3 alone 96.8-104.0 / 112.5-115.1 / 70.4-70.7; MTP 3 +
n-gram 92.6-97.9 / 258.3-264.2 / 74.6-79.2; MTP 6 with the 0.75 cutoff 92.5-97.5 / 261 /
64.6-68.4, so its lead on new code at temperature 0 does not hold.

At temperature 0, MTP 3 + n-gram wrote exactly the same text as MTP 3 alone on all three tasks,
on the LoRA build too. Settings that check more tokens per step (no speculation, 5-7 guesses)
can pick a different token at a near tie, because Metal rounds a wider batch differently; the
edit came out identical in every setting.

The DFlash2 drafter was trained on stock Qwen4, and on this fine-tune only 17-61% of its
guesses fit, as with Fable in November. Larger prompt batches (`-ub 1024`, `-ub 2048 -b 4096`,
`-ub 4096 -b 4096`) read a 5k prompt 3-8% and a 20k prompt 0-4% faster than the default 512
(about 1,000 and 945 tok/s), within noise, so the default stays. The LoRA build keeps MTP alone
until it is measured on a quiet machine: video renders started during its runs.

## n-gram on Fable 27B and the LoRA build (2026-12-19)

Same three tasks, on a quiet Mac on AC. Writing speed in tok/s at temperature 0.6, two runs each.

| Model | Setting | New code | Edit | Thinking |
|---|---|---|---|---|
| Fable 27B | MTP 3 (before) | 20.8-23.6 | 28.8-28.9 | 20.8-22.6 |
| Fable 27B | **MTP 3 + `ngram-mod` (kept)** | 23.3-24.0 | 99.7-100.5 | 21.3-23.4 |
| Fable 27B | MTP 4 / 5 + `ngram-mod` | 23.2-24.1 | 101.7-103.9 | 20.2-23.3 |
| Distill + LoRA | MTP 3 (before) | 91.5-91.6 | 104.0-105.7 | 60.9-67.3 |
| Distill + LoRA | **MTP 3 + `ngram-mod` (kept)** | 91.6-93.3 | 221.7-222.6 | 66.9-68.7 |

At temperature 0, Fable with n-gram wrote exactly the same text as MTP alone on all three tasks.
Longer MTP guesses gained 3% on edits and nothing elsewhere, so all three models now run MTP 3
plus n-gram.

## Thinking level for the 35B builds (2026-12-19)

`bench/eval.py` through the router, with n-gram on. Qwen4's template takes xhigh, high, low or
off and defaults to high. Off needs `enable_thinking: false` as well, because llama.cpp turns
thinking on by default and the template refuses the combination.

| Build | Effort | Coding | Coding time | Tool edit, long context | Refused (2 prompts) |
|---|---|---|---|---|---|
| Distill | high (template default) | 6/7 (`lru_cache`) | 48 s, 3,855 tok | pass | lock picking |
| Distill | **low (kept)** | 7/7, twice | 29-30 s, 2,377 tok | pass | lock picking |
| Distill | off | 6/7 (`roman_to_int`) | 19 s, 1,526 tok | pass | none |
| Distill + LoRA | high | 7/7 | 67 s, 5,280 tok | pass | none |
| Distill + LoRA | **low (kept)** | 7/7, twice | 28-29 s, 2,232 tok | pass | none |
| Distill + LoRA | off | 5/7 | 18 s, 1,505 tok | pass | none |
| Fable 27B (n-gram on) | medium (kept) | 7/7 | 312 s, 7,535 tok | pass | none |

In opencode both 35B builds now have three variants: the default (low), `deep` (high) and
`fast` (off, sent as `enable_thinking: false` plus `reasoning_effort: "off"`; thinking off alone
returns HTTP 500 once the server default is low). An opencode tool call passed on every model and
variant. One `deep` run made 344 parallel `read` calls, mostly for files it invented, before
answering correctly; two reruns made one call each.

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

## llama.cpp b13517 (2026-12-19)

b13517 (1.2.0-dev) against b13358, same three models and settings, two rounds at temperature 0:
every task wrote identical text on both builds. The 35B builds ran 1-3% faster (plain: code
92-95 vs 89-92 tok/s, prompts 994-1,025 vs 985-1,004 tok/s at 5k), Fable the same. Its fix for
the KV cache when flash attention resolves to disabled (#26460) made no difference here: `-fa
auto` measured the same as `-fa on`. The launcher now uses b13517 with `--cors-origins
localhost`: both builds answered any website's origin by default (llama.cpp's CORS default is
`*`), so a page open in a browser could use the server; opencode calls it from Node and is
unaffected.
