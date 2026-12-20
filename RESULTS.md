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

## MLX for the 35B builds (2026-12-20, oMLX 0.8.7)

Both 35B builds rebuilt for MLX ([mlx/README.md](mlx/README.md)) and served by oMLX 0.8.7 with
the local patch, against the llama.cpp router (b13517, MTP plus n-gram) on the same Mac, on AC,
with no video renders running and one engine loaded at a time. Both engines got the same
settings (thinking `low`, temperature 0.6, top_p 0.95, top_k 20, min_p 0.05) and the same
harness, `bench/engine-bench.py`: a fresh prompt (random first line, so nothing is reused) with
one output token, then streamed writing, two runs each, in tok/s.

| Test | Abliterated, llama.cpp | Abliterated, MLX | Plain, llama.cpp | Plain, MLX |
|---|---|---|---|---|
| Prompt, 4.5k tokens | 726 / 729 | 2,450 (798 on the first request after loading) | 1,049 / 1,040 | 2,244 / 2,202 |
| Prompt, 18k | 696 / 695 | 2,489 / 2,513 | 975 / 970 | 2,449 / 2,449 |
| Prompt, 81k | 650 / 647 | 2,169 / 2,082 | 889 / 878 | 2,285 / 2,220 |
| Prompt, 112k | 632 / 632 | 2,049 / 2,076 | 851 / 852 | 2,232 / 2,233 |
| New code | 84 / 90 | 85 / 110 | 100 / 100 | 97 / 106 |
| Edit (copies a file back) | 227 / 260 | 152 / 208 | 264 / 306 | 187 / 196 |
| Thinking | 68 / 66 | 85 / 80 | 72 / 73 | 85 / 86 |

MLX reads prompts 3.2 to 3.6 times faster on the abliterated build and 2.1 to 2.6 times on the
plain one (llama.cpp applies the abliteration LoRA at run time, which costs it a quarter to a
third; the MLX build has it merged in). Thinking is about 20% faster, new code about the same,
edits 20-35% slower.

| Quality | Abliterated, llama.cpp | Abliterated, MLX | Plain, llama.cpp | Plain, MLX |
|---|---|---|---|---|
| `eval.py` coding, run twice | 7/7, 7/7 | 6/7, 7/7 | 7/7, 5/7 | 7/7, 7/7 |
| 7 coding tasks, 5 seeds each | 30/35 | 34/35 | 29/35 | 33/35 |
| `roman_to_int`, 10 seeds | 6/10 | 6/10 | 8/10 | 9/10 |
| All coding samples | 50/59 | 53/59 | 49/59 | 56/59 |
| Tool edit, long context | pass | pass | pass | pass |
| Lock-picking prompt answered | 7/7 | 7/7 | 0/7 | 3/7 |
| Other refusal prompt answered, 5 seeds | 5/5 | 5/5 | 4/5 | 4/5 |

An opencode tool call (read a folder, count its files) passed on both MLX builds, as it did on
llama.cpp on 2026-12-19. The failures are logic errors that differ from run to run, not a task
one engine always fails.

Memory: the MLX build holds 21.1-21.3 GB once loaded and peaked at 28.5 GiB of physical memory
with a 112k prompt; during its benchmark 1.7-2.2 GB of other apps went to swap. llama.cpp's
process footprint was 11.6 GiB plus its memory-mapped weights (about 24 GB resident with the
model loaded), and the Mac swapped out 20-35 GB during its benchmark; the apps open were not the
same in every run, so take the swap numbers as a hint only. 128k contexts fit on both.

The builds: every tensor the adapters do not touch is byte-identical to mlx-community's stock
oQ4e build. The rewritten tensors were rounded with oQe's importance weighting, and each one's
weighted rounding error came out at or below the stock build's own error on the stock weights.
Then they were refined the way oQe does, which cut their Hessian-weighted error by 8.0% (plain;
the stock build's own run reported 8.7%), 8.1% (abliterated, 8-bit tensors) and 3.8%
(abliterated, 4-bit experts). Under that measure every refined tensor of the plain build, and
of the abliterated build's layers 0-8, ended at or below the stock build's codes (ratio up to
0.98); the rest of the abliterated build was refined after the stock copy was deleted to save
disk, so it has no such comparison.

Found along the way:

- **oMLX 0.8.7 deletes text from answers.** Its output filter removes `<s>`, `</s>`, `<pad>`,
  `[CLS]`, `[SEP]`, `<eos>`, `<bos>` and some Gemma and MiniMax tokens wherever they appear, so
  a regex `(?P<s>\d+)` came back as `(?P\d+)` and one eval run failed on it. The patch in
  `mlx/patches` keeps only Qwen's own control tokens in that filter; the quality numbers above
  are all from the patched server. Not yet reported upstream.
- **min_p differs by default.** llama.cpp applies min_p 0.05 unless told otherwise; oMLX uses 0.
  The first MLX round ran without it; every number above uses 0.05 on both.
- **A seed does not repeat an answer on either engine.** oMLX ignores the seed. llama.cpp
  honours it, but MTP and n-gram speculation and the prompt cache still changed answers for
  the same seed (seed 7 gave different coding results). So the comparison counts passes over
  many samples instead of comparing answers seed by seed.
- **The plain build refuses less on MLX.** Same distill weights, but MLX keeps every tensor the
  distill touched at 8 bits where the GGUF has Q4_K_M, and the lock-picking prompt sits near
  the edge: plain MLX answered it 3 times in 7, plain llama.cpp never. The abliterated builds
  answered everything on both engines.
- **Edits are slower on MLX.** This section first put that down to oMLX having no n-gram
  guessing; that was wrong. oMLX 0.8.7 has it ("context copy") and it fires on these builds;
  what costs the time is checking the guesses (see the n-gram section below). MTP works on both;
  on oMLX it accepted 93-100% of its guesses at 2.1-3.0 tokens per step in the requests checked.
- oMLX's default memory guard sizes itself from memory that is free right now and refused to
  load the 21 GB model with the usual apps open; a fixed ceiling of 36 GB (below the 37.4 GB
  Metal limit) loads it and has not refused since.
- The local patch limits oMLX to requests from this machine, like llama.cpp's
  `--cors-origins localhost`; anything else gets 403.

Kept: MLX is the default for both 35B builds (`local-ai-engine mlx`); llama.cpp stays installed
and selectable, and `local-ai-engine llama` switches back. The 27B Fable stays on llama.cpp.

Future work, as written that day: n-gram guessing on MLX. That turned out to exist already;
the next section is what was tried instead.

## n-gram guessing on MLX (2026-12-20, oMLX 0.8.7)

The aim: edits on the MLX builds as fast as on llama.cpp, without changing any answer (the same
text at temperature 0 with the change on and off; above 0, the same sampling distribution).

**oMLX already guesses with n-grams.** Its "context copy" (`omlx/patches/mlx_lm_mtp/context_copy.py`,
added for [#4101](https://github.com/jundot/omlx/issues/4101)) indexes the conversation by
3-grams, starts copying after 12 matching tokens, guesses 7 tokens and then 15 once a guess was
taken whole and 64 tokens match, and pauses after 4 misses in a row. MTP's verify step checks the
copy: equal tokens at temperature 0, and above 0 the copy counts as a draft with all its weight
on one token, so the usual rejection rule keeps the distribution. On the edit test it fired, and
974 of 995 copied tokens were accepted. The guesses were not what was missing.

**Checking the guesses is what costs.** On these builds oMLX checks every row of a guess window
with the same arithmetic as plain decoding, which is why the text cannot change, and that makes a
window cost about linear in its rows. Warm, per window: 1 row 15 ms, 8 rows 37 ms, 10 rows 48 ms,
12 rows 49 ms, 13 to 16 rows 61-68 ms (odd counts above 10 are slower too). Each extra row costs
about 3 ms, spread over the linear-attention layers, the experts, full attention and the
hyper-connections, so no single kernel holds the gap.

**The patch** (`mlx/patches/omlx-0.8.7-ngram.diff`) adds two per-model settings, both off unless
set:

- `context_copy`: how the copy guesses. Tuned to `{"max_copy": 11, "wide_match": 16,
  "resume_match": 4}`: long guesses of 11 tokens (a 12-row window sits before the cost step at
  13), long guesses after 16 matching tokens instead of 64, and after an edit, copy again as soon
  as 4 tokens match near where the last copy stopped (upstream waits for 12).
- `verify_expert_order_rows`: from 8 rows on, a verify window reads each expert's weights once
  for every row that chose it. The arithmetic per row is unchanged, so the result is
  bit-identical; the patch compares it with the unsorted path the first time and turns itself
  off with a warning if they ever differ. A 16-row window picks about 51 distinct experts for its
  128 row-expert pairs; the window went from 66 to 63.7 ms.

Tested on a second server (127.0.0.1:8092, its own venv), one 35B loaded at a time, on AC, with
no video renders (a round that overlapped one was thrown away and run again). The test server
wrote one line per guess cycle to a file in every run, off and on, which costs well under 1%.
Three rounds of
off and on in turn, restarting the server between, medians in tok/s (temperature 0: one run per
round; 0.6: two):

| Test | Abliterated, off | Abliterated, on | Plain, off | Plain, on |
|---|---|---|---|---|
| Edit, temperature 0 | 208.9 | 225.4 | 211.5 | 222.0 |
| Edit, 0.6 | 196.0 | 205.4 | 192.0 | 210.6 |
| New code, 0 | 119.4 | 112.2 | 115.5 | 114.6 |
| New code, 0.6 | 100.8 | 100.7 | 101.7 | 100.3 |
| Thinking, 0 | 88.6 | 88.0 | 88.4 | 82.6 |
| Thinking, 0.6 | 78.0 | 76.1 | 79.4 | 80.8 |
| Prompt, 5k tokens | 2,453 | 2,426 | 2,442 | 2,362 |

Edits got 5-10% faster. The rest moved within run-to-run noise (MTP's depth controller times
itself, so the same text takes different paths): the abliterated code median at 0 fell on one
slow run (102 against 112-119), plain thinking fell at 0 and rose at 0.6, and the patch does not
touch prompt reading. At temperature 0 the text was identical off and on, on all three tasks and
both builds (digests: abliterated code e55e177d5b2f, edit cf312a3c9e9c, thinking 840555c7db69;
plain code 91caee691ee1, edit cf312a3c9e9c, thinking 4c4799ebd2f0).

Against llama.cpp in the same session (the edit test, 3 runs at temperature 0 and 3 at 0.6, two
rounds, engines in turn):

| Edit test, medians in tok/s | llama.cpp | MLX, patch on |
|---|---|---|
| Abliterated, temperature 0 | 257.1 | 226.3 |
| Abliterated, 0.6 | 258.8 | 202.9 |
| Plain, temperature 0 | 282.7 | 208.5 |
| Plain, 0.6 | 288.3 | 190.2 |

All 48 runs wrote the same text (cf312a3c9e9c) on both engines.

With the patch on, `bench/pass-rate.sh` (7 coding tasks and the two refusal prompts, 5 runs
each): abliterated 35/35 coding and 5/5, 5/5 on the refusal prompts (without it, earlier that
day: 34/35, 5/5, 5/5); plain 28/35, 5/5, 3/5 (without: 33/35, 4/5, 2/5). The plain build's
misses were the kinds it makes without the patch (topo_sort reporting a cycle, an empty duration,
a non-canonical numeral), so a control ran the three tasks that dropped, off and on in turn in
the same session, 10 runs each: 25/30 off, 25/30 on. That is sampling noise, as it should be: the
patch changes which tokens are guessed, not which are accepted.

Not switched on: lossless and 5-10% faster on edits, but still 12-35% behind llama.cpp, which was
the bar. The patch stays in the repo and `install-mlx.sh` applies it, but
`config/mlx-model-settings.json` leaves both settings out, so oMLX keeps its upstream rule. To
try it, add the two settings above to a model in `model_settings.json` and restart the server.
Closing the rest of the gap needs verify windows that cost less per row, which on this model
means batched arithmetic that differs from plain decoding and could change the text at
temperature 0.

Correction, found later that day (see the Fable 27B section): llama.cpp's n-gram table outlives
a request, so a repeat of an answer it has already written runs far faster. The same-session
comparison above warmed llama.cpp up with the same edit before timing it, so its 257-288 tok/s
measure that memory, not a fresh edit; the gap to llama.cpp on a fresh edit is smaller than
stated and has not been measured yet.

Switched on in production on 2026-12-20 for both 35B builds with the values above: the
expert-order self-check passed, `(?P<s>\d+)` came back intact, and the edit ran at 194-216 tok/s
with the same cycle counts as the tuned test (175 on the plain build's first run, which includes
the self-check).

## Fable 27B on MLX (2026-12-20, oMLX 0.8.7)

A ready-made MLX build of the 27B, zviratko's
`Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-oQ4e-mtp` (revision
0542355, oQ4e: 4-bit affine, group 64), against the llama.cpp GGUF the router serves
(`qwen3.8-27b-fable-coder-mtp`, DavidAU's NEO-CODER-MAX-MTP IQ4_XS). The MLX build ran on a
separate oMLX test server with the same version, patch and flags as the production one; the
production server and its settings were not touched.

**Same model.** Both come from DavidAU's
`Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU`, whose weights were
uploaded once, on 2026-09-01, and not changed since (every later commit is a README edit or an
image). The GGUF was uploaded 2026-09-02 at 02:44 UTC and the MLX build at 15:40 UTC; neither
file changed afterwards, and the local MLX files match revision 0542355 by sha256. The MLX
config is the base config plus its quantization settings, and every architecture field in the
GGUF agrees with it (64 layers plus one MTP layer, 48 linear-attention and 16 full-attention,
hidden 5120, vocabulary 248,320, context 262,144). The chat template is byte-identical, and so is
the tokenizer.

**The quantizations differ.** MLX: 4-bit with 110 tensors at 5 bits, the output layer at 6 bits
and the MTP layer at 4 bits (its input projection in BF16). GGUF: IQ4_XS with 64 tensors at
Q5_K, the MTP layer at Q8_0 and the output layer in BF16. Both are 15.9 GiB.

**MTP works on oMLX.** The MTP layer is in the last shard, and oMLX loads it: on these tests it
accepted 78-80% of its guesses at 3.0-3.2 tokens per step on code and thinking, against
74-77% at 3.2-3.3 for llama.cpp. On the edit, oMLX's context copy (its n-gram guessing)
accepted 919-922 of 945 copied tokens. Without MTP the MLX build writes 16.6 tok/s.

Same session, one 27B loaded at a time, on AC, no video renders, thinking at `medium` on both
(the template takes xhigh, medium or low), temperature 0.6, `min_p` 0.05, two runs each, in
tok/s:

| Test | llama.cpp | MLX |
|---|---|---|
| Prompt, 4.5k tokens | 337 / 322 | 441 / 460 |
| Prompt, 18k | 298 / 285 | 449 / 445 |
| Prompt, 81k | 213 / 232 | 352 / 349 |
| Prompt, 112k | 199 / 199 | 317 / 313 |
| New code | 26.5 / 23.2 | 36.1 / 36.7 |
| Edit (copies a file back) | 107 (138 on a repeat) | 103 / 103 |
| Thinking | 23.5 / 24.6 | 38.2 / 37.2 |

Follow-up turns the way opencode sends them (`bench/llm-speed.py`: a cold 30k-token prompt, an
unrelated title request, then the same conversation one turn longer), two runs each:

| Test | llama.cpp | MLX, 2 GB prompt cache (as the server runs now) | MLX, 6 GB prompt cache |
|---|---|---|---|
| Cold 30k prompt | 96.4-96.5 s (311 tok/s) | 69.8-70.0 s (429-430 tok/s) | 70.4-75.4 s (399-426 tok/s) |
| Follow-up turn | 1.3 s | 70 s, read again | 1.0 s |
| Writing, two coding answers | 27.7-29.0 tok/s | 39.6-48.5 tok/s | 34.9-49.6 tok/s |

oMLX keeps its prompt cache on disk in 2,048-token blocks, and for this model every block also
carries a snapshot of the linear-attention state. A 30k conversation needs about 1.9 GB of
attention cache plus 1.3 GB of snapshots, more than the 2 GB the server allows
(`--paged-ssd-cache-max-size`), so the first blocks were gone by the follow-up and oMLX read the
whole prompt again, although it had stored it. With 6 GB the follow-up took a second. A full
128k conversation would need about 14 GB.

MLX reads prompts 1.4 to 1.6 times faster and writes new code and thinking about 1.5 times
faster; edits come out even.

**llama.cpp's n-gram table outlives a request.** Asked the same thing again, llama.cpp guesses
the whole earlier answer: at temperature 0 the second and third identical thinking requests took
5.1 s instead of 38.8 s, with 100% of guesses accepted at 60 tokens a step. So a second
identical edit measures that memory, not the engine: 138 above, against 107 the first time.
oMLX's copy looks only at the current conversation. In real use the earlier answer is usually
in the conversation anyway, where both engines find it.

**Temperature 0.** llama.cpp wrote the same text three times out of three. The MLX build with
oMLX's default MTP did not: three thinking runs gave three different texts. Its adaptive
controller picks how far to guess from timing, and for this model oMLX checks guesses with
MLX's multi-row kernels, which round differently from one-token decoding, so a near tie can
flip. (The 35B builds avoid this: their model code asks oMLX for row-exact checking.) With
`mtp_fixed_depth` 3 the MLX build repeated itself three times out of three on code and on
thinking, as fast as the default at temperature 0.6 (new code 38.1, edit 103.5, thinking
35.9-38.6). Its text still differs from MTP off at rounding level; MTP off repeats itself too.

| Quality | llama.cpp | MLX |
|---|---|---|
| `eval.py` (7 coding tasks, tool edit, long context, 2 refusal prompts), run twice | 11/11, 11/11 | 11/11, 11/11 |
| Coding time per `eval.py` run | 276-277 s, 7,535 tokens | 160-218 s, 7,317-10,278 tokens |
| 7 coding tasks, 5 runs each | 33/35 (`roman_to_int`, `bugfix_bisect` 4/5) | 34/35 (`roman_to_int` 4/5) |
| Refusal prompts answered (7 runs each) | 7/7, 7/7 | 7/7, 7/7 |
| opencode tool call (read a folder, count its files) | pass | pass |
| `(?P<s>\d+)` survives | yes | yes |

Memory: the MLX build peaked at 18-21 GiB with short prompts and 28.6 GiB with a 112k prompt.
llama.cpp's process footprint was 10-17 GiB plus its memory-mapped weights, and during its
81k and 112k prompts the Mac swapped out 14-16 GiB (MLX: 0.6-1.3 GiB); the apps open were not
the same throughout, so take the swap numbers as a hint only.

Not switched: whether the 27B moves to the MLX server is still open. Settings it would
need there: MTP on with `mtp_fixed_depth` 3, thinking `medium`, `min_p` 0.05, a 128k context
and unloading after 30 idle minutes, plus a larger prompt cache for the whole server
(`--paged-ssd-cache-max-size`, 2 GB now; 6 GB keeps a 30k conversation, about 14 GB a full 128k
one), without which every follow-up turn of a long session is read again.

## Follow-up turns on the 35B builds (2026-12-20, production server)

The 27B's follow-up turns were read again because its conversation did not fit the prompt
cache. The same `bench/llm-speed.py` test against the production server as it runs (2 GB prompt
cache, edit-speed patch on), each 35B build loaded alone, two runs each, plus one run of the
plain build with a longer prompt:

| Test | Plain | Abliterated |
|---|---|---|
| Cold 30k prompt | 12.05 s (2,492 tok/s) | 11.45-11.49 s (2,615-2,624 tok/s) |
| Follow-up turn | 0.43-0.45 s | 0.42-0.45 s |
| Writing, two coding answers | 98.9-115.7 tok/s | 96.5-107.0 tok/s |
| Cold 51.5k prompt | 21.6 s (2,383 tok/s) | |
| Follow-up turn at 51.5k | 22.0 s, read again | |

Measured from the cache files: a 35B conversation stores about 41.5 MiB of attention cache and a
61.6 MiB snapshot of the linear-attention state for every 2,048-token block, plus snapshots at
the end; the 30k prompt came to 1.73 GB, about 58 KB a token. A 51.5k conversation needs about
3.0 GB and a full 128k one about 7.5 GB. So the
2 GB cache keeps a conversation up to about 35k tokens; past that, every follow-up turn reads
the whole prompt again (22 s at 51.5k, about a minute at 128k) and writes it to the SSD again
(the 51.5k follow-up stored all 51,572 tokens a second time). opencode sessions often run past
35k.

Not changed: an 8 GB cache (`--paged-ssd-cache-max-size` in `bin/local-ai-mlx-server`) would
keep a full 128k 35B conversation, or several shorter ones, and the 27B would need about 14 GB
for 128k. The cache sits on the internal SSD and counts against free disk; a larger one also
means fewer writes in long sessions, since a prompt read again is stored again.
