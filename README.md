# local-ai

A local coding model for [opencode](https://opencode.ai) on an Apple Silicon Mac. A llama.cpp
server starts at login, loads the model when a request arrives, unloads it after 30 idle minutes,
and keeps the Mac awake only while a model is loaded. Ollama serves two more models next to it.
The Qwen4 35B models also run on MLX ([oMLX](https://github.com/jundot/omlx)), which reads
prompts about three times faster; it is their default since 2026-12-20, and llama.cpp stays one
command away ([MLX for the 35B models](#mlx-for-the-35b-models)).

Measured on a MacBook Pro M5 Pro with 48 GB. [RESULTS.md](RESULTS.md) lists what was tried and
what each setting did.

| Model | Engine | Prompt reading | Writing | Coding eval |
|---|---|---|---|---|
| Qwen3.8 27B Fable Coder, IQ4_XS + MTP + n-gram, medium thinking | llama.cpp 1.1.1 | 274 tok/s | 23-24 tok/s, edits 100 | 7/7 |
| Qwen3.8 27B Fable Coder, NVFP4 | Ollama (MLX) | 338 tok/s | 22-25 tok/s | 7/7 |
| Qwen3.8 27B stock, NVFP4 + DFlash2 | Ollama (MLX) | 416 tok/s | 30-35 tok/s | 5/7 (measured on llama.cpp) |
| Qwen4 35B-A3B Fable-5 distill, Q4_K_M + MTP + n-gram, low thinking, 128k | llama.cpp 1.1.1 | about 1,000 tok/s (5k prompt) | 93-98 tok/s, edits 260 | 7/7 |
| The same distill + abliteration LoRA | llama.cpp 1.1.1 | 724-745 tok/s (4.6k prompt) | 92-93 tok/s, edits 222 | 7/7 |
| Qwen4 35B-A3B Fable-5 distill, MLX oQ4e + MTP, low thinking, 128k | oMLX 0.8.8 (patched) | 2,100-2,770 tok/s (4.5k-112k prompt) | 86-105 tok/s, edits 194-216 | 7/7 and 6/7 |
| The same distill, abliterated, MLX oQ4e + MTP | oMLX 0.8.8 (patched) | 2,170-2,680 tok/s (4.5k-112k prompt) | 99-110 tok/s, edits 203-215 | 7/7, twice |

Every model guesses ahead twice: with its own MTP head, and with n-grams of text already in the
conversation (`spec-type = draft-mtp,ngram-mod` on llama.cpp, "context copy" on oMLX). The full
model checks every guess, so the
answers do not change (at temperature 0 the text was identical), but edits that copy code back
run two to three and a half times faster. Qwen4 is a mixture of experts with about 3B parameters
active per token, which is why it writes about four times faster than the 27B. The 35B builds
think at `low`: 7/7 on the coding eval, twice, in half the time of the template's default
`high`. The distill's GGUF leaves out Qwen4's per-layer embedding table, so `ple =` points at
unsloth's shard 2, which llama.cpp keeps in system memory: with the model loaded, about 24 GB is
resident and 2 GB private (2026-12-16, 2026-12-19).

## Requirements

- An Apple Silicon Mac with 48 GB of memory or more. The model needs about 26 GB.
- Xcode, and Homebrew with `cmake` and `hf` (`brew install cmake hf`).
- About 20 GB of free disk for the model, plus 21 GB per Ollama model.
- For MLX: macOS 15 or later, `uv` (`brew install uv`), and about 42 GB of disk for both 35B
  builds (they share most of their blocks), plus up to 8 GB for the prompt cache.

## Install

```bash
git clone https://github.com/khalilgharbaoui/local-ai ~/code/local-ai
cd ~/code/local-ai
./install.sh
```

`install.sh` builds llama.cpp 1.1.1 (b13358) with Metal, links `local-ai-server` and `local-ai-logs`
into `~/.local/bin`, downloads the model and writes `~/.config/local-ai/models.ini`, then starts
the launch agent `com.<you>.local-ai-server`. Run it again after a change; every step skips what
is already done. `./install.sh --no-service` skips the launch agent, so you start
`local-ai-server` by hand.

Check that it answers. The first request loads the model, which takes about 20 seconds:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-fable-coder-mtp","messages":[{"role":"user","content":"Say ok."}]}'
```

## Use it in opencode

Add the providers from [opencode/provider.json](opencode/provider.json) to the `provider`
section of `~/.config/opencode/opencode.json`, then restart opencode. The models show up under
"Local (llama.cpp)", "Local (MLX)" and "Local (Ollama)" in the model picker. Leave out `mlx`
if you did not install it.

Fable's `fast` variant turns thinking off for that request (`chat_template_kwargs:
{"enable_thinking": false}`). It kept every score in [RESULTS.md](RESULTS.md) at a fraction
of the time; keep the default for harder work.

Two 27B models loaded at once run a 48 GB Mac's GPU out of memory, so also load the plugin in
[opencode-plugin/](opencode-plugin/index.js). It works in opencode 1.x and 2.x:

```json
"plugin": ["file:///path/to/local-ai/opencode-plugin"]
```

- Before each request to a local model it unloads every other local chat model, on llama.cpp,
  oMLX and Ollama, and waits until the memory is free. A switch takes about half a second on
  top of loading the new model.
- It adds every model the llama.cpp router reports to the `local` provider, so a new section
  in `models.ini` shows up in the picker (after an opencode restart) without editing
  `opencode.json`. Models you define yourself keep your settings. On 1.x it does the same for
  Ollama; opencode 2.x lists Ollama's models by itself.
- It gives the agent a `local_ai_status` tool: which models are loaded, plus the latest server
  events and errors. Ask "show the local AI logs".

The provider ids default to `local`, `mlx` and `ollama`; `LOCAL_AI_PROVIDER`,
`LOCAL_AI_MLX_PROVIDER` and `LOCAL_AI_OLLAMA_PROVIDER` change them.

## MLX for the 35B models

The two Qwen4 35B builds (the Fable-5 distill, plain and abliterated) also run on
[oMLX](https://github.com/jundot/omlx), an MLX server, as their own MLX builds. On an M5 Pro
oMLX reads prompts 2.1 to 3.6 times faster than llama.cpp and writes new code and thinking
about as fast or faster, with the same or better coding scores ([RESULTS.md](RESULTS.md),
2026-12-20). The MLX build is the `local` agent's default; llama.cpp stays installed and in the
model picker, and one command switches the agent back.

| | MLX (oMLX) | llama.cpp |
|---|---|---|
| Reading a prompt (4.5k to 112k tokens) | 2,050-2,510 tok/s | 630-1,050 tok/s |
| New code, thinking | 85-110 tok/s | 66-100 tok/s |
| Edits that copy code back | 190-225 tok/s with the edit-speed patch (on since 2026-12-20); 150-215 without | 230-310 tok/s |
| Memory with the model loaded | 21 GB, 28 GB at a 112k prompt | about 24 GB resident |
| Same answer for the same seed | no (oMLX ignores the seed) | no (speculation and the prompt cache change it) |

The MLX column was measured on oMLX 0.8.7. On 0.8.8 (since 2026-12-22) prompts read as fast and
writing came out within about 1% when the two versions wrote the same text at temperature 0, so
the comparison stands; llama.cpp was not measured again ([RESULTS.md](RESULTS.md), oMLX 0.8.8).

### Install

After `./install.sh`:

```bash
./install-mlx.sh
```

It creates a Python venv in `~/.local/share/local-ai/mlx-venv`, installs oMLX 0.8.8 from its
release wheel (checked by sha256), applies [the local patch](mlx/patches/omlx-0.8.8-local.diff),
writes the model settings to `~/.local/share/local-ai/omlx-home/model_settings.json`, links
`local-ai-mlx-server` and `local-ai-engine` into `~/.local/bin`, and starts the launch agent
`com.<you>.local-ai-mlx` on 127.0.0.1:8091. `./install-mlx.sh --no-service` skips the launch
agent. Nobody publishes these MLX builds, so build them once from the published weights:
[mlx/README.md](mlx/README.md) (about 1.5 hours). Then add the `mlx` provider to opencode and
make it the agent's default:

```bash
local-ai-engine mlx
```

### Switching engines

```bash
local-ai-engine status   # which engine the local agent uses, and what each server has loaded
local-ai-engine llama    # back to llama.cpp
local-ai-engine mlx      # MLX again
```

`local-ai-engine` rewrites the `model:` line of `~/.config/opencode/agents/local.md` (the
previous file stays as `local.md.bak-local-ai-engine`) and unloads the 35B on the engine you
leave. Restart opencode, or pick the agent again, to use the new default. Both providers stay in
the model picker either way, so anyone can pick either build for a session.

**Memory rule: never have a 35B model loaded on both engines at once.** Two 21-24 GB models do
not fit a 48 GB Mac next to the usual apps. `local-ai-engine` unloads on every switch and the
opencode plugin unloads every other local model before each request; from curl or a script,
check `local-ai-engine status` first. The 27B Fable stays on llama.cpp.

### The patches, and what is exposed

`install-mlx.sh` applies two patches from `mlx/patches`, in this order, and stops with an error
if either no longer applies.

[The local patch](mlx/patches/omlx-0.8.8-local.diff) limits the server to local requests when
`cors_origins` is `["localhost"]`, as llama.cpp does with `--cors-origins localhost`; the
launcher writes that into oMLX's `settings.json`. `local-ai-mlx-server` refuses to start
without it. Up to oMLX 0.8.7 it also stopped oMLX deleting the text `<s>`, `</s>`, `<pad>` and
similar from answers, which broke code (`(?P<s>\d+)` came back as `(?P\d+)`); 0.8.8 fixed that
upstream, so that half is gone.

[The edit-speed patch](mlx/patches/omlx-0.8.8-ngram.diff) is on for both 35B builds since
2026-12-20 (`config/mlx-model-settings.json` sets `context_copy` to `{"max_copy": 11,
"wide_match": 16, "resume_match": 4}` and `verify_expert_order_rows` to 8), is off for any model
whose settings leave them out, and changes no answer either way. oMLX already guesses with
n-grams: its "context copy" proposes text from earlier in the conversation and MTP's verify step
checks it, the same idea as llama.cpp's `ngram-mod`. The patch adds two per-model settings for it:

| Setting | Off (upstream) | Meaning |
|---|---|---|
| `context_copy` | not set | How the copy guesses: `max_copy` (longest guess, 2-15, upstream 15), `narrow_copy` (first guess, 2 to `max_copy`, upstream 7), `enter_match` (matching tokens before a copy starts, 3-64, upstream 12), `wide_match` (matching tokens before a long guess, 3-64, upstream 64 with MTP), `resume_match` (tokens that must match to rejoin the source right after an edit, 0 = never, otherwise 3-64), `resume_window` (how many tokens past the last copy point to look, upstream 64). Unknown keys are refused and the upstream rule is used |
| `verify_expert_order_rows` | not set | From this many rows, a verify window reads each expert's weights once for all rows that picked it, in the same arithmetic order, so the result is bit-identical; checked against the unsorted path on first use and switched off with a warning if it ever differs |

[RESULTS.md](RESULTS.md) (2026-12-20, n-gram section) has the values tried and what they gained.
`python -I mlx/patches/check-ngram-patch.py`, run with the venv's Python, checks the patch.

The prompt cache sits on the SSD (`--paged-ssd-cache-max-size` in `local-ai-mlx-server`) and
holds 8 GB since 2026-12-22. A 35B conversation takes about 58 KB a token, so a full 128k one
(about 7.5 GB) stays cached and its follow-up turns are not read again: at 51.5k tokens a
follow-up takes 0.7-0.9 s, against 22 s with the earlier 2 GB. The cache counts against free disk.

The server listens on 127.0.0.1 only, on one port, with no web UI (`--headless`). Its admin API
needs a key and none is set, so it answers 401. oMLX also creates `~/.omlx/bin`, a symlink for
its cluster mode, which is not used here.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `LOCAL_AI_MLX_PORT` | `8091` | Port of the OpenAI-compatible API |
| `LOCAL_AI_MLX_MEMORY_GB` | `36` | oMLX's memory guard ceiling; its automatic one refused the model with the usual apps open |
| `LOCAL_AI_MLX_HOME` | `~/.local/share/local-ai/omlx-home` | oMLX's settings, model settings and caches |
| `LOCAL_AI_MLX_MODELS` | `~/.cache/local-ai/mlx` | One folder per MLX model |

Per-model settings are in `model_settings.json` in `LOCAL_AI_MLX_HOME`: thinking at `low`,
`min_p` 0.05 (llama.cpp's default; oMLX's is 0, so without it the two engines sample
differently), MTP on, the per-layer embedding table read from disk, a 128k context, and unloading
after 30 idle minutes. Logs: `local-ai-logs --mlx` (same options as below).

## Logs

```bash
local-ai-logs        # last 200 lines
local-ai-logs 1000   # last 1000 lines
local-ai-logs -e     # only warnings, errors and start and keep-awake events
local-ai-logs -f     # follow live
```

Logs live in `~/Library/Logs/local-ai-server/`. They rotate at 10 MB with 5 old files kept, so
they never use more than about 60 MB.

## Settings

Set these in the launch agent's `EnvironmentVariables`, or before `local-ai-server` when you run
it by hand.

| Variable | Default | Meaning |
|---|---|---|
| `LOCAL_AI_PORT` | `8090` | Port of the OpenAI-compatible API |
| `LOCAL_AI_IDLE_SECONDS` | `1800` | Unload the model after this long without requests; `0` keeps it loaded |
| `LOCAL_AI_CACHE_GB` | `8` | Memory for cached prompts, so follow-up turns skip rereading |
| `LOCAL_AI_LLAMA` | upstream build | Path to another `llama-server` |

Model settings (the thinking level, the MTP draft) are in `~/.config/local-ai/models.ini`.

## Ollama models

Ollama runs its own service. These settings measured best; they go into Homebrew's launch agent:

```bash
plist=~/Library/LaunchAgents/homebrew.mxcl.ollama.plist   # or sh.brew.ollama.plist
plutil -replace EnvironmentVariables.OLLAMA_CONTEXT_LENGTH -string 131072 "$plist"
plutil -replace EnvironmentVariables.OLLAMA_KEEP_ALIVE -string 5m "$plist"
plutil -replace EnvironmentVariables.OLLAMA_FLASH_ATTENTION -string 1 "$plist"
plutil -replace EnvironmentVariables.OLLAMA_KV_CACHE_TYPE -string q8_0 "$plist"
brew services restart ollama
```

The stock model: `ollama pull qwen3.8:27b-dflash2-nvfp4`. Fable in Ollama:
`scripts/ollama-import-fable.sh`, which downloads the full weights (51 GB), converts them to
NVFP4 and deletes the download.

Or skip the 51 GB download and pull the published build:
`ollama pull kaygeee/fable-coder:27b-nvfp4`
([ollama.com/kaygeee/fable-coder](https://ollama.com/kaygeee/fable-coder)).

To publish your own build so you can pull it on other machines: `ollama signin`, then
`scripts/ollama-push-fable.sh <your ollama.com username>`. It attaches the Apache 2.0 license
and the credits to the model. Elsewhere: `ollama pull <username>/fable-coder:27b-nvfp4`.

## On battery

macOS Low Power Mode makes a 27B model about three times slower. `local-ai-server` warns about
it at start. To keep full speed on battery: `sudo pmset -b powermode 0`.

## Benchmarks

```bash
python3 -I bench/llm-speed.py http://127.0.0.1:8090/v1 qwen3.8-27b-fable-coder-mtp my-label
python3 -I bench/eval.py results/ qwen3.8-27b-fable-coder-mtp
```

`llm-speed.py` measures a cold 30k-token prompt, a follow-up turn after a title request (as
opencode sends one) and writing speed, the same way for any OpenAI-compatible server.
`eval.py` runs 7 coding tasks with tests, a tool edit, a long-context lookup and two refusal
checks. `EVAL_BASE` points it at another server and `EVAL_EFFORT` sets the thinking level.

The engine comparison in RESULTS.md (2026-12-20) used three more, the same way on both servers:

```bash
python3 -I bench/engine-bench.py http://127.0.0.1:8091/v1 <model> my-label results/my-label.jsonl
bench/quality-round.sh http://127.0.0.1:8091 <model> my-label   # the <s> check, eval.py twice, roman_to_int 10 times
bench/pass-rate.sh http://127.0.0.1:8091 <model> my-label 5     # every coding task and refusal prompt, 5 seeds
```

`engine-bench.py` reads fresh prompts of 5k to 125k tokens and times new code, an edit and a
thinking answer. Results go to `results/`, which git ignores.

## Uninstall

```bash
launchctl bootout gui/$(id -u)/com.$(id -un).local-ai-server
rm ~/Library/LaunchAgents/com.$(id -un).local-ai-server.plist ~/.local/bin/local-ai-server ~/.local/bin/local-ai-logs
```

MLX only (switch the agent back first with `local-ai-engine llama`):

```bash
launchctl bootout gui/$(id -u)/com.$(id -un).local-ai-mlx
rm ~/Library/LaunchAgents/com.$(id -un).local-ai-mlx.plist ~/.local/bin/local-ai-mlx-server ~/.local/bin/local-ai-engine
rm -r ~/.local/share/local-ai/mlx-venv ~/.local/share/local-ai/omlx-home ~/.omlx   # and the models in ~/.cache/local-ai/mlx
```

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [Ollama](https://ollama.com)
- [oMLX](https://github.com/jundot/omlx) (Apache 2.0); the MLX builds start from
  [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
- Qwen4 35B-A3B: [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0); the Fable-5
  coding distill: [banyohavlusu23](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF);
  the abliteration LoRA: [SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- Fable Coder: [DavidAU](https://huggingface.co/DavidAU) and Nightmedia, built on
  [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B); both Apache 2.0

The scripts in this repo are MIT licensed.
