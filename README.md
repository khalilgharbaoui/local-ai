# local-ai

A local coding model for [opencode](https://opencode.ai) on an Apple Silicon Mac. A llama.cpp
server starts at login, loads the model when a request arrives, unloads it after 30 idle minutes,
and keeps the Mac awake only while a model is loaded. Ollama serves two more models next to it.

Measured on a MacBook Pro M5 Pro with 48 GB. [RESULTS.md](RESULTS.md) lists what was tried and
what each setting did.

| Model | Engine | Prompt reading | Writing | Coding eval |
|---|---|---|---|---|
| Qwen3.8 27B Fable Coder, IQ4_XS + MTP + n-gram, medium thinking | llama.cpp 1.1.1 | 274 tok/s | 23-24 tok/s, edits 100 | 7/7 |
| Qwen3.8 27B Fable Coder, NVFP4 | Ollama (MLX) | 338 tok/s | 22-25 tok/s | 7/7 |
| Qwen3.8 27B stock, NVFP4 + DFlash2 | Ollama (MLX) | 416 tok/s | 30-35 tok/s | 5/7 (measured on llama.cpp) |
| Qwen4 35B-A3B Fable-5 distill, Q4_K_M + MTP + n-gram, low thinking, 128k | llama.cpp 1.1.1 | about 1,000 tok/s (5k prompt) | 93-98 tok/s, edits 260 | 7/7 |
| The same distill + abliteration LoRA | llama.cpp 1.1.1 | 724-745 tok/s (4.6k prompt) | 92-93 tok/s, edits 222 | 7/7 |

Every model guesses ahead twice: with its own MTP head, and with n-grams of text already in the
conversation (`spec-type = draft-mtp,ngram-mod`). The full model checks every guess, so the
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

Add the two providers from [opencode/provider.json](opencode/provider.json) to the `provider`
section of `~/.config/opencode/opencode.json`, then restart opencode. The models show up under
"Local (llama.cpp)" and "Local (Ollama)" in the model picker.

Fable's `fast` variant turns thinking off for that request (`chat_template_kwargs:
{"enable_thinking": false}`). It kept every score in [RESULTS.md](RESULTS.md) at a fraction
of the time; keep the default for harder work.

Two 27B models loaded at once run a 48 GB Mac's GPU out of memory, so also load the plugin in
[opencode-plugin/](opencode-plugin/index.js). It works in opencode 1.x and 2.x:

```json
"plugin": ["file:///path/to/local-ai/opencode-plugin"]
```

- Before each request to a local model it unloads every other local chat model, on both
  llama.cpp and Ollama, and waits until the memory is free. A switch takes about half a second
  on top of loading the new model.
- It adds every model the llama.cpp router reports to the `local` provider, so a new section
  in `models.ini` shows up in the picker (after an opencode restart) without editing
  `opencode.json`. Models you define yourself keep your settings. On 1.x it does the same for
  Ollama; opencode 2.x lists Ollama's models by itself.
- It gives the agent a `local_ai_status` tool: which models are loaded, plus the latest server
  events and errors. Ask "show the local AI logs".

The provider ids default to `local` and `ollama`; `LOCAL_AI_PROVIDER` and
`LOCAL_AI_OLLAMA_PROVIDER` change them.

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

## Uninstall

```bash
launchctl bootout gui/$(id -u)/com.$(id -un).local-ai-server
rm ~/Library/LaunchAgents/com.$(id -un).local-ai-server.plist ~/.local/bin/local-ai-server ~/.local/bin/local-ai-logs
```

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [Ollama](https://ollama.com)
- Fable Coder: [DavidAU](https://huggingface.co/DavidAU) and Nightmedia, built on
  [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B); both Apache 2.0

The scripts in this repo are MIT licensed.
