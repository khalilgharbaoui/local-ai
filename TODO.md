# TODO

Deferred and queued work, newest first.

- [ ] **Raise the MLX prompt cache** (found 2026-12-20). At today's 2 GB, a 35B conversation past about 35k tokens is read again on every follow-up turn (22 s at 51.5k, about a minute at 128k) and written to the SSD again. 8 GB keeps a full 128k 35B conversation; the 27B would need about 14 GB. `--paged-ssd-cache-max-size` in `bin/local-ai-mlx-server`; the cache counts against free disk.
- [ ] **Add the Fable 27B to the MLX server** (not decided yet; tested 2026-12-20). Needs MTP on with `mtp_fixed_depth` 3, thinking `medium`, `min_p` 0.05, a 128k context, `ttl_seconds` 1800, and a prompt cache above today's 2 GB (`--paged-ssd-cache-max-size`; 6 GB keeps a 30k conversation, about 14 GB a 128k one), or every follow-up turn of a long session is read again.
- [ ] **Fair edit comparison for the 35B builds** (found 2026-12-20). llama.cpp's n-gram table outlives a request, and the 2026-12-20 comparison warmed it up with the same edit before timing. Measure again with an edit llama.cpp has not written before, against MLX with and without the edit-speed patch.

- [ ] **Upstream pull request for the special-token stripping, jundot/omlx#6675** (deferred 2026-12-20: "post and PR defer them to later"). Remove special tokens per model from the loaded tokenizer, not with one global list, plus one regression test. oMLX's rules: the owner writes the TL;DR in their own words (no AI wording), ticks the checklist, one problem per pull request.

- [x] **n-gram speculation in oMLX** (requested 2026-12-20, done 2026-12-20: oMLX already had it; the edit-speed patch is lossless and makes edits 5-10% faster but stays behind llama.cpp, so it is left off, see RESULTS.md). Add prompt-lookup (n-gram) drafting beside MTP, like llama.cpp's `draft-mtp,ngram-mod`, to win back edit speed. Switch it on only if it is lossless and measurably faster.
- [x] **Fable 27B on MLX** (requested 2026-12-20, after the n-gram work: "maybe we can make the 27B as well after"; tested 2026-12-20 with zviratko's ready-made oQ4e-mtp build, the same model as the GGUF: prompts 1.4-1.6x and writing 1.5x faster than llama.cpp, edits even, same quality, see RESULTS.md). Build it the same way as the 35B and switch only if the eval proves it as good.
- [ ] **Idle unload check** (deferred 2026-12-20: "defer the idle minuts check"). Confirm that oMLX unloads a model after 30 idle minutes (`ttl_seconds` 1800 in `config/mlx-model-settings.json`). oMLX reads the setting, but the unload has not been seen happening yet.
