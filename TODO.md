# TODO

Deferred and queued work, newest first.

- [ ] **Upstream pull request for the special-token stripping, jundot/omlx#6675** (deferred 2026-12-20: "post and PR defer them to later"). Remove special tokens per model from the loaded tokenizer, not with one global list, plus one regression test. oMLX's rules: the owner writes the TL;DR in their own words (no AI wording), ticks the checklist, one problem per pull request.

- [x] **n-gram speculation in oMLX** (requested 2026-12-20, done 2026-12-20: oMLX already had it; the edit-speed patch is lossless and makes edits 5-10% faster but stays behind llama.cpp, so it is left off, see RESULTS.md). Add prompt-lookup (n-gram) drafting beside MTP, like llama.cpp's `draft-mtp,ngram-mod`, to win back edit speed. Switch it on only if it is lossless and measurably faster.
- [ ] **Fable 27B on MLX** (requested 2026-12-20, after the n-gram work: "maybe we can make the 27B as well after"). Build it the same way as the 35B and switch only if the eval proves it as good.
- [ ] **Idle unload check** (deferred 2026-12-20: "defer the idle minuts check"). Confirm that oMLX unloads a model after 30 idle minutes (`ttl_seconds` 1800 in `config/mlx-model-settings.json`). oMLX reads the setting, but the unload has not been seen happening yet.
