# Building the MLX models

The two MLX builds served by `local-ai-mlx-server` are made here, once, from published weights:
the Fable-5 coding distill (plain), and the same distill with SC117's abliteration. Nobody
publishes them ready-made. The results and the comparison with llama.cpp are in
[RESULTS.md](../RESULTS.md) ("MLX for the 35B builds").

## How a build is made

The starting point is mlx-community's stock `Qwen4-35B-A3B-oQ4e-mtp` (oMLX's mixed-precision
oQ4e quantization with the MTP head). The distill is a LoRA (rank 32) on 250 tensors: attention,
the linear-attention projections and the shared expert. The abliteration is a rank-2 LoRA on 78
tensors in layers 8 to 33, including the routed experts' down projection.

1. Every shard of the stock build is copied with `cp -c` (an APFS clone, so it costs no space),
   and only the tensors a LoRA changes are rewritten in place, with the same shape, bits and
   group size. Everything else stays byte-identical to the stock build.
2. The original BF16 weight of each changed tensor is fetched from `Qwen/Qwen4-35B-A3B` at a
   pinned revision with HTTP range requests (the whole BF16 checkpoint is 70 GB; only the
   changed tensors are downloaded), the LoRA delta is added in FP32, and the result is
   quantized the way oQe does it: 8-bit for every tensor the distill touches, 4-bit for the
   routed experts, weighted by an importance matrix collected from the plain build.
3. The new codes are refined against each layer's input statistics (oQe's Hessian refinement,
   which the stock build ran too).

Each step checks itself: the layout guard stops if a rewritten tensor does not look like the
stock one, every write is read back, and the reports compare the new error with the stock
build's own error on the stock weights (none came out worse).

## What you need

- `../install-mlx.sh` done (the venv with oMLX, numpy and safetensors).
- llama.cpp's source for its `gguf-py` reader: `../scripts/build-llama.sh` clones it to
  `~/.local/src/llama.cpp-b13517`.
- About 45 GB of free disk while building: 35 GB for the stock build, about 5 GB for each
  variant's rewritten shards. The scripts stop before free space drops under 30 GB.
- No other model loaded (`local-ai-engine status`), the Mac on the charger, and about 1.5
  hours. Run the long steps under `caffeinate -i`.

## Steps

```bash
cd ~/code/local-ai                       # this repo
py=~/.local/share/local-ai/mlx-venv/bin/python
mlx=~/.cache/local-ai/mlx
stock=$mlx/Qwen4-35B-A3B-oQ4e-mtp
plain=$mlx/Qwen4-35B-A3B-Fable-5-Coding-Distilled-oQ4e-mtp
abliterated=$mlx/Qwen4-35B-A3B-Fable-5-Coding-Distilled-abliterated-oQ4e-mtp
work=~/.cache/local-ai/mlx-build && mkdir -p $work/headers
gguf_py=~/.local/src/llama.cpp-b13517/gguf-py

# 1. The stock oQ4e build (35 GB, pinned revision, sha256-checked, resumable)
mlx/build/download-oq4e.sh $stock

# 2. The two LoRAs
curl -L -o $work/adapter_bf16.safetensors \
  https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF/resolve/b46f1a78a90126ed8a3964b1ecbe962aa6701aed/adapter_bf16.safetensors
curl -L -o $work/abliteration-lora.gguf \
  https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf
shasum -a 256 $work/adapter_bf16.safetensors $work/abliteration-lora.gguf
# 2691eb93222cb60cbac8e424f2a3652b2da60872242eff4f02b5543747c330df  adapter_bf16.safetensors
# bd882a4729b672d2e96becee21d554a4661d319ae9b67c38b823aabf60af2281  abliteration-lora.gguf

# 3. Plain build, first pass (about 5 minutes), then its importance matrix (about 20)
caffeinate -i $py -I mlx/build/build_variant.py --variant plain --stock $stock --output $plain \
  --adapter $work/adapter_bf16.safetensors --header-cache $work/headers --method mse \
  --report $work/build_plain.json
IMATRIX_AVAILABLE_GB=30 caffeinate -i $py -I mlx/build/collect_imatrix.py $plain $work/imatrix.npz 128

# 4. Plain build with the importance matrix, then the Hessian refinement (about 5 + 12 minutes)
caffeinate -i $py -I mlx/build/build_variant.py --variant plain --stock $stock --output $plain \
  --adapter $work/adapter_bf16.safetensors --header-cache $work/headers --method mse \
  --importance $work/imatrix.npz --report $work/build_plain_imatrix.json
IMATRIX_AVAILABLE_GB=30 caffeinate -i $py -I mlx/build/refine_variant.py --variant plain --model $plain \
  --stock $stock --adapter $work/adapter_bf16.safetensors --header-cache $work/headers \
  --report $work/refine_plain.json

# 5. Abliterated build and its refinement (about 24 + 30 minutes)
caffeinate -i $py -I mlx/build/build_variant.py --variant abliterated --stock $stock --output $abliterated \
  --adapter $work/adapter_bf16.safetensors --abliteration $work/abliteration-lora.gguf --gguf-py $gguf_py \
  --header-cache $work/headers --method mse --importance $work/imatrix.npz --report $work/build_abliterated.json
IMATRIX_AVAILABLE_GB=30 caffeinate -i $py -I mlx/build/refine_variant.py --variant abliterated --model $abliterated \
  --stock $stock --adapter $work/adapter_bf16.safetensors --abliteration $work/abliteration-lora.gguf \
  --gguf-py $gguf_py --header-cache $work/headers --report $work/refine_abliterated.json
```

- `IMATRIX_AVAILABLE_GB` tells oMLX's calibration code how much memory it may use. Without it,
  oMLX counts only memory that is free right now, and with the usual apps open it refused to
  start.
- `refine_variant.py --start-layer N` resumes after an interruption; `--stock` is optional and
  only adds the comparison with the stock build's codes to the report.
- When both builds are done, the stock folder can go: each build keeps its own copy of the
  blocks it shares. Keep it if you want to rebuild.
- `build_variant.py --check-only --only REGEX` quantizes a few tensors and prints the errors
  without writing anything, which is a quick way to test a change to the method.
- `verify_distill_adapter.py` showed that the published distill GGUF really carries this
  adapter: it measures how much of the adapter's change is present in the GGUF, compared with
  a random change of the same size (0.72 against 0.00).

[build/sha256-2026-12-20.txt](build/sha256-2026-12-20.txt) has the checksums of the builds made
on 2026-12-20. A rebuild can differ in the refined tensors, because the GPU's rounding during
calibration is not exactly repeatable; shards 1 and 2 (and 5 to 7 of the plain build) are
untouched stock shards and must match.
