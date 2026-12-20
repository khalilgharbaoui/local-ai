"""Check that adapter_bf16.safetensors is the distill: compare tensors of the local
Q4_K_M GGUF with (stock BF16 + adapter) and with stock BF16 alone.

The adapter's delta is about 0.1-0.2% of each weight's norm, far below Q4_K rounding
noise (about 8%), so plain correlation cannot tell the two apart. The decisive number
is the fraction of the delta the GGUF carries: f = <gguf - stock, delta> / |delta|^2.
f is about 1 when the GGUF was made from stock + this delta, about 0 when it was not.
A random delta with the same shape and norm is the control (expected f about 0).

Usage: python -I verify_distill_adapter.py <gguf-py dir> <gguf> <adapter> <header cache>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from remote_safetensors import RemoteCheckpoint  # noqa: E402

gguf_path, adapter_path, cache_dir = sys.argv[2], sys.argv[3], sys.argv[4]
reader = GGUFReader(gguf_path)
tensors = {tensor.name: tensor for tensor in reader.tensors}
adapter = {name: np.array(value.astype(mx.float32)) for name, value in mx.load(adapter_path).items()}
stock = RemoteCheckpoint(cache_dir)
generator = np.random.default_rng(0)


def adapter_delta(module: str) -> np.ndarray:
    lora_a = adapter[f"model.{module}.lora_A"]
    lora_b = adapter[f"model.{module}.lora_B"]
    return lora_b @ lora_a  # alpha 32 / rank 32 = 1.0


def v_tiled_to_grouped_columns(matrix: np.ndarray) -> np.ndarray:
    # llama.cpp stores ssm_out columns in tiled V-head order (v * 16 + k); HF uses k * 2 + v.
    rows = matrix.shape[0]
    return matrix.reshape(rows, 2, 16, 128).transpose(0, 2, 1, 3).reshape(rows, 4096)


def fraction_carried(difference: np.ndarray, delta: np.ndarray) -> float:
    return float(np.vdot(difference.ravel().astype(np.float64), delta.ravel().astype(np.float64))
                 / np.vdot(delta.ravel().astype(np.float64), delta.ravel().astype(np.float64)))


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    first = first.ravel().astype(np.float64) - first.mean()
    second = second.ravel().astype(np.float64) - second.mean()
    return float(first @ second / np.sqrt((first @ first) * (second @ second)))


checks = []
for layer in (3, 11, 23, 39):
    checks.append((f"blk.{layer}.attn_output.weight", f"layers.{layer}.self_attn.o_proj", False))
for layer in (0, 9, 17, 30):
    checks.append((f"blk.{layer}.ssm_out.weight", f"layers.{layer}.linear_attn.out_proj", True))
for layer in (0, 5, 20, 33, 39):
    for projection in ("down", "gate", "up"):
        checks.append((f"blk.{layer}.ffn_{projection}_shexp.weight", f"layers.{layer}.mlp.shared_expert.{projection}_proj", False))

fractions, controls = [], []
for gguf_name, module, tiled in checks:
    tensor = tensors[gguf_name]
    quantized = dequantize(tensor.data, tensor.tensor_type).astype(np.float32)
    quantized = quantized.reshape(tuple(int(x) for x in reversed(tensor.shape)))
    if tiled:
        quantized = v_tiled_to_grouped_columns(quantized)
    base = stock.fetch(f"model.language_model.{module}.weight")
    delta = adapter_delta(module)
    rank = adapter[f"model.{module}.lora_A"].shape[0]
    random_delta = generator.standard_normal((delta.shape[0], rank)) @ generator.standard_normal((rank, delta.shape[1]))
    random_delta *= np.linalg.norm(delta) / np.linalg.norm(random_delta)
    difference = quantized - base
    fraction = fraction_carried(difference, delta)
    control = fraction_carried(difference, random_delta)
    fractions.append(fraction)
    controls.append(control)
    print(
        f"{gguf_name:30s} {tensor.tensor_type.name:5s} corr(gguf, stock)={correlation(quantized, base):.5f} "
        f"|delta|/|W|={np.linalg.norm(delta) / np.linalg.norm(base):.4f} "
        f"f(adapter)={fraction:+.3f} f(random control)={control:+.3f}",
        flush=True,
    )
print(f"mean f(adapter) = {np.mean(fractions):+.3f} (min {np.min(fractions):+.3f}); "
      f"mean f(control) = {np.mean(controls):+.3f} (max |f| {np.max(np.abs(controls)):.3f}); n = {len(fractions)}")
