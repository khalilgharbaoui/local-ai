"""Build an MLX oQ4e checkpoint of the Fable-5 distill (plain or abliterated) from the
stock mlx-community Qwen4-35B-A3B-oQ4e-mtp checkpoint.

Every tensor the adapters do not touch stays byte-identical to the stock oQ4e build.
The output shards are APFS clones of the stock shards (cp -c), so they share storage;
only the changed tensors are rewritten in place, with the same dtype, shape and
quantization (bits, group size) the stock plan gave them, so headers stay valid.

Changed tensors are rebuilt from the stock BF16 weights (fetched per tensor with HTTP
range requests at a pinned revision) plus the adapter deltas, merged in FP32.

Usage:
  python -I build_variant.py --variant plain|abliterated --stock DIR --output DIR
      --adapter adapter_bf16.safetensors [--abliteration LORA.gguf --gguf-py DIR]
      --header-cache DIR [--importance FILE.npz] [--only REGEX] [--check-only]
"""
import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx  # noqa: E402

from remote_safetensors import RemoteCheckpoint  # noqa: E402

MLX_PREFIX = "language_model.model."
HF_PREFIX = "model.language_model."
TILED_V_MODULE = "linear_attn.out_proj"


def read_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        return 8 + length, json.loads(handle.read(length))


class Shards:
    """Locates tensors of an MLX checkpoint and reads or overwrites their bytes."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def entry(self, name: str) -> tuple[Path, int, int, str, tuple]:
        filename = self.weight_map[name]
        if filename not in self.headers:
            self.headers[filename] = read_header(self.directory / filename)
        data_start, header = self.headers[filename]
        info = header[name]
        begin, end = info["data_offsets"]
        return self.directory / filename, data_start + begin, end - begin, info["dtype"], tuple(info["shape"])

    def read(self, name: str) -> mx.array:
        path, offset, size, dtype, shape = self.entry(name)
        with open(path, "rb") as handle:
            handle.seek(offset)
            raw = handle.read(size)
        if dtype == "U32":
            return mx.array(np.frombuffer(raw, dtype=np.uint32).reshape(shape))
        if dtype == "BF16":
            return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
        raise ValueError(f"unexpected dtype {dtype} for {name}")

    def write(self, name: str, value: mx.array) -> None:
        path, offset, size, dtype, shape = self.entry(name)
        if tuple(value.shape) != shape:
            raise ValueError(f"{name}: shape {tuple(value.shape)} != stored {shape}")
        if dtype == "U32":
            if value.dtype != mx.uint32:
                raise ValueError(f"{name}: dtype {value.dtype} != uint32")
            raw = np.asarray(value).astype(np.uint32, copy=False).tobytes()
        elif dtype == "BF16":
            if value.dtype != mx.bfloat16:
                raise ValueError(f"{name}: dtype {value.dtype} != bfloat16")
            raw = np.array(value.view(mx.uint16)).tobytes()
        else:
            raise ValueError(f"unexpected dtype {dtype} for {name}")
        if len(raw) != size:
            raise ValueError(f"{name}: {len(raw)} bytes != stored {size}")
        with open(path, "r+b") as handle:
            handle.seek(offset)
            handle.write(raw)


def quant_spec(config: dict, module: str) -> tuple[int, int]:
    quantization = config["quantization"]
    entry = quantization.get(MLX_PREFIX + module) or quantization.get("language_model." + module)
    if isinstance(entry, dict):
        return entry["bits"], entry["group_size"]
    return quantization["bits"], quantization["group_size"]


def distill_deltas(adapter_path: Path) -> dict[str, np.ndarray]:
    tensors = mx.load(str(adapter_path))
    deltas = {}
    for name in tensors:
        if not name.endswith(".lora_A"):
            continue
        module = name[len("model."):-len(".lora_A")]
        lora_a = np.array(tensors[name].astype(mx.float32))
        lora_b = np.array(tensors[name[:-1] + "B"].astype(mx.float32))
        deltas[module] = (lora_b, lora_a)  # delta = B @ A, scale alpha/rank = 32/32 = 1
    return deltas


GGUF_TO_HF = {
    "attn_output": "self_attn.o_proj",
    "ssm_out": "linear_attn.out_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ffn_down_exps": "mlp.switch_mlp.down_proj",
}


def abliteration_deltas(gguf_py: str, lora_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    sys.path.insert(0, gguf_py)
    from gguf import GGUFReader

    reader = GGUFReader(str(lora_path))
    alpha = float(reader.fields["adapter.lora.alpha"].contents())
    tensors = {tensor.name: np.array(tensor.data, dtype=np.float32) for tensor in reader.tensors}
    deltas = {}
    for name, lora_a in tensors.items():
        if not name.endswith(".lora_a"):
            continue
        match = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight\.lora_a", name)
        layer, kind = int(match.group(1)), match.group(2)
        lora_b = tensors[name[:-1] + "b"]
        rank = lora_a.shape[-2]
        scale = alpha / rank
        module = f"layers.{layer}.{GGUF_TO_HF[kind]}"
        if kind == "ssm_out":
            # GGUF block j (128 wide) is HF V head (j % 16) * 2 + j // 16: undo llama.cpp's tiling.
            lora_a = lora_a.reshape(rank, 2, 16, 128).transpose(0, 2, 1, 3).reshape(rank, 4096)
        deltas[module] = (lora_b * scale, lora_a)
    return deltas


def delta_matrix(factors: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    lora_b, lora_a = factors
    return np.matmul(lora_b, lora_a)  # 2D: (out, r) @ (r, in); 3D experts: batched per expert


def hf_name(module: str) -> str:
    if ".mlp.switch_mlp.down_proj" in module:
        return HF_PREFIX + module.replace("mlp.switch_mlp.down_proj", "mlp.experts.down_proj")
    return HF_PREFIX + module + ".weight"


def to_bf16(array: np.ndarray) -> mx.array:
    return mx.array(array).astype(mx.bfloat16)


def relative_error(approx: mx.array, exact: mx.array) -> float:
    difference = (approx.astype(mx.float32) - exact.astype(mx.float32))
    return float(mx.sqrt(mx.sum(difference * difference) / mx.sum(exact.astype(mx.float32) ** 2)).item())


def weighted_relative_error(approx: mx.array, exact: mx.array, importance: np.ndarray) -> float:
    """Relative error with each input channel weighted by its imatrix energy (what oQe minimises)."""
    weights = mx.array(np.asarray(importance, dtype=np.float32))
    weights = weights[:, None, :] if exact.ndim == 3 else weights[None, :]
    difference = approx.astype(mx.float32) - exact.astype(mx.float32)
    numerator = mx.sum(weights * difference * difference)
    denominator = mx.sum(weights * exact.astype(mx.float32) ** 2)
    return float(mx.sqrt(numerator / denominator).item())


def quantize(weight_bf16: mx.array, bits: int, group_size: int, importance: np.ndarray | None, method: str = "rtn"):
    """Return (packed, scales, biases) in the stored layout (bf16 scales and biases).

    rtn: MLX min-max round to nearest. mse: oMLX's oQe clipping search and least-squares
    refit with uniform importance. With an imatrix importance row, oQe's weighted version.
    """
    if importance is None and method == "mse":
        importance = np.ones(weight_bf16.shape[:-2] + weight_bf16.shape[-1:] if weight_bf16.ndim == 3 else weight_bf16.shape[-1:], dtype=np.float32)
    if importance is None:
        packed, scales, biases = mx.quantize(weight_bf16, group_size=group_size, bits=bits, mode="affine")
        return packed, scales, biases
    from omlx.oq import _weighted_affine_quantize

    importance = np.asarray(importance, dtype=np.float32)
    # Chunk along the leading axis so the clipping search stays within memory.
    pieces = []
    if weight_bf16.ndim == 3:
        step = 8
        for first in range(0, weight_bf16.shape[0], step):
            chunk = weight_bf16[first:first + step]
            chunk_importance = importance[first:first + step] if importance.ndim == 2 else importance
            pieces.append(_weighted_affine_quantize(chunk, group_size, bits, mx.array(chunk_importance)))
            mx.eval(*pieces[-1])
    else:
        step = max(1, (1 << 23) // weight_bf16.shape[-1])
        for first in range(0, weight_bf16.shape[0], step):
            chunk = weight_bf16[first:first + step]
            pieces.append(_weighted_affine_quantize(chunk, group_size, bits, mx.array(importance)))
            mx.eval(*pieces[-1])
    packed, scales, biases = (mx.concatenate([piece[index] for piece in pieces], axis=0) for index in range(3))
    mx.eval(packed, scales, biases)
    return packed, scales, biases


def abliteration_fit(module: str, base: np.ndarray, factors) -> float:
    """How well lora_a matches a projection of the weight on lora_b's directions (1.0 = exact).

    Abliteration removes output directions r from a writer: delta = -r (r^T W) per mode, so
    each row of lora_a should lie in the span of the rows of (lora_b^T W).
    """
    lora_b, lora_a = factors
    if base.ndim == 3:
        base, lora_b, lora_a = base[0], lora_b[0], lora_a[0]
    basis = lora_b.T @ base  # (r, in)
    coefficients, *_ = np.linalg.lstsq(basis.T, lora_a.T, rcond=None)
    fitted = (basis.T @ coefficients).T
    return float(1.0 - np.linalg.norm(lora_a - fitted) / np.linalg.norm(lora_a))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("plain", "abliterated"), required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--abliteration", type=Path)
    parser.add_argument("--gguf-py")
    parser.add_argument("--header-cache", type=Path, required=True)
    parser.add_argument("--importance", type=Path, help="npz of imatrix importance per MLX module (4-bit tensors)")
    parser.add_argument("--only", help="regex on module names, for trial runs")
    parser.add_argument("--check-only", action="store_true", help="measure, do not write")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--method", choices=("rtn", "mse"), default="rtn", help="rounding when no imatrix is given")
    parser.add_argument("--method-4bit", choices=("rtn", "mse"), help="override --method for tensors below 8 bits")
    arguments = parser.parse_args()

    config = json.loads((arguments.stock / "config.json").read_text())
    stock = Shards(arguments.stock)
    remote = RemoteCheckpoint(arguments.header_cache)

    plan: dict[str, list] = {}
    for module, factors in distill_deltas(arguments.adapter).items():
        plan.setdefault(module, []).append(("distill", factors))
    if arguments.variant == "abliterated":
        for module, factors in abliteration_deltas(arguments.gguf_py, arguments.abliteration).items():
            plan.setdefault(module, []).append(("abliteration", factors))
    modules = sorted(plan, key=lambda m: (int(m.split(".")[1]), m))
    if arguments.only:
        modules = [m for m in modules if re.search(arguments.only, m)]
    importance = dict(np.load(arguments.importance)) if arguments.importance else {}

    if not arguments.check_only:
        arguments.output.mkdir(parents=True, exist_ok=True)
        for source in sorted(arguments.stock.iterdir()):
            target = arguments.output / source.name
            if source.is_dir() or target.exists():
                continue
            if source.suffix == ".safetensors":
                subprocess.run(["cp", "-c", str(source), str(target)], check=True)  # APFS clone
            else:
                shutil.copy2(source, target)
    output = Shards(arguments.output) if not arguments.check_only else None

    report = []
    started = time.time()
    for position, module in enumerate(modules, 1):
        free_gb = shutil.disk_usage(Path.home()).free / 2**30  # GiB, as df -h shows
        if not arguments.check_only and free_gb < 31:
            raise SystemExit(f"stopping before {module}: {free_gb:.1f} GB free on ~, floor is 30 GB")
        mlx_name = MLX_PREFIX + module
        bits, group_size = quant_spec(config, module)
        base = remote.fetch(hf_name(module))
        stock_weight = stock.read(mlx_name + ".weight")
        stock_scales = stock.read(mlx_name + ".scales")
        stock_biases = stock.read(mlx_name + ".biases")
        stock_dequantized = mx.dequantize(stock_weight, stock_scales, stock_biases, group_size=group_size, bits=bits)
        base_bf16 = to_bf16(base)
        # Layout check: the stock quantized tensor must reproduce the stock BF16 tensor.
        stock_error = relative_error(stock_dequantized, base_bf16)
        if stock_error > (0.25 if bits >= 8 else 0.5):  # a wrong layout gives errors near 1.0
            raise SystemExit(f"{module}: stock oQ4e does not match stock BF16 (rel. error {stock_error:.4f}); layout differs")

        merged = base.copy()
        kinds = []
        fits = []
        for kind, factors in plan[module]:
            merged += delta_matrix(factors)
            kinds.append(kind)
            if kind == "abliteration":
                fits.append(abliteration_fit(module, base, factors))
        importance_row = importance.get(module)
        # Same quantizer on stock and merged weights, so the two errors are comparable.
        method = arguments.method_4bit if (bits < 8 and arguments.method_4bit) else arguments.method
        packed, scales, biases = quantize(to_bf16(merged), bits, group_size, importance_row, method)
        stock_packed, stock_scales_mine, stock_biases_mine = quantize(base_bf16, bits, group_size, importance_row, method)
        mine_on_stock_dequantized = mx.dequantize(stock_packed, stock_scales_mine, stock_biases_mine, group_size=group_size, bits=bits)
        same_quantizer_on_stock = relative_error(mine_on_stock_dequantized, base_bf16)
        del stock_packed, stock_scales_mine, stock_biases_mine
        mine_dequantized = mx.dequantize(packed, scales, biases, group_size=group_size, bits=bits)
        merged_bf16 = to_bf16(merged)
        weighted = {}
        if importance_row is not None:
            weighted = {
                "weighted_stock_oq4e_error": weighted_relative_error(stock_dequantized, base_bf16, importance_row),
                "weighted_same_quantizer_on_stock_error": weighted_relative_error(mine_on_stock_dequantized, base_bf16, importance_row),
                "weighted_new_error": weighted_relative_error(mine_dequantized, merged_bf16, importance_row),
            }
        del mine_on_stock_dequantized
        record = {
            "module": module,
            "bits": bits,
            "group_size": group_size,
            "deltas": kinds,
            "delta_over_weight": float(np.linalg.norm(merged - base) / np.linalg.norm(base)),
            "stock_oq4e_error_vs_stock_bf16": stock_error,
            "new_error_vs_merged_bf16": relative_error(mine_dequantized, merged_bf16),
            "same_quantizer_on_stock_error": same_quantizer_on_stock,
            "abliteration_projection_fit": fits,
            "imatrix": importance_row is not None,
            "method": "imatrix" if importance_row is not None else method,
            **weighted,
        }
        if not arguments.check_only:
            output.write(mlx_name + ".weight", packed)
            output.write(mlx_name + ".scales", scales.astype(mx.bfloat16))
            output.write(mlx_name + ".biases", biases.astype(mx.bfloat16))
            written = output.read(mlx_name + ".weight")
            record["written_ok"] = bool(mx.array_equal(written, packed).item())
        report.append(record)
        print(
            f"[{position}/{len(modules)} {time.time() - started:6.0f}s] {module} {bits}b/g{group_size} {'+'.join(kinds)} "
            f"|d|/|W|={record['delta_over_weight']:.4f} stock_err={stock_error:.4f} mine_on_stock={same_quantizer_on_stock:.4f} new_err={record['new_error_vs_merged_bf16']:.4f}"
            + (f" fit={','.join(f'{fit:.3f}' for fit in fits)}" if fits else "")
            + (f" w_stock={weighted['weighted_stock_oq4e_error']:.4f} w_mine_on_stock={weighted['weighted_same_quantizer_on_stock_error']:.4f}"
               f" w_new={weighted['weighted_new_error']:.4f}" if weighted else "")
            + (f" written={record.get('written_ok')}" if not arguments.check_only else ""),
            flush=True,
        )
        del base, merged, stock_dequantized, mine_dequantized
        mx.clear_cache()

    if arguments.report:
        arguments.report.write_text(json.dumps(report, indent=1))
    print("DONE", len(report), "modules")


if __name__ == "__main__":
    main()
