"""oQe Hessian code refinement of the tensors the adapters changed, on a built variant.

Mirrors omlx.oq._refine_oqe_resident (the step the stock oQ4e build ran on all its
tensors, "hessian_error_reduction 0.087"): walk the model layer by layer over oMLX's
refine calibration set, collect each module's input Gram X^T X with _OQGramCollector,
and re-pick the codes of each changed tensor against its Gram with _refine_affine_codes,
keeping the tensor's scales and biases. The float weight is the merged weight (stock
BF16 fetched by range request plus the adapter deltas, in FP32).

The walk runs on the built (quantized) variant, so the Grams come from its own
activations; oMLX does the same when calibrating through a quantized proxy. The same
Gram also scores the stock oQ4e codes on the stock BF16 weight, so the report shows
whether the new codes are at least as good as stock's under the metric oQe minimises.

Usage: python -I refine_variant.py --variant plain|abliterated --model DIR --stock DIR
    --adapter FILE [--abliteration GGUF --gguf-py DIR] --header-cache DIR --report FILE
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

import build_variant as bv  # noqa: E402
from remote_safetensors import RemoteCheckpoint  # noqa: E402
from omlx import oq  # noqa: E402

# Same override as collect_imatrix.py: psutil's "available" undercounts on a busy Mac.
if os.environ.get("IMATRIX_AVAILABLE_GB"):
    _available = int(float(os.environ["IMATRIX_AVAILABLE_GB"]) * 2**30)
    oq._system_available_memory_bytes = lambda: _available


def hessian_error(weight, packed, scales, biases, hessian, bits, group_size) -> float:
    """sum over rows of e H e^T, e = dequantized - weight (the objective _refine_code_block reports)."""
    dequantized = mx.dequantize(packed, scales, biases, group_size=group_size, bits=bits).astype(mx.float32)
    w3 = weight.reshape(-1, *weight.shape[-2:]) if weight.ndim == 3 else weight[None]
    e3 = (dequantized.reshape(w3.shape) - w3.astype(mx.float32))
    total = 0.0
    for first in range(0, e3.shape[0], 8):
        part = e3[first:first + 8]
        h = hessian if hessian.shape[0] == 1 else hessian[first:first + 8]
        total += float(mx.sum((part @ h) * part).item())
    return total


class TargetWriter:
    """The writer interface _refine_slots expects, restricted to the changed tensors."""

    def __init__(self, arguments, plan, config):
        self.arguments = arguments
        self.plan = plan
        self.config = config
        self.output = bv.Shards(arguments.model)
        self.stock = bv.Shards(arguments.stock) if arguments.stock else None
        self.remote = RemoteCheckpoint(arguments.header_cache)
        self.report = []
        self.started = time.time()

    def spec(self, base):
        return None  # keeps _refine_head out: the head is not an adapter target

    def layer_done(self, layer_idx):
        pass

    def _weights(self, module):
        base = self.remote.fetch(bv.hf_name(module))
        merged = base.copy()
        for _, factors in self.plan[module]:
            merged += bv.delta_matrix(factors)
        return mx.array(base).astype(mx.bfloat16).astype(mx.float32), mx.array(merged).astype(mx.bfloat16).astype(mx.float32)

    def _hessians(self, collector, owner, n_experts, in_dim, out_dim):
        if owner in collector.grams:
            yield 0, n_experts, oq._shrunk_gram(collector.grams[owner])
            return
        for first, stop in collector.expert_ranges(owner, n_experts, in_dim, out_dim):
            yield first, stop, oq._shrunk_gram(collector.switch_gram(owner, first, stop))

    def process(self, collector, modules, stats):
        for name in sorted(modules):
            module = name[len(bv.MLX_PREFIX):] if name.startswith(bv.MLX_PREFIX) else None
            if module not in self.plan or int(module.split(".")[1]) < self.arguments.start_layer:
                continue
            free_gib = bv.shutil.disk_usage(Path.home()).free / 2**30
            if free_gib < 30.2:
                raise SystemExit(f"stopping before {module}: {free_gib:.1f} GiB free on ~, floor is 30 GB")
            owner = collector.aliases.get(name, name)
            if owner not in collector.grams and owner not in collector.switch_rows:
                raise SystemExit(f"{module}: no calibration input captured")
            bits, group_size = bv.quant_spec(self.config, module)
            mlx_name = bv.MLX_PREFIX + module
            packed = self.output.read(mlx_name + ".weight")
            scales = self.output.read(mlx_name + ".scales")
            biases = self.output.read(mlx_name + ".biases")
            if self.stock is not None:
                stock_packed = self.stock.read(mlx_name + ".weight")
                stock_scales = self.stock.read(mlx_name + ".scales")
                stock_biases = self.stock.read(mlx_name + ".biases")
            else:
                stock_packed = stock_scales = stock_biases = None
            base, merged = self._weights(module)
            is_switch = merged.ndim == 3
            n_experts = int(merged.shape[0]) if is_switch else 1
            out_dim, in_dim = int(merged.shape[-2]), int(merged.shape[-1])
            parts = []
            totals = {"stock": 0.0, "before": 0.0, "after": 0.0}
            refined_any = False
            for first, stop, hessian in self._hessians(collector, owner, n_experts, in_dim, out_dim):
                pick = (lambda t: t[first:stop]) if is_switch else (lambda t: t)
                if stock_packed is not None:
                    totals["stock"] += hessian_error(pick(base), pick(stock_packed), pick(stock_scales), pick(stock_biases), hessian, bits, group_size)
                result = oq._refine_affine_codes(pick(merged), pick(packed), pick(scales), pick(biases), hessian, bits, group_size)
                if result is None:
                    parts.append(pick(packed))
                    error = hessian_error(pick(merged), pick(packed), pick(scales), pick(biases), hessian, bits, group_size)
                    totals["before"] += error
                    totals["after"] += error
                else:
                    parts.append(result[0])
                    totals["before"] += result[1]
                    totals["after"] += result[2]
                    refined_any = True
                del hessian
                mx.clear_cache()
            new_packed = mx.concatenate(parts, axis=0) if is_switch else parts[0]
            mx.eval(new_packed)
            if refined_any and not self.arguments.check_only:
                self.output.write(mlx_name + ".weight", new_packed.astype(mx.uint32))
                written = self.output.read(mlx_name + ".weight")
                written_ok = bool(mx.array_equal(written, new_packed).item())
            else:
                written_ok = None
            record = {
                "module": module,
                "bits": bits,
                "group_size": group_size,
                "hessian_error_stock_oq4e_on_stock": totals["stock"],
                "hessian_error_new_before_refine": totals["before"],
                "hessian_error_new_after_refine": totals["after"],
                "new_over_stock": totals["after"] / totals["stock"] if totals["stock"] > 0 else None,
                "refined": refined_any,
                "written_ok": written_ok,
            }
            self.report.append(record)
            stats["tensors"] += int(refined_any)
            stats["before"] += totals["before"]
            stats["after"] += totals["after"]
            print(
                f"[{len(self.report)}/{len(self.plan)} {time.time() - self.started:6.0f}s] {module} {bits}b "
                f"stock={totals['stock']:.4g} before={totals['before']:.4g} after={totals['after']:.4g} "
                f"after/stock={record['new_over_stock'] if record['new_over_stock'] is None else round(record['new_over_stock'], 3)} written={written_ok}",
                flush=True,
            )
            del base, merged, packed, scales, biases, stock_packed, stock_scales, stock_biases, parts, new_packed
            mx.clear_cache()
        # The layer's captured inputs are dropped by _refine_slots after this returns.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("plain", "abliterated"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stock", type=Path, help="stock oQ4e dir, to score its codes with the same Gram (optional)")
    parser.add_argument("--start-layer", type=int, default=0, help="refine only layers from here (earlier ones are still walked)")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--abliteration", type=Path)
    parser.add_argument("--gguf-py")
    parser.add_argument("--header-cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=oq._OQE_REFINE_SAMPLES)
    parser.add_argument("--layers", type=int, default=0, help="stop after this many layers (trial)")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()

    config = json.loads((arguments.model / "config.json").read_text())
    plan: dict[str, list] = {}
    for module, factors in bv.distill_deltas(arguments.adapter).items():
        plan.setdefault(module, []).append(("distill", factors))
    if arguments.variant == "abliterated":
        for module, factors in bv.abliteration_deltas(arguments.gguf_py, arguments.abliteration).items():
            plan.setdefault(module, []).append(("abliteration", factors))

    model, tokenizer = oq._load_calibration_model(str(arguments.model), config, trust_remote_code=True)
    calib = oq._load_calibration_data(
        tokenizer, dataset=oq._OQE_REFINE_CALIB_DATASET, num_samples=arguments.samples, seq_length=oq._OQE_REFINE_SEQ_LENGTH,
    )
    embed_fn, layers = oq._find_model_layers(model)
    print(f"calibration {tuple(calib.shape)}, {len(layers)} layers, {len(plan)} target tensors", flush=True)

    paths, references = {}, Counter()
    for path, module in model.named_modules():
        paths[id(module)] = path
        references[id(module)] += 1

    def releasable(module, key, value):
        return references[id(module)] == 0 and nn.Module.valid_parameter_filter(module, key, value)

    batch_plan = oq._oqe_calibration_batch_plan(
        config, requested_samples=int(calib.shape[0]), seq_length=int(calib.shape[1]),
        model_bytes=oq._calibration_resident_checkpoint_bytes(str(arguments.model), config),
    )
    micro = max(1, int(batch_plan["micro_batch_size"]))
    print(f"micro batch {micro}", flush=True)
    noncausal = oq._noncausal_attention(config)
    slots = []
    for low in range(0, int(calib.shape[0]), micro):
        batch = calib[low:low + micro]
        hidden, masks, state = oq._prepare_layer_inputs(model, layers, batch, embed_fn(batch), noncausal=noncausal)
        mx.eval(hidden)
        slots.append([hidden, masks, state])

    writer = TargetWriter(arguments, plan, config)
    stats = {"tensors": 0, "kept": 0, "quantized": 0, "skipped_layers": 0, "before": 0.0, "after": 0.0}
    for layer_idx, block in enumerate(layers):
        if arguments.layers and layer_idx >= arguments.layers:
            break

        def run_slots(collector, layer_idx=layer_idx, block=block):
            complete = True
            for slot in slots:
                collector.begin_forward()
                state = slot[2]
                mask = slot[1][layer_idx] if layer_idx < len(slot[1]) else None
                out, aux = oq._forward_layer_result(block, slot[0], mask, state, layer_idx=layer_idx)
                if out is None:
                    complete = False
                    continue
                oq._commit_layer_forward_aux(state, layer_idx, aux, fallback=None)
                mx.eval(out)
                slot[0] = out
            return complete

        oq._refine_slots(block, f"{paths[id(block)]}.", layer_idx, run_slots, writer, stats)
        if stats["skipped_layers"]:
            raise SystemExit(f"layer {layer_idx}: forward failed; refusing to continue with partial inputs")
        block_paths = references[id(block)]
        for module in block.modules():
            references[id(module)] -= block_paths
        oq._release_weights(block, releasable)
        print(f"layer {layer_idx} done, peak {mx.get_peak_memory() / 2**30:.1f} GiB", flush=True)

    gain = 1.0 - stats["after"] / stats["before"] if stats["before"] > 0 else 0.0
    arguments.report.write_text(json.dumps({"stats": stats, "hessian_error_reduction": gain, "tensors": writer.report}, indent=1))
    print(f"DONE refined {stats['tensors']} tensors, Hessian error -{100 * gain:.1f}%", flush=True)


if __name__ == "__main__":
    main()
