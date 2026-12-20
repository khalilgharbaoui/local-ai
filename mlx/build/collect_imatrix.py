"""Collect an oQe importance matrix on an MLX Qwen4 checkpoint with oMLX's own collector
and calibration set (oqe_code_multilingual, 512-token rows, adaptive 128 up to 1024 rows),
then keep the entries for the tensors the adapters change.

Usage: python -I collect_imatrix.py MODEL_DIR OUT.npz [NUM_SAMPLES]
"""
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

import os  # noqa: E402

from omlx import oq  # noqa: E402
from omlx.oq import _collect_imatrix, _normalised_imatrix_values  # noqa: E402

# oMLX sizes its calibration batches from psutil's "available" memory, which on this Mac
# counts only free + inactive pages (other apps hold the rest, and macOS compresses or
# pages them out under load, as it does for the llama.cpp router's 24 GB model). An
# explicit figure lets the collector run; the micro-batch still follows from it.
if os.environ.get("IMATRIX_AVAILABLE_GB"):
    _available = int(float(os.environ["IMATRIX_AVAILABLE_GB"]) * 2**30)
    oq._system_available_memory_bytes = lambda: _available

TARGET = re.compile(
    r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate|up|down)_proj|mlp\.switch_mlp\.down_proj)$"
)


def main() -> None:
    model_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    num_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    config = json.loads((model_dir / "config.json").read_text())
    started = time.time()
    entries, metadata = _collect_imatrix(
        str(model_dir), config, calib_dataset="oqe_code_multilingual",
        num_samples=num_samples, seq_length=512, trust_remote_code=True,
    )
    print(f"collected {len(entries)} entries in {time.time() - started:.0f}s", flush=True)
    sample_keys = sorted(entries)[:5]
    print("sample keys:", sample_keys, flush=True)
    kept = {}
    for key, entry in entries.items():
        match = re.search(r"(layers\.\d+\..*)$", key)
        if not match or key.startswith("mtp") or ".mtp." in key:
            continue
        module = match.group(1)
        if TARGET.search(module):
            kept[module] = _normalised_imatrix_values(entry).astype(np.float32)
    np.savez(out_path, **kept)
    summary = {key: value for key, value in metadata.items() if not isinstance(value, (list, dict)) or key in ("collection", "expert_coverage")}
    out_path.with_suffix(".json").write_text(json.dumps({"kept": len(kept), "metadata": summary}, indent=1, default=str))
    print(f"kept {len(kept)} target entries -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
