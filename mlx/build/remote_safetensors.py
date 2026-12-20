"""Read single tensors from a Hugging Face safetensors checkpoint with HTTP range requests.

Only the header of each shard and the bytes of the requested tensors are downloaded.
Every download is pinned to a revision sha.
"""
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

STOCK_REPO = "Qwen/Qwen4-35B-A3B"
STOCK_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    headers = {"User-Agent": "local-model-build/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} of {end - start + 1}")
            return data
        except Exception as error:  # retry transient network errors
            if attempt == 5:
                raise
            print(f"  retry {attempt + 1} for {url} [{start}-{end}]: {error}", flush=True)
            time.sleep(3 * (attempt + 1))


class RemoteCheckpoint:
    def __init__(self, cache_dir: Path, repo: str = STOCK_REPO, revision: str = STOCK_REVISION):
        self.repo = repo
        self.revision = revision
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.cache_dir / "model.safetensors.index.json"
        if not index_path.exists():
            index_path.write_bytes(_get(self.url("model.safetensors.index.json")))
        self.weight_map = json.loads(index_path.read_text())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{filename}"

    def header(self, filename: str) -> tuple[int, dict]:
        if filename in self.headers:
            return self.headers[filename]
        cached = self.cache_dir / (filename + ".header.json")
        if cached.exists():
            payload = json.loads(cached.read_text())
            result = (payload["data_start"], payload["header"])
        else:
            length = struct.unpack("<Q", _get(self.url(filename), 0, 7))[0]
            header = json.loads(_get(self.url(filename), 8, 8 + length - 1))
            result = (8 + length, header)
            cached.write_text(json.dumps({"data_start": result[0], "header": header}))
        self.headers[filename] = result
        return result

    def info(self, name: str) -> dict:
        filename = self.weight_map[name]
        data_start, header = self.header(filename)
        entry = dict(header[name])
        entry["filename"] = filename
        entry["data_start"] = data_start
        return entry

    def fetch(self, name: str) -> np.ndarray:
        """Return the tensor as float32 (BF16, F16 and F32 sources)."""
        entry = self.info(name)
        begin, end = entry["data_offsets"]
        raw = _get(self.url(entry["filename"]), entry["data_start"] + begin, entry["data_start"] + end - 1)
        shape = tuple(entry["shape"])
        if entry["dtype"] == "BF16":
            bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        if entry["dtype"] == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if entry["dtype"] == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"unsupported dtype {entry['dtype']} for {name}")
