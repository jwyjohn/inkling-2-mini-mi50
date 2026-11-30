"""Pack the channel-scaled attention projections from the official checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np
from safetensors.numpy import save_file


def pack(source, destination):
    widths = {"wq_du": 3072, "wk_dv": 1024, "wv_dv": 1024, "wr_du": 384, "gate_attn": 3072, "wo_ud": 2304}
    checkpoint = next(source.glob("model-*-of-*.safetensors"))
    expected = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Source checkpoint SHA-256 mismatch")
        f.seek(0)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start = f.tell()
    index = json.loads((destination / "weights.json").read_text())
    size = 24 * sum(n * ((3072 if name == "wo_ud" else 2304) + 2) for name, n in widths.items())
    if shutil.disk_usage(destination).free < 20 * 2**30 + size + 2**20:
        raise OSError("Insufficient space to pack projections with 20 GiB free")
    tensors = {}
    for layer in range(24):
        for projection, width in widths.items():
            hidden = 3072 if projection == "wo_ud" else 2304
            name = f"layers.{layer}.attn.{projection}.weight"
            entry = header["model.llm." + name]
            if (entry["dtype"] != "BF16" or entry["shape"] != [width, hidden]
                    or index[name]["shape"] != entry["shape"]):
                raise ValueError(f"Unexpected weight shape or dtype for {name}")
            bits = np.memmap(
                checkpoint, mode="r", offset=start + entry["data_offsets"][0],
                dtype="<u2", shape=(width, hidden),
            )
            weight = (bits.astype("<u4") << 16).view("<f4")
            step = (np.abs(weight).max(1) / np.float32(127)).astype("<f2")
            step[step == 0] = 1
            weight /= step.astype("<f4")[:, None]
            np.rint(weight, out=weight)
            q = np.clip(weight, -127, 127).astype("i1")
            tiles = q.reshape(width // 128, 128, hidden // 4, 4)
            tensors[name] = tiles.transpose(0, 2, 1, 3).copy()
            tensors[name + ".scale"] = step
    path = destination / "verify-projections.pack"
    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        save_file(tensors, temp, metadata={"format": "gfx906-attention-n128-k4", "source": expected})
        os.chmod(temp, 0o644)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Packed {len(tensors) // 2} attention matrices into {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.source, args.destination)
