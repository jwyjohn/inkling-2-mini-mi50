"""Stream the official checkpoint into the gfx906 text engine's weight layout."""

import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import struct

import torch


def pack(source, destination, w13_scale="group", w2_scale="group"):
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < (20 + 27) * 2**30:
        raise OSError("Packing requires space for weights plus 20 GiB free")
    infile = next(source.glob("model-*-of-*.safetensors"))
    expected = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
    with infile.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Source checkpoint SHA-256 mismatch")
        f.seek(0)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        base = f.tell()
    types = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "U8": torch.uint8,
        "F8_E4M3": torch.uint8,
    }

    def tensor(name):
        info = header[name]
        lo, hi = info["data_offsets"]
        offset = base + lo
        aligned = offset - offset % mmap.ALLOCATIONGRANULARITY
        # A tensor retains its backing mapping for the lifetime of its views.
        # Bound each mapping so ROCm never registers an entire checkpoint.
        with infile.open("rb") as src:
            data = mmap.mmap(src.fileno(), base + hi - aligned,
                             access=mmap.ACCESS_COPY, offset=aligned)
        return torch.frombuffer(
            data,
            dtype=types[info["dtype"]],
            count=math.prod(info["shape"]),
            offset=offset - aligned,
        ).view(info["shape"])

    byte = torch.arange(256, device="cuda", dtype=torch.int32)
    e, m = (byte >> 3) & 15, byte & 7
    e4m3 = torch.where(e == 0, m * 2.0**-9, (1 + m / 8) * torch.exp2(e.float() - 7))
    e4m3 = torch.where(byte >= 128, -e4m3, e4m3)
    e4m3[(byte & 127) == 127] = float("nan")
    e2m1 = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    index = {}
    with (destination / "weights.bin.tmp").open("wb") as out:

        def reserve(name, shape, dtype, itemsize):
            offset = (out.tell() + 255) & ~255
            index[name] = dict(offset=offset, shape=list(shape), dtype=dtype)
            out.seek(offset + math.prod(shape) * itemsize)
            return offset

        for name in sorted(header):
            if not name.startswith("model.llm."):
                continue
            short = name.removeprefix("model.llm.")
            if ".experts." in short and not short.endswith("_weight"):
                continue
            w = tensor(name)
            expert = ".experts." in short
            quant = expert or (
                w.ndim == 2
                and w.numel() >= 800000
                and w.shape[-1] % 128 == 0
                and short != "embed.weight"
            )
            if quant:
                packed4 = expert and header[name]["dtype"] == "U8"
                cols = w.shape[-1] * (2 if packed4 else 1)
                rows = math.prod(w.shape[:-1])
                shape = (*w.shape[:-1], cols)
                channel = (
                    (w13_scale == "channel" and short.endswith(".experts.w13_weight"))
                    or (w2_scale == "channel" and short.endswith(".experts.w2_weight"))
                )
                qoff = reserve(short, shape, "I8", 1)
                if channel:
                    index[short]["output_channel_scale"] = True
                soff = reserve(short + ".scale", (*shape[:-1], cols // 128), "F16", 2)
                end = out.tell()
                flat = w.view(rows, -1)
                if expert:
                    scales = tensor(name + "_scale").view(rows, -1)
                    if packed4:
                        outer = tensor(name + "_amax") / tensor(
                            name + "_outer_scale_denominator"
                        )
                for start in range(0, rows, 2304):
                    part = flat[start : start + 2304]
                    # Expand source BF16 on the host before quantization on gfx906.
                    host = part.clone() if expert else part.to(torch.float32, copy=True)
                    raw = host.cuda()
                    if expert:
                        s = scales[start : start + 2304].clone().cuda().long()
                        if packed4:
                            x = torch.stack(
                                (e2m1[(raw & 15).long()], e2m1[(raw >> 4).long()]), -1
                            )
                            x = x.reshape(len(raw), -1, 16) * e4m3[s].unsqueeze(-1)
                            x *= outer[start // w.shape[1]].item()
                        else:
                            x = e4m3[raw.long()].reshape(len(raw), -1, 32) * torch.exp2(
                                s.float() - 127
                            ).unsqueeze(-1)
                    else:
                        x = raw.float()
                    groups = x.reshape(len(raw), -1, 128)
                    if channel:
                        # Keep the scale slots compatible with the generic g128 reader.
                        peak = x.reshape(len(raw), -1).abs().amax(1, keepdim=True)
                        scale = (peak / 127).half().expand(-1, cols // 128)
                    else:
                        scale = (groups.abs().amax(-1) / 127).half()
                    scale = torch.where(scale == 0, 1.0, scale)
                    q = (
                        (groups / scale.float().unsqueeze(-1))
                        .round()
                        .clamp(-127, 127)
                        .to(torch.int8)
                    )
                    out.seek(qoff + start * cols)
                    q.cpu().numpy().tofile(out)
                    out.seek(soff + start * (cols // 128) * 2)
                    scale.cpu().numpy().tofile(out)
                out.seek(end)
            else:
                dtype = torch.float16 if short == "embed.weight" else torch.float32
                offset = reserve(
                    short,
                    w.shape,
                    "F16" if dtype == torch.float16 else "F32",
                    2 if dtype == torch.float16 else 4,
                )
                out.seek(offset)
                for part in w.flatten().split(4 * 2**20):
                    part.to(dtype).numpy().tofile(out)
            if short.endswith("experts.w2_weight"):
                print(short, flush=True)
    os.replace(destination / "weights.bin.tmp", destination / "weights.bin")
    (destination / "weights.json").write_text(json.dumps(index))
    print("Weight bytes", (destination / "weights.bin").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--w13-scale", choices=("group", "channel"), default="group")
    parser.add_argument("--w2-scale", choices=("group", "channel"), default="group")
    args = parser.parse_args()
    pack(args.source, args.destination, args.w13_scale, args.w2_scale)
