"""Freeze the release planner's GPU layout into a relocatable, weight-only mount."""
import argparse
import bisect
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from inkling.runtime import Engine
from inkling.dflash import DFlashProposer


def export(args, out, weights):
    engine = Engine(weights, args.context, args.chunk, draft_block=8,
                    synchronous_readback=True, prefix_caching=True)
    if not engine.native_decode or engine.prefill_head is None or engine.coded_gates:
        raise ValueError("expected the channel-output W8A8 pack with verify projections")
    os.environ["INKLING_DRAFT_MODEL"] = str(args.draft)
    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=args.context),
                             speculative_config=SimpleNamespace(num_speculative_tokens=7))
    draft = DFlashProposer(config)
    draft.load_model(SimpleNamespace(engine=engine))
    if draft.int8_mlp or not (draft.vocab_project and draft.select_lattice and draft.context_step):
        raise ValueError("expected the release FP16 DFlash2 block, compact vocabulary and context kernels")
    buffers = []
    tensors = {}
    by_base = {}
    starts = []
    fixups = []

    def bind(name, tensor, data=False):
        s = tensor.untyped_storage()
        base = s.data_ptr()
        if base not in by_base:
            by_base[base] = len(buffers)
            bisect.insort(starts, base)
            buffers.append(dict(size=s.nbytes(), name=name))
        index = by_base[base]
        if data:
            tensors[index] = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(s)
        return [index, tensor.data_ptr()-base]

    def ref(a):
        i = bisect.bisect_right(starts, a)-1
        if i >= 0:
            base = starts[i]
            idx = by_base[base]
            if a-base < buffers[idx]["size"]:
                return [idx, a-base]
        if a > 0xffffffff:
            raise ValueError(f"unbound address {a:#x}")
        return None

    slots = {}
    def slot(name, tensor, data=False):
        slots[name] = bind(name, tensor, data)
    slot("winner", engine.host_verified)
    if engine.host_winner_address != engine.host_verified.data_ptr():
        index, _ = slots["winner"]
        by_base[engine.host_winner_address] = index
        bisect.insort(starts, engine.host_winner_address)
    slot("weights", engine.blob, True)
    for group in ("verify_weights", "router_panels", "sink_panels"):
        v = getattr(engine, group)
        for name, tensor in (v.items() if isinstance(v, dict) else enumerate(v)):
            bind(f"{group}.{name}", tensor, True)
    cp = engine.prompt_checkpoint
    for name in ("live", "saved", "features", "saved_features"):
        slot(name, getattr(cp,name))
    for name, tensor in engine.states.items():
        bind(str(name), tensor)
    for name in ("prefill_counter", "prefill_winners", "decode_flags", "barrier"):
        slot(name, getattr(engine,name))
    programs = {}
    for name in ("main","decode","verify","lm","block_verify","raw_lm"):
        prog = getattr(engine, name)
        bind(name+".arena", prog.arena)
        slot(name, prog.binary, True)
        programs[name] = prog.count
    slot("greedy", engine.greedy_decode_binary, True)
    programs["greedy"] = engine.decode.count
    for name in ("workspace", "block_output", "block_barrier", "kv", "context_scratch",
                 "context_counter","unary","candidate_ids","projected","edge_probabilities","selector_counter"):
        slot("draft."+name, getattr(draft,name))
    for name in ("freq","embed","embed_norm","context_norm","block_weights"):
        slot("draft."+name, getattr(draft,name), True)
    for name, tensor in draft.w.items():
        slot("draft."+name,tensor,True)
    for i, layer in enumerate(draft.layer):
        for name, tensor in layer.items():
            bind(f"draft.layer.{i}.{name}",tensor,True)
    for i, addr in enumerate(draft.context_weights):
        slots[f"draft.context.{i}"] = ref(addr)
    for i, addr in enumerate(draft.vocab_args):
        slots[f"draft.vocab.{i}"] = ref(addr)
    # Only these ABI fields contain absolute addresses. Leave scalar operands intact.
    for name, count in programs.items():
        idx, start = slots[name]
        data = bytearray(tensors[idx].cpu().numpy())
        for row in range(count):
            for word in range(10):
                offset = start + 96*row + 16 + 8*word
                try:
                    target = ref(struct.unpack_from("<Q", data, offset)[0])
                except ValueError as exc:
                    raise ValueError(f"{name} instruction {row}, operand {word}") from exc
                if target:
                    fixups.append([idx,offset,*target])
                    struct.pack_into("<Q",data,offset,0)
        tensors[idx] = torch.frombuffer(data, dtype=torch.uint8)
    idx, start = slots["draft.block_weights"]
    data = bytearray(tensors[idx].cpu().numpy())
    for offset in range(start,len(data),8):
        target = ref(struct.unpack_from("<Q",data,offset)[0])
        if target:
            fixups.append([idx,offset,*target])
            struct.pack_into("<Q",data,offset,0)
    tensors[idx] = torch.frombuffer(data,dtype=torch.uint8)
    payload_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    if shutil.disk_usage(out).free < payload_bytes + (20 << 30) + (64 << 20):
        raise OSError("Export requires room for tensors, tokenizer, plan and 20 GiB free")
    with (out/"tensors.bin").open("wb") as f:
        for i, tensor in tensors.items():
            buffers[i]["file"] = f.tell()
            for part in tensor.split(16<<20):
                part.cpu().numpy().tofile(f)
    meta = dict(version=1, context=args.context, chunk=args.chunk, buffers=buffers, slots=slots,
                fixups=fixups, programs=programs, prefill_grid=engine.prefill_grid,
                history_count=engine.prefill_kv_prefix_count, draft_grid=draft.block_grid,
                context_grid=draft.context_step_grid, mask=draft.mask_token, softcap=draft.softcap)
    (out/"plan.json").write_text(json.dumps(meta,separators=(",",":")))
    for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","generation_config.json"):
        shutil.copyfile(args.model/name,out/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","draft","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--context",default=131328,type=int)
    parser.add_argument("--chunk",default=8192,type=int)
    args = parser.parse_args()
    if not 32 <= args.chunk <= args.context <= 131328:
        parser.error("expected 32 <= chunk <= context <= 131328")
    if args.out.exists():
        parser.error("output directory already exists")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if not (args.model / name).is_file():
            parser.error(f"missing {name} in {args.model}")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staging = Path(tmp)/"pack"
        staging.mkdir()
        weights = args.model
        if not (weights / "weights.json").is_file():
            if not (args.model / "model-00001-of-00001.safetensors").is_file():
                parser.error("expected an official Inkling snapshot or channel-output W8A8 pack")
            weights = Path(tmp) / "channel-output"
            scripts = Path(__file__).resolve().parent
            subprocess.run([sys.executable, scripts / "pack.py", args.model, weights,
                            "--w13-scale", "channel", "--w2-scale", "channel"], check=True)
            subprocess.run([sys.executable, scripts / "pack_verify.py", args.model, weights], check=True)
        export(args, staging, weights)
        staging.rename(args.out)
