"""Single-sequence, contiguous-position gfx906 runtime for Inkling-2-Mini."""

import ctypes
import json
import os
import struct
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import torch


COMPACT_PREFILL_MIN_ROWS = 32
EXPERT_OUTPUT_BAND = 1152
OPS = "Embed Linear Quantize Norm Mix Add Pair Blend Conv SaveConv Clip Cache Attention Gate Route SwiGLU Combine Softcap Relative Output Input Group Tiles MergeAttention PackExpertInput PairNorm QuantizePacked Capture BankMix PrepareAttention ExpertGateUp ControllerBlend AttentionProjections ProjectionWeights ControlDown ClipQuery NormalizeCache ConvState CachedControlDown RouterProjection MoeResidual VerifyRelative QuantizeGated MixNorm ParallelControllers ControllerWeights VerifyMoeInput DecodeLogits DecodeRows DecodeAttentionSetup DecodeGateUp DecodeRouter DecodeResidualMix DecodeExpertDown DecodeOutputConv PrefillQueryProjection VerifyLogits DecodeGateActivation DecodeDownActivation PrefillKVConv DecodeControlDown VerifyAttentionSetup DecodeRouterInput DecodeVocabulary RestoreExpertGate".split()
H = 2304
VOCAB = 200058
EXPERT_CHANNEL_SCALE = 2
DENSE_CHANNEL_SCALE = 3
PREFILL_BIAS_ROWS = 4096


@dataclass(frozen=True)
class Temp:
    serial: int
    bytes_per_token: int
    max_rows: int | None
    row_multiple: int = 1


class Schedule:
    def __init__(self, engine, short=False, single_decode=False):
        self.engine = engine
        self.state = engine.state
        self.short = short
        self.single_decode = single_decode
        self.code = []
        self.serial = 0
        self.norms = {}
        self.quantized = {}

    def temp(self, width, itemsize=4, max_rows=None, row_multiple=1):
        self.serial += 1
        return Temp(self.serial, width * itemsize, max_rows, row_multiple)

    def emit(self, op, out, *args, n=0, k=0, mode=0):
        self.code.append((OPS.index(op), n, k, mode, [out, *args]))
        return out

    def vector(self, op, width, *args, n=None, k=0, mode=0):
        return self.emit(
            op, self.temp(width), *args, n=width if n is None else n, k=k, mode=mode
        )

    def w(self, name):
        return self.engine.base + self.engine.index[name]["offset"]

    def norm(self, x, width=H, heads=1, weight=0):
        key = x, width, heads, weight
        if key not in self.norms:
            self.norms[key] = self.vector(
                "Norm", width * heads, x, weight, n=heads, k=width
            )
        return self.norms[key]

    def linear(
        self,
        x,
        name,
        *,
        selected=0,
        mode=0,
        limit=None,
        tiles=0,
        routes=0,
        activation_weight=0,
        input_gate=0,
        prepared=None,
    ):
        entry = self.engine.index[name]
        n, k = entry["shape"][-2:]
        n = limit or n
        # The packed attention output projection can consume the sigmoid
        # gate during g128 quantization, before writing its transposed bytes.
        if input_gate and (
            entry.get("layout") != "n128_k4"
            or entry["dtype"] != "I8" or n % 128
        ):
            x = self.vector("Gate", k, x, input_gate)
            input_gate = 0
        route_count = 8 if mode in (2, 3) else 1
        if entry["dtype"] == "I8":
            inputs = 8 if mode == 3 else 1
            native = entry.get("layout") == "n128_k4" and n % 128 == 0
            expert_format = int(native and mode >= 2)
            if (
                native and mode in (2, 3) and not self.short
                and entry.get("output_channel_scale")
            ):
                expert_format = EXPERT_CHANNEL_SCALE
            decode_gate_up = (self.single_decode and self.short and native
                              and mode == 2 and prepared is not None and k == H)
            decode_down = (
                self.single_decode and self.short and native and mode == 3
                and prepared is None and bool(activation_weight) and not input_gate
                and (n, k) == (H, 1152)
            )
            channel_input = native and mode == 0 and entry.get("projection_channel", False)
            if channel_input:
                expert_format = DENSE_CHANNEL_SCALE
            key = x, k, inputs, native, mode, tiles, routes, activation_weight, input_gate, expert_format, decode_down
            if prepared is None and key not in self.quantized:
                scale = self.temp(inputs * (k // 128))
                q = self.temp(inputs * k, 1)
                packed = 0
                if native:
                    rows = (
                        8 * self.engine.chunk + 128 * 64
                        if mode >= 2
                        else self.engine.chunk + 64
                    )
                    size = rows * (k // 128) * 132
                    if self.short:
                        # Routed short GEMVs read the canonical bytes/scales.
                        size = 1 if mode >= 2 else 16 * (k // 128) * 132
                    packed = self.temp(size, 1, max_rows=1)
                if channel_input and input_gate:
                    # Short batches consume contiguous rows, and the long
                    # kernel receives the same bytes transposed in M16/M64.
                    q = scale = 0
                    self.emit("QuantizeGated", q, x, scale, packed, 0, 0, 0, input_gate,
                              DENSE_CHANNEL_SCALE, n=1, k=k, mode=1)
                elif native and mode != 2 and not channel_input:
                    self.emit(
                        "QuantizeGated" if input_gate else "QuantizePacked",
                        q,
                        x,
                        scale,
                        packed,
                        tiles,
                        routes,
                        activation_weight,
                        input_gate or (2 if decode_down else int(mode == 3)),
                        n=mode or 1,
                        k=k,
                        mode=inputs,
                    )
                else:
                    # The compact dense product reads only the packed tile.
                    direct_pack = channel_input and not self.short and self.engine.chunk >= COMPACT_PREFILL_MIN_ROWS
                    self.emit(
                        "Quantize", q, x, scale, packed if direct_pack else 0,
                        n=expert_format if mode == 2 or channel_input else 0, k=k, mode=inputs,
                    )
                    if packed:
                        self.emit(
                            "PackExpertInput",
                            packed,
                            q,
                            scale,
                            tiles,
                            routes,
                            k=k,
                            mode=mode,
                        )
                self.quantized[key] = q, scale, packed
            q, scale, packed = prepared if prepared is not None else self.quantized[key]
            partials = (
                self.temp(n * (8 if channel_input and input_gate else k // 128), max_rows=8)
                if native and mode < 2 and n <= 4608
                else 0
            )
            projection = "Linear"
            layout = partials or expert_format
            # The verifier keeps per-group activation scales, but each
            # output channel can reuse its weight scale for all K groups.
            if (self.short and not self.single_decode and native and mode in (2, 3)
                    and entry.get("output_channel_scale") and not entry.get("storage")):
                layout = EXPERT_CHANNEL_SCALE
            if decode_gate_up or decode_down:
                projection = "DecodeGateUp" if decode_gate_up else "DecodeExpertDown"
                layout = int(entry.get("output_channel_scale", False))
            return self.vector(
                projection,
                route_count * n,
                q,
                self.w(name),
                self.w(name + ".scale"),
                scale,
                DENSE_CHANNEL_SCALE if channel_input else selected,
                tiles,
                layout,
                routes,
                packed,
                n=n,
                k=k,
                mode=mode or 1,
            )
        if not self.short and not self.single_decode and "sink_panel" in entry:
            return self.vector("Linear", n, x, self.w(name), entry["sink_panel"], k=k)
        if entry.get("layout") == "control_down_half":
            return self.vector("CachedControlDown", n, x, self.w(name), k=k)
        if not self.short and "router_ptr" in entry:
            return self.vector(
                "RouterProjection",
                n,
                x,
                self.w(name),
                self.temp(k, row_multiple=64),
                entry["router_ptr"],
                k=k,
            )
        return self.vector("Linear", n, x, self.w(name), k=k)

    def mix(self, blocks, query):
        if len(blocks) > 5:
            raise ValueError("AttnRes stack overflow")
        return self.vector("Mix", H, query, *blocks, n=len(blocks))

    def conv(self, x, prefix, visit, stream, width, dynamic=None, residual=0):
        state = self.state((visit, stream), self.engine.conv_span * width * 4)
        if dynamic is None:
            w, delta = self.w(prefix + ".weight"), 0
        else:
            w = self.w(prefix + ".static_w")
            delta = self.linear(dynamic, prefix + ".weight_proj")
        return self.vector(
            "ConvState",
            width,
            x,
            w,
            state,
            delta,
            residual,
            k=self.engine.conv_span,
            mode=int(dynamic is not None),
        )

    def blend(self, dest, msg, prefix, packed_inputs=None):
        down_name = prefix + ".down_weight"
        down = self.engine.index[down_name]
        packed = down.get("layout") == "control_down_half"
        if packed and self.single_decode:
            inner = self.vector("DecodeControlDown", 64, dest, self.w(down_name), msg, k=2 * H)
        elif packed and not self.short and self.engine.chunk >= COMPACT_PREFILL_MIN_ROWS:
            saved = packed_inputs.get(dest) if packed_inputs is not None else None
            if saved is None:
                pair, scales = self.temp(2 * H, row_multiple=32), self.temp(2)
                if packed_inputs is not None:
                    packed_inputs[dest] = pair, scales
            else:
                pair, scales = saved
            self.emit(
                "PairNorm",
                pair,
                dest,
                msg,
                scales,
                n=2 * H,
                k=H,
                mode=2 if saved is not None else 1,
            )
            inner = self.vector(
                "CachedControlDown",
                64,
                pair,
                self.w(down_name),
                dest,
                msg,
                scales,
                self.w(down_name) + 64 * 2 * H * 2,
                0,
                self.temp(64 * (2 * H // 256)),
                k=2 * H,
            )
        else:
            pair = self.vector("PairNorm", 2 * H, dest, msg, k=H)
            inner = self.linear(pair, down_name)
        forget_name = prefix + ".forget_weight"
        gain_name = prefix + ".gain_weight"
        return self.vector(
            "ControllerBlend",
            H,
            inner,
            self.w(forget_name),
            self.w(gain_name),
            dest,
            msg,
            k=64,
            mode=int(self.engine.index[forget_name].get("paired_gates", False)),
        )

    def attention_controllers(self, dests, messages, layer):
        names = [layer + ".controllers." + suffix for suffix in ("attn", "k", "v")]
        if self.short and all(
            self.engine.index[name + ".down_weight"].get("layout") == "control_down_half"
            for name in names
        ):
            outputs = [self.temp(H) for _ in names]
            workspace = self.temp(3 * (2 * H + 64))
            self.emit("ParallelControllers", *outputs, *dests, *messages, workspace)
            self.emit(
                "ControllerWeights",
                *(
                    self.w(name + suffix)
                    for suffix in (".down_weight", ".forget_weight", ".gain_weight")
                    for name in names
                ),
                mode=sum(1 << i for i, name in enumerate(names)
                         if self.engine.index[name + ".forget_weight"].get("paired_gates")),
            )
            return outputs
        # Local Q/K/V controllers share the destination residual. Keep its
        # packed half in place as each controller replaces the message half.
        packed_inputs = {}
        return [self.blend(dest, msg, name, packed_inputs)
                for dest, msg, name in zip(dests, messages, names)]

    def attention_projections(self, streams, prefix):
        names = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn")
        outputs = [self.temp(n) for n in (3072, 1024, 1024, 384, 3072)]
        sources = list(dict.fromkeys(streams))
        source_map = sources.index(streams[1]) | (sources.index(streams[2]) << 2)
        # Eight query rows, g128, 67 output tiles of 128 channels.
        verify_weights = getattr(self.engine, "verify_weights", {})
        if verify_weights:
            size = 3 * (H // 4 + 1) * 8 + 67 * 3 * 8 * 128
        else:
            size = 3 * 18 * 33 * 8 + 67 * 18 * 8 * 128
        workspace = self.temp(size, max_rows=1)
        self.emit(
            "AttentionProjections",
            *outputs,
            *sources,
            *([0] * (3 - len(sources))),
            workspace,
            n=len(sources),
            k=H if verify_weights else 0,
            mode=source_map,
        )
        keys = [
            f"{prefix}.{name}.weight{suffix}"
            for name in names for suffix in ("", ".scale")
        ]
        if verify_weights:
            ptrs = [verify_weights[key].data_ptr() for key in keys]
        else:
            ptrs = [self.w(key) for key in keys]
        self.emit("ProjectionWeights", *ptrs)
        return dict(zip(names, outputs))

    def attention(self, streams, prefix, visit, local):
        batch = self.attention_projections(streams, prefix) if self.short else {}

        def proj(src, suffix):
            if suffix in batch:
                return batch[suffix]
            return self.linear(src, prefix + "." + suffix + ".weight")

        setup_start = len(self.code)
        qx, kx, vx = streams
        scales = self.temp(24)
        packed = self.emit(
            "ClipQuery",
            self.temp(3072, 1),
            proj(qx, "wq_du"),
            scales,
            self.w(prefix + ".q_l2_clip.scale"),
            n=24,
            k=128,
            mode=int(not local),
        )
        raw_relative = proj(qx, "wr_du")
        relative_scale = self.w(prefix + ".rel_l2_clip.scale")
        basis = self.w(prefix + ".rel_logits_proj.proj")
        rel = self.temp(24 * 1024)

        def project_relative():
            self.emit("VerifyRelative", rel, raw_relative, basis, relative_scale,
                      n=24 * 1024, k=int(not batch and self.engine.chunk >= COMPACT_PREFILL_MIN_ROWS), mode=int(not local))

        early_relative = self.short or self.single_decode
        if early_relative:
            project_relative()
        sink = proj(qx, "attn_sink_proj")
        k = self.conv(
            proj(kx, "wk_dv"),
            prefix + ".k_sconv",
            visit,
            "k",
            1024,
            None if local else kx,
        )
        k_instruction = len(self.code) - 1
        v = self.conv(
            proj(vx, "wv_dv"),
            prefix + ".v_sconv",
            visit,
            "v",
            1024,
            None if local else vx,
        )
        if self.engine.chunk >= COMPACT_PREFILL_MIN_ROWS and not self.short and not self.single_decode:
            # Compute both projections before their independent convolutions.
            # The compact grid consumes these two children and NormalizeCache
            # together. Other grid sizes execute each instruction in order.
            conv = self.code.pop(k_instruction)
            self.code.insert(-1, (OPS.index("PrefillKVConv"), *conv[1:]))
        capacity = (
            min(self.engine.max_len, 1024 + self.engine.chunk)
            if local
            else self.engine.max_len
        )
        # Prefill and decode share 64-key tiles, including the local ring.
        capacity = (capacity + 63) // 64 * 64
        # The short program and native decoder read the layer's durable ring.
        # During a long prefill one wider ring serves each local visit in turn.
        # A verified block can overwrite its rejected suffix. Keep enough
        # complete panels to read a full window at the earliest such row.
        rewind = self.engine.conv_span - 3
        staged = local and rewind <= 64 and self.engine.chunk >= 2048 and capacity > 1152
        retained = 1152 if staged else capacity
        kv = self.state((visit, "kv"), retained * 8 * 260)
        local_history = []
        if staged and not (self.short or self.single_decode):
            local_history = [kv, retained, rewind]
            # Only the durable per-layer ring crosses a visit. The staged
            # cache can share storage with later expert and controller phases.
            kv = self.temp(capacity * 8 * 260, 1, max_rows=1)
        else:
            capacity = retained
        self.emit(
            "NormalizeCache",
            kv,
            k,
            v,
            *local_history,
            n=capacity,
            k=64,
        )
        if batch:
            # The five packed projections already produced Q, K, V and the
            # relative query. All remaining setup work fits in disjoint CUs.
            count = len(self.code) - setup_start
            kinds = [OPS[ins[0]] for ins in self.code[setup_start:]]
            conv = ["ConvState"] if local else ["Linear", "ConvState"]
            narrow = [(n, k, mode) for op, n, k, mode, _ in self.code[setup_start:] if OPS[op] == "Linear"]
            expected = [(24, H, 0)] + ([] if local else [(32, H, 0)] * 2)
            if narrow == expected and kinds == ["ClipQuery", "VerifyRelative", "Linear", *conv, *conv, "NormalizeCache"]:
                opcode = "DecodeAttentionSetup" if self.single_decode else "VerifyAttentionSetup"
                early_narrow = int(not self.single_decode and bool(self.engine.verify_weights))
                self.code.insert(setup_start, (OPS.index(opcode), count, early_narrow, int(not local), []))
        splits = 8 if local else 64
        parts = self.temp(24 * splits * 130, max_rows=15)
        packed_kv = 0
        # Mode 2 uses signed dots with an exact probability zero-point correction
        # per V column. Both commands must agree on their packed panel layout.
        byte_pv = 2 if self.engine.byte_prefill_pv and not (local or self.short or self.single_decode) else 0
        if self.engine.chunk >= COMPACT_PREFILL_MIN_ROWS and not self.single_decode:
            # PrepareAttention materializes these panels for just one layer
            # visit. The short verifier reads the compact KV cache directly.
            span = self.engine.max_len
            if local:
                # Up to 63 older keys share the first live 64-key block.
                span = min(span, self.engine.chunk + 1023 + 63)
            panels = (span + 63) // 64 * 8 if not self.short else 0
            packed_bytes = panels * 25600
            if byte_pv == 2 and self.engine.chunk >= 2048:
                # A tile on the 1024-key boundary can be near early queries
                # and distant for later ones. Keep both V representations.
                byte_pv = 6
                # Early prefixes can retain up to 4095 preceding positions
                # in FP16 on the general grid. Later chunks need fewer.
                near = min(panels, ((self.engine.chunk + 4095 + 63) // 64) * 8)
                packed_bytes -= (panels - near) * (25600 - 17920)
                packed_bytes += ((self.engine.chunk + 63) // 64) * 8 * 17 * 128 * 4
            packed_kv = self.temp(max(1, packed_bytes), 1, max_rows=1)
            self.emit(
                "PrepareAttention",
                packed_kv,
                kv,
                byte_pv,
                *local_history,
                n=capacity,
                k=64,
                mode=int(local),
            )
        # The bias has 24 x 1024 floats per row. Materialize it only
        # after the independent K/V projections release their workspace.
        if not early_relative:
            project_relative()
        kv_layout = 2 if self.engine.features is None else 1
        if self.single_decode:
            # Saving four draft features leaves the underlying compact KV
            # representation identical to ordinary one-token generation.
            kv_layout = 3
        value = self.vector(
            "Attention",
            3072,
            byte_pv,
            kv,
            rel,
            sink,
            packed,
            scales,
            parts,
            packed_kv,
            kv_layout,
            n=capacity,
            k=splits,
            mode=int(local),
        )
        self.emit("MergeAttention", value, parts, k=splits, mode=int(kv_layout == 3 and not local))
        return self.linear(
            value, prefix + ".wo_ud.weight", input_gate=proj(qx, "gate_attn")
        )

    def group_experts(self, ids):
        chunk = self.engine.chunk
        scratch = 0
        if chunk >= COMPACT_PREFILL_MIN_ROWS:
            # One rank per routed slot and 128 expert counts per 32 tokens.
            scratch = self.temp(8 * chunk + 128 * ((chunk + 31) // 32), max_rows=1)
        return self.emit("Group", self.temp(256), ids, scratch)

    def moe(self, x, prefix, residual=None, visit=None):
        gate = prefix + ".gate.weight"
        ids, weights = self.temp(8), self.temp(8)
        w13 = prefix + ".experts.w13_weight"
        prepared = None
        router = self.engine.index[gate].get("decode_router") if self.single_decode else None
        grouped = self.short and self.engine.index[w13].get("layout") == "n128_k4"
        if grouped:
            q, scales = self.temp(H, 1), self.temp(H // 128)
            packed = self.temp(1, 1, max_rows=1)
            if router:
                routes = tiles = 0
                self.emit("DecodeRouter", ids, x, router, self.w(prefix + ".gate.bias"),
                          weights, q, scales, self.temp(128), mode=1)
            else:
                scores = self.linear(x, gate)
                routes, tiles = self.temp(256), self.temp(130)
                self.emit("VerifyMoeInput", ids, scores, self.w(prefix + ".gate.bias"),
                          weights, routes, tiles, q, x, scales, mode=int(self.single_decode))
            prepared = q, scales, packed
        else:
            scores = self.linear(x, gate)
            self.emit("Route", ids, scores, self.w(prefix + ".gate.bias"), weights)
            routes = self.group_experts(ids)
            tiles = self.emit("Tiles", self.temp(130), routes)
        gu = self.linear(
            x,
            w13,
            prepared=prepared,
            selected=ids,
            mode=2,
            tiles=tiles,
            routes=routes,
        )
        w2 = prefix + ".experts.w2_weight"
        fused = self.engine.index[w2].get("layout") == "n128_k4"
        act = gu if fused else self.vector("SwiGLU", 8 * 1152, gu, weights)
        out = self.linear(
            act,
            w2,
            selected=ids,
            mode=3,
            tiles=tiles,
            routes=routes,
            activation_weight=weights if fused else 0,
        )
        if residual is None:
            return self.vector("Combine", H, out)
        ring = self.state((visit, "mlp"), self.engine.conv_span * H * 4)
        return self.vector(
            "MoeResidual", H, out, self.w(prefix + "_sconv.weight"),
            ring, residual, k=self.engine.conv_span,
        )

    def backbone(self):
        # Block states and message banks hold normalized vectors; partial is raw.
        partial = self.norm(
            self.vector("Embed", H, self.w("embed.weight")),
            weight=self.w("embed_norm.weight"),
        )
        blocks = []
        bank = None
        sequence = list(range(18)) + list(range(6, 18)) * 2 + list(range(18, 24))
        for visit, i in enumerate(sequence):
            if self.engine.features is not None and visit in (5, 23, 41):
                self.emit(
                    "Capture",
                    self.engine.features.data_ptr(),
                    partial,
                    n=len(self.engine.features),
                    mode=(5, 23, 41).index(visit),
                )
            if visit == 6:
                prelude_partial, prelude_blocks = partial, list(blocks)
            if visit in (18, 30):
                bank = [blocks[-1], self.norm(partial)]
                partial, blocks = prelude_partial, list(prelude_blocks)
            if visit == 42:
                bank = None
            local = i % 6 != 5
            layer = f"layers.{i}"
            normalized = self.norm(partial)
            if i == 0:
                dests = [partial]
            else:
                q = self.w(f"attn_res.attn_queries.{i - 1}")
                dests = [
                    self.mix([*blocks, normalized], q + j * H * 4)
                    for j in range(1 if local else 3)
                ]
            if local:
                dests *= 3
            if bank:
                q = self.w("middle_cycle_cross_pass_queries") + (i - 6) * 2 * H * 4
                kv = self.w("middle_cycle_cross_pass_kv_queries") + (i - 6) * 2 * H * 4
                msg = [self.temp(H) for _ in range(4)]
                self.emit("BankMix", *msg, *bank, q, kv, kv + H * 4, q + H * 4)
                dests = self.attention_controllers(dests, msg[:3], layer)
            norms = (
                ["attn_norm"] * 3
                if local
                else ["q_input_norm", "k_input_norm", "v_input_norm"]
            )
            streams = [
                self.norm(d, weight=self.w(layer + "." + s + ".weight"))
                for d, s in zip(dests, norms)
            ]
            attn = self.attention(streams, layer + ".attn", visit, local)
            starts_block = i % 6 == 0
            residual = self.conv(
                attn, layer + ".attn_sconv", visit, "attn", H,
                residual=0 if starts_block else partial,
            )
            if starts_block:
                blocks.append(normalized)
            x = self.mix(
                [*blocks, self.norm(residual)], self.w(f"attn_res.mlp_queries.{i}")
            )
            if bank:
                x = self.blend(x, msg[3], layer + ".controllers.mlp")
            partial = self.moe(
                self.norm(x, weight=self.w(layer + ".mlp_norm.weight")),
                layer + ".mlp", residual=residual, visit=visit,
            )
        final = self.mix([*blocks, self.norm(partial)], self.w("attn_res.output_query"))
        hidden = self.norm(final, weight=self.w("norm.weight"))
        if self.engine.features is not None:
            self.emit(
                "Capture",
                self.engine.features.data_ptr(),
                hidden,
                n=len(self.engine.features),
                mode=3,
            )
        self.emit("Output", 0, hidden, n=H)
        return hidden

    def head(self, raw=False, hidden=None):
        x = self.vector("Input", H) if hidden is None else hidden
        stride = (
            (VOCAB + 127) // 128 * 128
            if self.engine.index["unembed.weight"].get("layout")
            else VOCAB
        )
        logits = self.linear(x, "unembed.weight", limit=stride)
        if hidden is None:
            self.emit("Output" if raw else "Softcap", 0, logits, n=VOCAB, k=stride, mode=1)
        elif not self.single_decode:
            # Two wave maxima per workgroup per target row.
            self.emit("VerifyLogits", self.temp(2 * 2 * 60), logits, n=VOCAB, k=stride)
        else:
            # Each of the 240 resident waves writes one (score, token) pair.
            self.emit("DecodeLogits", self.temp(2 * 240), logits, n=VOCAB)

    def pack_decode_projection_norms(self):
        norms = {}
        for op, n, k, _, args in self.code:
            if OPS[op] == "Norm" and (n, k) == (1, H) and len(args) == 3:
                norms[args[0]] = args
            elif OPS[op] == "AttentionProjections" and k == H:
                mask = 0
                for i in range(n):
                    norm = norms.get(args[5 + i])
                    if norm is None:
                        continue
                    if len(norm) == 3:
                        norm.append(self.temp(H // 4 + 1, max_rows=1))
                    args[5 + i] = norm[3]
                    mask |= 1 << i
                if mask:
                    args.append(mask)

    def fuse_decode_output(self):
        # Each intermediate occurs twice, once at its producer and once at
        # its sole consumer. External buffers and shared outputs stay visible.
        uses = Counter(v for _, _, _, _, args in self.code for v in args
                       if isinstance(v, Temp))
        code = []
        for ins in self.code:
            op, n, span, mode, conv = ins
            if len(code) >= 2 and OPS[op] == "ConvState" and (n, mode) == (H, 0):
                qop, rows, qk, qm, q = code[-2]
                pop, cols, depth, pm, proj = code[-1]
                if (OPS[qop] == "QuantizeGated" and (rows, qk, qm) == (1, 3072, 1)
                        and len(q) == 9 and q[8] == DENSE_CHANNEL_SCALE
                        and OPS[pop] == "Linear" and (cols, depth, pm) == (H, 3072, 1)
                        and len(proj) == 10 and proj[5] == DENSE_CHANNEL_SCALE
                        and proj[9] == q[3] and uses[q[3]] == 2
                        and conv[1] == proj[0] and uses[proj[0]] == 2):
                    args = [conv[0], q[1], proj[2], proj[3], conv[2], conv[3], conv[5], q[7]]
                    if len(code) >= 4 and isinstance(q[1], Temp) and uses[q[1]] == 3:
                        attn, merge = code[-4:-2]
                        if (OPS[attn[0]] == "Attention" and OPS[merge[0]] == "MergeAttention"
                                and merge[2] in (8, 64) and merge[2] == attn[2]
                                and merge[4] == [q[1], attn[4][7]] and attn[4][0] == q[1]):
                            maxima = self.temp(48)
                            code[-3] = (*merge[:4], [*merge[4], q[7], maxima])
                            args[7:] = [0, maxima]
                    code[-2:] = [(OPS.index("DecodeOutputConv"), H, depth, span, args)]
                    continue
            code.append(ins)
        self.code = code

    def fuse_decode_vocabulary(self):
        if len(self.code) < 4:
            return
        out, quant, linear, head = self.code[-4:]
        if [OPS[row[0]] for row in (out, quant, linear, head)] != [
                "Output", "QuantizePacked", "Linear", "DecodeLogits"]:
            return
        q, w, h = quant[4], linear[4], head[4]
        if (out[1:4] == (H, 0, 0) and quant[1:4] == (1, H, 1)
                and linear[1:4] == ((head[1] + 127) // 128 * 128, H, 1)
                and len(q) == 8 and not any(q[4:]) and len(w) == 10
                and out[4][1] == q[1] and w[1] == q[0] and w[4] == q[2]
                and q[3] and q[3] == w[9] and h[1] == w[0]):
            self.code[-4:] = [(OPS.index("DecodeVocabulary"), head[1], H, 0,
                               [h[0], q[1], w[2], w[3], getattr(self.engine, "host_winner_address", 0)])]

    def fuse_decode_experts(self):
        # The down projection can pack its own input when each gate output,
        # quantized row, scale and tile has a single consumer.
        uses = Counter(v for _, _, _, _, args in self.code for v in args if isinstance(v, Temp))
        code = []
        for ins in self.code:
            op, n, depth, mode, args = ins
            if len(code) >= 2 and OPS[op] == "DecodeExpertDown" and (n, depth, mode) == (H, 1152, 3):
                guop, gn, gk, gm, gu = code[-2]
                qop, qn, qk, qm, q = code[-1]
                if (OPS[guop] == "DecodeGateUp" and (gn, gk, gm) == (2304, H, 2)
                        and OPS[qop] == "QuantizePacked" and (qn, qk, qm) == (3, 1152, 8)
                        and len(q) == 8 and q[7] == 2 and q[6]
                        and q[1] == gu[0] and uses[gu[0]] == 2 and args[5] == gu[5]
                        and args[1] == q[0] and uses[q[0]] == 2
                        and args[4] == q[2] and uses[q[2]] == 2 and args[9] == q[3]
                        and uses[q[3]] == 2 and not gu[6] and not gu[8]):
                    activations = self.temp(8 * 1152)
                    maxima = self.temp(8 * 1152 // 32)
                    gate, down = list(gu), list(args)
                    gate[0], gate[6], gate[8] = activations, q[6], maxima
                    down[1], down[4], down[9] = activations, maxima, 0
                    code[-2:] = [
                        (OPS.index("DecodeGateActivation"), gn, gk, gm, gate),
                        (OPS.index("DecodeDownActivation"), n, depth, mode, down),
                    ]
                    continue
            code.append(ins)
        self.code = code

    def group_short_rows(self):
        # Each child operates on one complete hidden row in one workgroup.
        # Keep a producer and its consumers on the same CU. Separate chains
        # can run concurrently until the next whole-grid operation.
        def row_op(ins):
            op, n, k, _, _ = ins
            name = OPS[op]
            return ((name == "Norm" and (n, k) == (1, H))
                    or (name in ("Mix", "MixNorm") and 2 <= n <= 5)
                    or name == "BankMix")

        # Each middle pass reuses its two bank vectors across twelve visits.
        # Their learned queries are constants, so all twelve messages can be
        # scored as soon as the first consumer reaches the pass.
        banks = {}
        for ins in self.code:
            if OPS[ins[0]] == "BankMix":
                banks.setdefault(tuple(ins[4][4:6]), []).append(ins)
        reads = Counter(arg for *_, args in self.code for arg in args[1:] if isinstance(arg, Temp))
        ordered = []
        for ins in self.code:
            if OPS[ins[0]] == "BankMix":
                ordered.extend(banks.pop(tuple(ins[4][4:6]), ()))
            else:
                ordered.append(ins)
        self.code = ordered
        code = []
        pos = 0
        while pos < len(self.code):
            end = pos
            while end < min(pos + 10, len(self.code)) and row_op(self.code[end]):
                end += 1
            # Publish a shared row before its independent readers. Otherwise
            # the dependency would bind every branch to the producer's CU.
            for i in range(pos, end - 1):
                op, _, _, _, args = self.code[i]
                if OPS[op] != "BankMix" and sum(
                    args[0] in later[4][1:] for later in self.code[i + 1:end]
                ) > 1:
                    end = i + 1
                    break
            if self.single_decode and end > pos and end < len(self.code):
                router = self.code[end]
                last = self.code[end - 1]
                output = last[4][0]
                # The router and its W13 input quantizer share the normalized row.
                # Let each consumer workgroup build it in LDS from the same inputs.
                if (OPS[router[0]] == "DecodeRouter" and router[4][1] == output
                        and isinstance(output, Temp) and reads[output] == 1):
                    length = end - pos
                    norm = self.code[pos]
                    mix = length == 2 and OPS[last[0]] == "MixNorm"
                    if (OPS[norm[0]] == "Norm" and (length == 1 or
                            (mix and norm[4][0] == last[4][1 + last[1]]))):
                        scratch = self.temp(last[1]) if mix else 0
                        code.append((OPS.index("DecodeRouterInput"), length, 0, 0, [scratch]))
                        code.extend(self.code[pos:end + 1])
                        pos = end + 1
                        continue
            if end <= pos + 1:
                code.append(self.code[pos])
                pos += 1
                continue
            children = self.code[pos:end]
            if len(children) == 2:
                norm, mix = children
                if (OPS[norm[0]] == "Norm" and OPS[mix[0]] in ("Mix", "MixNorm")
                        and norm[4][0] == mix[4][1 + mix[1]]):
                    code.append((OPS.index("DecodeResidualMix"), 2, mix[1], 0,
                                 [self.temp(mix[1])]))
                    code.extend(children)
                    pos = end
                    continue
            chains = []
            for i, (op, _, _, _, args) in enumerate(children):
                outputs = 4 if OPS[op] == "BankMix" else 1
                produced = set(args[:outputs])
                mask = 1 << i
                remaining = []
                for owned, jobs in chains:
                    if owned.intersection(args[outputs:]):
                        produced.update(owned)
                        mask |= jobs
                    else:
                        remaining.append((owned, jobs))
                chains = [*remaining, (produced, mask)]
            code.append((OPS.index("DecodeRows"), len(children), len(chains), 0,
                         [mask for _, mask in chains]))
            code.extend(children)
            pos = end
        self.code = code

    def mark_captured_experts(self):
        # The final feature ring and the sampled vocabulary are the only
        # consumers of this suffix. Keep three extra inputs for the convolution.
        if self.engine.features is None:
            return
        tail = self.code[-13:]
        if [OPS[u[0]] for u in tail] != [
                "Route", "Group", "Tiles", "Quantize", "PackExpertInput", "ExpertGateUp",
                "QuantizePacked", "Linear", "MoeResidual", "Norm", "MixNorm", "Capture", "Output"]:
            return
        route, group, tiles, quant, pack, gate, act, down, residual, norm, mix, capture, output = tail
        ids, table, visits = route[4][0], group[4][0], tiles[4][0]
        if (group[3] == 1 and len(group[4]) == 4 and len(route[4]) == 5
                and group[4][1:] == [ids, route[4][4], visits] and tiles[4][1] == table
                and quant[1:4] == (EXPERT_CHANNEL_SCALE, H, 1) and len(quant[4]) == 4 and not quant[4][3]
                and pack[1:4] == (0, H, 2) and pack[4][1:] == [quant[4][0], quant[4][2], visits, table]
                and gate[1:4] == (2304, H, 2) and gate[4][4:] == [
                    quant[4][2], ids, visits, EXPERT_CHANNEL_SCALE, table, pack[4][0]]
                and act[4][1] == gate[4][0] and act[4][4:7] == [visits, table, route[4][3]]
                and down[1:4] == (H, 1152, 3) and down[4][1] == act[4][0]
                and down[4][4:] == [act[4][2], ids, visits, EXPERT_CHANNEL_SCALE, table, act[4][3]]
                and residual[1:4] == (H, self.engine.conv_span, 0) and residual[4][1] == down[4][0]
                and norm[1:4] == (1, H, 0) and len(norm[4]) == 3 and norm[4][1] == residual[4][0]
                and mix[1:4] == (5, H, 0) and mix[4][6] == norm[4][0]
                and capture[3] == 3 and capture[1] >= residual[2]
                and capture[4] == [self.engine.features.data_ptr(), mix[4][0]]
                and output[1:4] == (H, 0, 0) and output[4][1] == mix[4][0]):
            group[4].append(capture[1])

    def mark_sampled_attention(self):
        # The last attention convolution feeds the last four expert rows.
        # Mark this chain only when both dense projections use M64 W8A8
        # panels and the residual has no intermediate feature consumers.
        capture = int(self.engine.features is not None)
        ops = self.code[-22 - capture:-11 - capture]
        if [OPS[row[0]] for row in ops] not in (
            ["VerifyRelative", "Attention", "MergeAttention", "Linear", "QuantizeGated", "Linear",
             "ConvState", "Norm", "MixNorm", router, "Route"] for router in ("Linear", "RouterProjection")
        ):
            return
        relative, attn, merge, gate, pack, output, conv, norm, mix, router, route = ops
        if (relative[1] != 24 * 1024 or relative[2] not in (1, 3, 4) or relative[3] != 1
                or len(relative[4]) != 4 or attn[2:4] != (64, 0) or not attn[4][8]
                or attn[4][3] != relative[4][0] or merge[4][0] != attn[4][0]
                or gate[1:4] != (3072, H, 1) or output[1:4] != (H, 3072, 1)
                or not all(len(row[4]) == 10 and row[4][5] == DENSE_CHANNEL_SCALE and row[4][9]
                           for row in (gate, output))
                or pack[1:4] != (1, 3072, 1) or len(pack[4]) < 9 or pack[4][8] != DENSE_CHANNEL_SCALE
                or pack[4][1] != attn[4][0] or pack[4][7] != gate[4][0] or output[4][9] != pack[4][3]
                or conv[1:4] != (H, self.engine.conv_span, 0) or conv[4][1] != output[4][0]
                or norm[1:4] != (1, H, 0) or norm[4][1] != conv[4][0]
                or mix[1:4] != (5, H, 0) or mix[4][6] != norm[4][0]
                or router[4][1] != mix[4][0] or route[4][1] != router[4][0]):
            return
        if capture:
            # The validated expert suffix keeps this many feature rows. The
            # unfused output convolution is the only persistent consumer before it.
            group = self.code[-12]
            if (OPS[group[0]] == "Group" and len(group[4]) == 5
                    and group[4][4] == len(self.engine.features) and len(conv[4]) == 6):
                relative[4].append(group[4][4])
            return
        # A channel-scaled W13 can quantize just the four routed rows.
        # Check the slot table and input aliases before suppressing other rows.
        group, tiles, quant, packed, gu = self.code[-11:-6]
        tail_rows = (router[1:4] == (128, H, 0)
                     and [OPS[row[0]] for row in (group, tiles, quant, packed, gu)]
                     == ["Group", "Tiles", "Quantize", "PackExpertInput", "ExpertGateUp"]
                     and len(group[4]) >= 2 and len(tiles[4]) >= 2 and len(quant[4]) == 4
                     and len(packed[4]) == 5 and len(gu[4]) == 10
                     and (len(route[4]) == 4 or (len(route[4]) == 5 and len(group[4]) >= 3
                                                and route[4][4] == group[4][2]))
                     and route[4][0] == group[4][1] and tiles[4][1] == group[4][0]
                     and quant[1:4] == (EXPERT_CHANNEL_SCALE, H, 1)
                     and quant[4][1] == mix[4][0] and not quant[4][3]
                     and packed[4][1:5] == [quant[4][0], quant[4][2], tiles[4][0], group[4][0]]
                     and gu[4][5] == route[4][0] and gu[4][9] == packed[4][0])
        relative[4].append(2 if tail_rows else 1)

        self.mark_sampled_queries(relative, attn, gate)

    def mark_sampled_queries(self, relative, attention, gate):
        # Prune the query branch before the full K/V projections. All three
        # users of its packed input must consume the same trailing query tiles.
        branch = self.code[-43:-34]
        if [OPS[u[0]] for u in branch] != [
                "MixNorm", "MixNorm", "MixNorm", "Quantize", "PackExpertInput",
                "PrefillQueryProjection", "ClipQuery", "Linear", "Linear"]:
            return
        mix, _, _, quant, pack, wq, clip, rel, sink = branch
        ma, qa, pa, ca = mix[4], quant[4], pack[4], clip[4]
        projections = (wq, rel, gate)
        if not (mix[1:4] == (5, H, 0) and len(ma) == 8
                and quant[1:4] == (DENSE_CHANNEL_SCALE, H, 1)
                and len(qa) == 4 and qa[1] == ma[0] and qa[3]
                and pack[1:4] == (0, H, 0) and pa == [qa[3], qa[0], qa[2], 0, 0]
                and [r[1] for r in projections] == [3072, 384, 3072]
                and all(r[2:4] == (H, 1) and len(r[4]) == 10 and
                        r[4][5] == DENSE_CHANNEL_SCALE and
                        (r[4][1], r[4][4], r[4][9]) == (qa[0], qa[2], qa[3])
                        for r in projections)
                and clip[1:4] == (24, 128, 1) and len(ca) == 4 and ca[1] == wq[4][0]
                and relative[4][1] == rel[4][0] and sink[1:4] == (24, H, 0)
                and len(sink[4]) == 4 and sink[4][1] == ma[0] and sink[4][3]
                and attention[4][4:7] == [sink[4][0], ca[0], ca[2]]):
            return
        uses = Counter(v for *_, args in self.code for v in args[1:] if isinstance(v, Temp))
        # The scale destinations are non-leading arguments of their producers.
        expected = {ma[0]: 2, qa[0]: 4, qa[2]: 5, qa[3]: 4, wq[4][0]: 1,
                    ca[0]: 1, ca[2]: 2, rel[4][0]: 1, sink[4][0]: 1}
        if all(uses[v] == n for v, n in expected.items()):
            ma.append(1)
            qa.append(1)

    def bind_coded_gates(self):
        # The single-row experts and short routed projections decode directly
        # from W8 tables. Long prefills reuse the dense workspace.
        code = []
        dense = self.engine.expert_workspace.data_ptr()
        for i, instruction in enumerate(self.code):
            op, n, k, mode, args = instruction
            if OPS[op] in ("Linear", "ExpertGateUp", "DecodeGateUp", "DecodeGateActivation",
                           "DecodeExpertDown", "DecodeDownActivation"):
                desc = self.engine.coded_gates.get(args[2])
                if desc is not None:
                    native = self.single_decode and OPS[op] in ("DecodeGateActivation", "DecodeDownActivation")
                    short = self.short and not self.single_decode and OPS[op] in ("Linear", "ExpertGateUp") and args[9]
                    cached = self.engine.prefill_experts.get(desc)
                    if (native or short) and args[7] == 1:
                        # Single-row W13 reads coded weights efficiently. W2
                        # and the short verifier can reuse a resident W8 matrix.
                        if cached is not None and (short or mode == 3):
                            args[2] = cached
                        else:
                            args[2], args[7] = desc, 4
                    else:
                        resident = cached if self is self.engine.main else None
                        args[2] = resident if resident is not None else dense
                        # Keep the private quantize/pack/W13 sequence adjacent.
                        at = len(code)
                        while at and OPS[code[at - 1][0]] in ("Quantize", "PackExpertInput"):
                            at -= 1
                        routes = args[8] if not self.short and mode in (2, 3) else 0
                        # A 9–15 row main-program tail uses the same direct
                        # W8 lookup as the short verifier. Keep dense restoration
                        # available for M16/M64 and non-packed consumers.
                        direct_tail = bool(routes and args[9] and args[7] == EXPERT_CHANNEL_SCALE)
                        restore = [0 if resident is not None else dense, desc, args[5], routes]
                        # A channel-scaled W13 or W2 paired with the raw
                        # activation pack can expand cold experts in LDS.
                        if resident is None and direct_tail:
                            pack = None
                            if OPS[op] == "ExpertGateUp" and i + 1 < len(self.code):
                                pack = self.code[i + 1]
                            elif OPS[op] == "Linear" and mode == 3 and k == 1152 and i:
                                pack = self.code[i - 1]
                            if pack and OPS[pack[0]] == "QuantizePacked" and len(pack[4]) > 8 and pack[4][8]:
                                restore.append(1)
                        code.insert(at, (OPS.index("RestoreExpertGate"), n, k, int(direct_tail), restore))
            code.append(instruction)
        self.code = code

    def place_temporaries(self, first, last, lengths, by_lifetime=False):
        occupied = [set() for _ in self.code]
        offsets = {}
        size = 0
        if by_lifetime:
            order = sorted(first, key=lambda v: (-lengths[v] * (last[v] - first[v] + 1),
                                                 -lengths[v], first[v]))
        else:
            order = sorted(first, key=lambda v: (-lengths[v], first[v] - last[v], first[v]))
        for v in order:
            length = lengths[v]
            span = occupied[first[v]:last[v] + 1]
            at = 0
            for start, stop in sorted(set().union(*span)):
                if at + length <= start:
                    break
                at = max(at, stop)
            stop = at + length
            offsets[v] = at
            size = max(size, stop)
            for active in span:
                active.add((at, stop))
        return offsets, size

    def widen_prefill_buffers(self, first, last, lengths, offsets, size, full_lengths):
        """Fit full-width projections at individual visits within the original arena."""
        if not full_lengths:
            return offsets, size, set()
        # A tensor can grow only if the peak live bytes across its entire
        # interval, including the additional rows or channels, fit the budget.
        change = [0] * (len(self.code) + 1)
        for v, length in lengths.items():
            change[first[v]] += length
            change[last[v] + 1] -= length
        live = list(accumulate(change))
        spare = {v: size - max(live[first[v]:last[v] + 1]) - (wide - lengths[v])
                 for v, wide in full_lengths.items()}
        candidates = sorted((v for v in spare if spare[v] >= 0),
                            key=lambda v: (-spare[v], first[v]))
        # The live-byte bound does not include fragmentation. Try all feasible
        # visits first, then successively smaller prefixes if placement overflows.
        best_offsets, best_size = offsets, size
        lo, hi = 0, len(candidates)
        count = hi
        while lo < hi:
            trial = lengths.copy()
            for v in candidates[:count]:
                trial[v] = full_lengths[v]
            layout, used = self.place_temporaries(first, last, trial)
            if used > size:
                layout, used = self.place_temporaries(first, last, trial, by_lifetime=True)
            if used <= size:
                best_offsets, best_size = layout, used
                lo = count
            else:
                hi = count - 1
            count = (lo + hi + 1) // 2
        return best_offsets, best_size, set(candidates[:lo])

    def compile(self, chunk, arena=None, band_experts=False):
        # A Mix result can have several users in a controller. Fuse only
        # the ones read exclusively by a single hidden-width RMSNorm.
        producers = {
            args[0]: (i, n, args)
            for i, (op, n, k, mode, args) in enumerate(self.code)
            if OPS[op] == "Mix" and 2 <= n <= 5
        }
        uses = {}
        for op, n, k, mode, args in self.code:
            for value in args[1:]:
                if value in producers:
                    uses[value] = uses.get(value, 0) + 1
        removed = set()
        for i, (op, n, k, mode, args) in enumerate(self.code):
            if OPS[op] != "Norm" or (n, k) != (1, H) or uses.get(args[1]) != 1:
                continue
            source, count, mix = producers[args[1]]
            self.code[i] = (
                OPS.index("MixNorm"), count, H, 0, [args[0], *mix[1:], args[2]]
            )
            removed.add(source)
        self.code = [ins for i, ins in enumerate(self.code) if i not in removed]
        if self.single_decode:
            self.pack_decode_projection_norms()
            self.fuse_decode_output()
            self.fuse_decode_experts()
            self.fuse_decode_vocabulary()
        if self.short and not self.single_decode:
            # The short local merge may replace its private result with the
            # gated values. Older and single-position grids read the raw row.
            uses = Counter(v for *_, args in self.code for v in args if isinstance(v, Temp))
            for attn, merge, quant in zip(self.code, self.code[1:], self.code[2:]):
                ma, qa = merge[4], quant[4]
                if (OPS[attn[0]] == "Attention" and attn[2:4] == (8, 1)
                        and OPS[merge[0]] == "MergeAttention" and merge[2] == 8
                        and ma == [attn[4][0], attn[4][7]] and isinstance(ma[0], Temp)
                        and uses[ma[0]] == 3 and OPS[quant[0]] == "QuantizeGated"
                        and quant[1:4] == (1, 3072, 1) and len(qa) == 9
                        and qa[1] == ma[0] and qa[7] and qa[8] == DENSE_CHANNEL_SCALE):
                    peaks = self.temp(24)
                    ma.extend((0, 0, qa[7], peaks))
                    qa.append(peaks)
        if self.short or self.single_decode:
            self.group_short_rows()
        if band_experts and chunk >= 2048:
            for conv, value, cache, prepare in zip(self.code, self.code[1:], self.code[2:], self.code[3:]):
                if (OPS[conv[0]] == "PrefillKVConv" and conv[3] == 0 and len(conv[4]) == 6
                        and OPS[value[0]] == "ConvState" and value[1:4] == conv[1:4]
                        and OPS[cache[0]] == "NormalizeCache" and len(cache[4]) == 6
                        and OPS[prepare[0]] == "PrepareAttention" and prepare[1:4] == (cache[1], 64, 1)
                        and cache[4][1:3] == [conv[4][0], value[4][0]]
                        and prepare[4][1:] == [cache[4][0], 0, *cache[4][3:]]):
                    # Starting the prepared panels here keeps both convolution
                    # inputs live while the aligned long path writes attention KV.
                    conv[4].append(prepare[4][0])
        packed_destinations = {}
        local_kv_projections = []
        local_projection_strips = set()
        rewind = (getattr(self.engine, "projection_rewind", False)
                  and self.engine.conv_span <= 64)
        if (band_experts and getattr(self.engine, "projected_local_kv", False)
                and (self.engine.conv_span == 3 or rewind)):
            uses = Counter(v for *_, args in self.code for v in args[1:] if isinstance(v, Temp))
            for i in range(2, len(self.code)):
                conv = self.code[i]
                if OPS[conv[0]] != "PrefillKVConv" or len(conv[4]) != 7 or conv[2:4] != (self.engine.conv_span, 0):
                    continue
                # Separate K and V streams may quantize and pack V after the K
                # projection. Both are private temporaries. Prepare V first so
                # the paired products can read their respective packed panels.
                key_at = i - 2
                if i >= 4 and [OPS[r[0]] for r in self.code[i - 3:i - 1]] == ["Quantize", "PackExpertInput"]:
                    key_at = i - 4
                key, value = self.code[key_at], self.code[i - 1]
                if (all(OPS[op] == "Linear" and (n, k, mode) == (1024, H, 1)
                        and len(p) == 10 and p[5] == DENSE_CHANNEL_SCALE and isinstance(p[9], Temp)
                        and isinstance(p[0], Temp) and uses[p[0]] == 1
                        for op, n, k, mode, p in (key, value))
                        and key[4][0] == conv[4][1] and value[4][0] == self.code[i + 1][4][1]
                        and all(key[4][0] not in r[4] and r[4][0] not in key[4]
                                for r in self.code[key_at + 1:i - 1])):
                    if key_at != i - 2:
                        self.code.insert(i - 2, self.code.pop(key_at))
                    local_projection_strips.update((key[4][0], value[4][0]))
                    conv[4].append(1)
                    local_kv_projections.append(i)
                    packed_destinations[i - 2] = [value[4][0], conv[4][6]]
        # Sampled DFlash2 attention already trims the final output projection
        # to its feature window. Fuse the other private output projections.
        captured_conv = None
        if band_experts and self.engine.features is not None and rewind:
            captured_conv = next((r for r in reversed(self.code)
                                  if OPS[r[0]] == "ConvState" and r[1] == H), None)
        output_conv_tails = set()
        packed_routes = set()
        packed_tile_lists = set()
        sliced_bias = {}
        if chunk >= COMPACT_PREFILL_MIN_ROWS:
            uses = Counter(v for *_, args in self.code for v in args[1:] if isinstance(v, Temp))
            # A private K/V RMSNorm can write its final transposed INT8
            # panel directly. The ordinary grid still uses the FP32 row.
            private_norms = {
                args[0]: args for op, n, k, mode, args in self.code
                if OPS[op] == "Norm" and (n, k, mode) == (1, H, 0)
                and len(args) == 3 and args[2] and uses[args[0]] == 1
            }
            for i, (ins, following) in enumerate(zip(self.code, self.code[1:])):
                op, n, k, mode, args = ins
                cop, cn, ck, _, clip = following
                if (OPS[op] == "Quantize" and (n, k, mode) == (DENSE_CHANNEL_SCALE, H, 1)
                        and len(args) == 4 and args[3] and args[1] in private_norms
                        and OPS[cop] == "PackExpertInput" and following[2:4] == (H, 0)
                        and clip[:3] == [args[3], args[0], args[2]]):
                    private_norms[args[1]].extend((0, args[3]))
                    args.extend((0, 1))
                if (chunk >= PREFILL_BIAS_ROWS and OPS[op] == "VerifyRelative"
                        and (n, k) == (24 * 1024, 1) and mode in (0, 1) and OPS[cop] == "Attention"
                        and following[3] == 1 - mode and len(clip) == 10 and clip[8]
                        and clip[3] == args[0] and isinstance(args[0], Temp) and uses[args[0]] == 1):
                    if chunk > PREFILL_BIAS_ROWS:
                        self.code[i] = (op, n, 3, mode, args)
                    sliced_bias[args[0]] = i
                if (OPS[op] == "Route" and len(args) == 4 and OPS[cop] == "Group"
                        and len(clip) == 3 and clip[1] == args[0] and clip[2]):
                    # Selection can produce the stripe ranks in the same CTA.
                    # Naming the workspace here starts its lifetime before Route.
                    args.append(clip[2])
                if (OPS[op] == "Group" and len(args) == 3 and args[2]
                        and OPS[cop] == "Tiles" and clip[1] == args[0]):
                    # Scatter writes the grouped slots while a wave builds
                    # the tile list. Both outputs must be live during Group.
                    args.append(clip[0])
                    if band_experts:
                        self.code[i] = (op, n, k, 1, args)
                        packed_routes.add(args[0])
                        packed_tile_lists.add(clip[0])
                if (band_experts and (self.engine.features is None or rewind)
                        and following is not captured_conv and OPS[op] == "Linear"
                        and (n, k, mode) == (H, 3072, 1) and len(args) == 10
                        and args[5] == DENSE_CHANNEL_SCALE and args[9]
                        and OPS[cop] == "ConvState" and (cn, ck, following[3]) == (H, self.engine.conv_span, 0)
                        and len(clip) == 6 and not clip[4] and clip[1] == args[0]
                        and isinstance(args[0], Temp) and uses[args[0]] == 1):
                    # The projection can produce the convolution interior while
                    # it still needs its packed input. Reserve the output now.
                    clip.append(2)
                    output_conv_tails.add(args[0])
                    packed_destinations[i] = [clip[0]]
                if (
                    OPS[op] in ("Linear", "PrefillQueryProjection") and (n, k, mode) == (3072, H, 1)
                    and len(args) == 10 and args[5] == DENSE_CHANNEL_SCALE and args[9]
                    and OPS[cop] == "ClipQuery" and (cn, ck) == (24, 128)
                    and clip[1] == args[0] and isinstance(args[0], Temp) and uses[args[0]] == 1
                ):
                    self.code[i] = (OPS.index("PrefillQueryProjection"), n, k, mode, args)
                    # Clipped bytes and scales are written while Wq still
                    # consumes its last activation tile on the compact grid.
                    packed_destinations[i] = [clip[0], clip[2]]
        # Interval allocation keeps the 48 visits within a single chunk workspace.
        last = {
            v: i
            for i, ins in enumerate(self.code)
            for v in ins[4]
            if isinstance(v, Temp)
        }
        for i in local_kv_projections:
            # Both products and their raw boundary strips are active together.
            for _, _, _, _, projection in self.code[i - 2:i]:
                last[projection[9]] = max(last[projection[9]], i)
        for i, (op, _, _, _, args) in enumerate(self.code):
            if OPS[op] == "VerifyRelative" and args[0] in sliced_bias:
                # Later bias slices still need these inputs after attention
                # has begun writing the earlier rows.
                for value in args[1:]:
                    if isinstance(value, Temp):
                        last[value] = max(last[value], i + 1)
            if OPS[op] == "PrefillKVConv":
                # Both projected rows and dynamic taps are read until the
                # fused cache write has finished, including the history commit.
                cache = self.code[i + 2]
                if OPS[cache[0]] == "NormalizeCache" and isinstance(cache[4][0], Temp):
                    packed_destinations[i] = [cache[4][0]]
                for child in self.code[i:i + 3]:
                    for value in child[4]:
                        if isinstance(value, Temp):
                            last[value] = max(last[value], i + 2)
        for i, (op, count, early, _, _) in enumerate(self.code):
            if OPS[op] == "VerifyAttentionSetup" and early:
                # The narrow projections write alongside the earlier packed
                # input quantization. Preserve their results across the GEMM.
                assert [OPS[ins[0]] for ins in self.code[i - 2:i]] == ["AttentionProjections", "ProjectionWeights"]
                packed_destinations[i - 2] = [args[0] for child, _, _, _, args in self.code[i + 1:i + 1 + count]
                                               if OPS[child] == "Linear"]
        if self.single_decode:
            references = Counter(v for *_, args in self.code for v in args if isinstance(v, Temp))
            for i, (op, count, _, mode, args) in enumerate(self.code):
                if OPS[op] != "DecodeAttentionSetup" or i < 2:
                    continue
                project, weights = self.code[i - 2:i]
                if (OPS[project[0]] == "AttentionProjections" and project[2] == H
                        and OPS[weights[0]] == "ProjectionWeights"):
                    # Seven gate panels consume the query source alongside
                    # setup's convolution and relative-position children.
                    source = project[4][5]
                    children = self.code[i + 1:i + count + 1]
                    expected = (["ClipQuery", "VerifyRelative", "Linear"] +
                                (["Linear", "ConvState"] * 2 if mode else ["ConvState"] * 2) +
                                ["NormalizeCache"])
                    if ([OPS[c[0]] for c in children] == expected
                            and children[0][4][1] == project[4][0]
                            and children[4 if mode else 3][4][1] == project[4][1]
                            and children[6 if mode else 4][4][1] == project[4][2]
                            and all(references[v] == 2 for v in project[4][:(1 if mode else 3)])
                            and isinstance(source, Temp)):
                        # Query bytes and per-head scales are produced in
                        # the first phase, before the setup marker.
                        clip = children[0][4]
                        packed_destinations[i - 2] = [clip[0], clip[2]]
                        last[source] = max(last[source], i + count)
                        self.code[i] = (op, count, 1, mode, args)
            # Concurrent row chains must not recycle each other's storage
            # before the workgroup rendezvous at the end of the instruction.
            # W13 starts independently on each CU after local top-eight
            # selection. Keep the scores and route inputs live through W13.
            for i, (op, _, _, mode, args) in enumerate(self.code[:-1]):
                if OPS[op] == "DecodeRouter" and mode == 1 and OPS[self.code[i + 1][0]] in ("DecodeGateUp", "DecodeGateActivation"):
                    for value in args:
                        if isinstance(value, Temp):
                            last[value] = max(last[value], i + 1)
        for i, (op, count, _, _, _) in enumerate(self.code):
            if OPS[op] == "DecodeRouterInput":
                # The router reads the producer's inputs until its projected
                # scores and packed expert row have both been published.
                for child in self.code[i:i + 1 + count]:
                    for value in child[4]:
                        if isinstance(value, Temp):
                            last[value] = max(last[value], i + count + 1)
            if OPS[op] in ("DecodeRows", "DecodeAttentionSetup", "VerifyAttentionSetup", "DecodeResidualMix"):
                for child in self.code[i:i + 1 + count]:
                    for value in child[4]:
                        if isinstance(value, Temp):
                            last[value] = max(last[value], i + count)
        # A fused gate/up uses the canonical FP32 result only on short batches.
        # Its W2 destination must be live while W13 still reads its input tiles.
        short_intermediates = set()
        short_expert_buffers = {}
        split_expert_packs = {}
        band_candidates = []
        for i, (producer, consumer) in enumerate(zip(self.code, self.code[1:])):
            op, n, k, mode, args = producer
            qop, qn, qk, qm, qa = consumer
            if (self.single_decode and i + 2 == len(self.code) and OPS[op] == "Linear"
                    and mode == 1 and k == H and len(args) == 10 and args[9]
                    and OPS[qop] == "DecodeLogits" and qa[1] == args[0]
                    and n == (qn + 127) // 128 * 128):
                # The head publishes per-wave winners while its other workgroups
                # are still reading packed bytes and scales from the arena.
                self.code[i + 1] = (qop, qn, qk, 1, qa)
                packed_destinations[i] = [qa[0]]
            if OPS[op] == "Linear" and OPS[qop] == "VerifyLogits" and qa[1] == args[0]:
                # Vocabulary workgroups publish maxima while other groups
                # still read their packed input from this arena.
                packed_destinations[i] = [qa[0]]
            if (
                OPS[op] in ("Linear", "ExpertGateUp")
                and mode == 2
                and len(args) == 10
                and args[9]
                and n % 256 == 0
                and OPS[qop] == "QuantizePacked"
                and len(qa) >= 7
                and (qn, qm) == (3, 8)
                and qk * 2 == n
                and qa[1] == args[0]
                and qa[6]
                and qa[4:6] == [args[6], args[8]]
                and isinstance(args[0], Temp)
                and last[args[0]] == i + 1
            ):
                self.code[i] = (OPS.index("ExpertGateUp"), n, k, mode, args)
                short_intermediates.add(args[0])
                packed_destinations[i] = [qa[3]]
                if chunk >= COMPACT_PREFILL_MIN_ROWS and args[7] == EXPERT_CHANNEL_SCALE and i + 2 < len(self.code):
                    dop, _, dk, dm, da = self.code[i + 2]
                    if (
                        OPS[dop] == "Linear" and dm == 3 and dk == qk == 1152
                        and len(da) == 10 and da[7] == EXPERT_CHANNEL_SCALE
                        and da[9] == qa[3]
                    ):
                        # Each routed slot owns one contiguous row of FP16
                        # activations between the two phases of the fused gate.
                        raw = self.temp(8 * qk, 2)
                        qa[8:] = [raw]
                        if (not getattr(self.engine, "coded_gates", None) and k == H
                                and i and OPS[self.code[i - 1][0]] == "PackExpertInput"
                                and self.code[i - 1][4][:3] == [args[9], args[1], args[4]]):
                            # Small expert tails read the original quantized
                            # W13 rows and tightly packed W2 activation rows.
                            qa.append(1)
                        last[raw] = i + 1
                        packed_destinations[i].append(raw)
                        if band_experts:
                            # Compact W13 writes FP16 rows, rendezvous, then
                            # packs W2. Below the compact threshold the two
                            # ordinary instructions run sequentially as well.
                            # Record the narrower intervals after choosing the
                            # existing projection widths.
                            if isinstance(qa[3], Temp) and qa[3] not in args and last.get(args[9]) == i:
                                split_expert_packs[qa[3]] = i + 1
                            short_expert_buffers[args[0]] = i
                            for src, dest in ((qa[0], da[1]), (qa[2], da[4])):
                                if isinstance(src, Temp) and src == dest and last[src] == i + 2:
                                    short_expert_buffers[src] = i + 1
                        if band_experts and i + 3 < len(self.code):
                            rop, rn, _, _, residual = self.code[i + 3]
                            output = da[0]
                            if (OPS[rop] == "MoeResidual" and rn == H and len(residual) == 5
                                    and self.code[i + 2][1] == H and residual[1] == output
                                    and isinstance(output, Temp) and uses[output] == 1):
                                band_candidates.append((i + 2, da, residual))
        # Place the largest intervals first. The only allocated ranges that
        # can obstruct a value are those used at the same program positions.
        first = {}
        for i, (_, _, _, _, args) in enumerate(self.code):
            for v in (*args, *packed_destinations.get(i, ())):
                if isinstance(v, Temp):
                    first.setdefault(v, i)
        lengths = {}
        for v in first:
            limit = 511 if v in short_intermediates else v.max_rows or chunk
            if v in sliced_bias:
                limit = PREFILL_BIAS_ROWS
            if v in output_conv_tails:
                # The ordinary small grid writes dense rows. Compact prefill
                # stores three raw projections per tile plus the rollback tail.
                limit = max(COMPACT_PREFILL_MIN_ROWS - 1, self.engine.conv_span - 1,
                            3 * ((chunk + 63) // 64) + self.engine.conv_span - 3)
            if v in local_projection_strips:
                # Short calls use dense rows. Larger calls only export the
                # first four and last three rows of each 64-position GEMM tile.
                # The final rewind rows follow the strips. They can begin in
                # the preceding tile when the last tile is short.
                limit = max(1023, 7 * ((chunk + 63) // 64) + self.engine.conv_span - 3)
            rows = min(chunk, limit)
            rows = (rows + v.row_multiple - 1) // v.row_multiple * v.row_multiple
            lengths[v] = (v.bytes_per_token * rows + 255) & ~255
        offsets, size = self.place_temporaries(first, last, lengths)
        banded = {}
        split_heads = {}
        full_lengths = {}
        if band_candidates:
            starts, ends, band_lengths = first.copy(), last.copy(), lengths.copy()
            for i, down, residual in band_candidates:
                # The next projection band reads these operands after the
                # residual starts writing. Small chunks use full W2 rows.
                starts[residual[0]] = min(starts[residual[0]], i)
                for value in down:
                    if isinstance(value, Temp):
                        ends[value] = max(ends[value], i + 1)
                band_lengths[down[0]] = 8 * 4 * max(chunk * EXPERT_OUTPUT_BAND,
                                                     (COMPACT_PREFILL_MIN_ROWS - 1) * H)
            band_offsets, band_size = self.place_temporaries(starts, ends, band_lengths)
            if band_size < size:
                offsets, size = band_offsets, band_size
                for _, down, residual in band_candidates:
                    banded[down[0]] = residual
                    full_lengths[down[0]] = lengths[down[0]]
                first, last, lengths = starts, ends, band_lengths
        if band_experts and sliced_bias:
            # Keep the chosen W2 schedule. Reuse each relative-bias slab for
            # two groups of twelve global heads only when the whole arena gets smaller.
            head_lengths = lengths.copy()
            global_bias = {value: pc for value, pc in sliced_bias.items() if self.code[pc][3] == 1}
            for value in global_bias:
                head_lengths[value] = lengths[value] // 2
            head_offsets, head_size = self.place_temporaries(first, last, head_lengths)
            if head_size < size:
                split_heads = global_bias
                full_lengths.update((v, lengths[v]) for v in split_heads)
                offsets, size, lengths = head_offsets, head_size, head_lengths
        offsets, size, widened = self.widen_prefill_buffers(first, last, lengths, offsets, size, full_lengths)
        if packed_routes:
            # Keep every full-width projection that fitted with the legacy
            # table. Shrinking a buffer can otherwise change the greedy
            # allocation order and increase the peak for long chunks.
            lengths.update((v, full_lengths[v]) for v in widened)
            # Directory, staging counts, count-prefixed records and eight
            # slots per token. Calls under 32 rows use the fixed-pitch ABI.
            route_bytes = 4 * max(384 + 8 * chunk, 128 * COMPACT_PREFILL_MIN_ROWS)
            lengths.update((v, (route_bytes + 255) & ~255) for v in packed_routes)
            # Group stages 128 counts in Tiles. The compact grid emits at
            # most one tile per 64 assignments plus one tail per expert.
            # Below 32 rows the ordinary grid can emit one tile per slot.
            max_tiles = (chunk * 8 + 63) // 64 + 128
            tile_bytes = 4 * (1 + max(max_tiles, 8 * min(chunk, COMPACT_PREFILL_MIN_ROWS - 1)))
            lengths.update((v, (tile_bytes + 255) & ~255) for v in packed_tile_lists)
            size = max(offsets[v] + lengths[v] for v in lengths)
            for by_lifetime in (False, True):
                layout, used = self.place_temporaries(first, last, lengths, by_lifetime)
                if used < size:
                    offsets, size = layout, used
        if short_expert_buffers:
            lengths.update((v, full_lengths[v]) for v in widened)
            # W13's canonical result and W2's unpacked bytes/scales are
            # used only by the small ordinary grid. Keep its entire range.
            rows = min(chunk, COMPACT_PREFILL_MIN_ROWS - 1)
            for value, producer in short_expert_buffers.items():
                if first[value] == producer:
                    lengths[value] = (value.bytes_per_token * rows + 255) & ~255
            for value, pc in split_expert_packs.items():
                if first[value] == pc - 1:
                    first[value] = pc
            budget = size
            size = max(offsets[v] + lengths[v] for v in lengths)
            for by_lifetime in (False, True):
                layout, used = self.place_temporaries(first, last, lengths, by_lifetime)
                if used < size:
                    offsets, size = layout, used
            # Reinvest available space in full-width W2 and relative-bias
            # projections when their entire intervals fit the previous arena.
            remaining = {v: width for v, width in full_lengths.items() if v not in widened}
            layout, used, extra = self.widen_prefill_buffers(first, last, lengths, offsets, budget, remaining)
            if extra:
                offsets, size = layout, used
                widened.update(extra)
        slice_rows = getattr(self.engine, "controller_slice_rows", 0)
        if band_experts and 0 < slice_rows < chunk:
            # At a cross-pass global attention visit the first controller
            # runs while all three destination rows and four messages are live.
            messages = {args[0] for op, _, _, _, args in self.code if OPS[op] == "BankMix"}
            private = []
            occurrences = Counter(v for *_, args in self.code for v in args if isinstance(v, Temp))
            for pair, down in zip(self.code, self.code[1:]):
                p, q = pair[4], down[4]
                if (OPS[pair[0]] == "PairNorm" and pair[1:4] == (2 * H, H, 1)
                        and OPS[down[0]] == "CachedControlDown" and down[1:4] == (64, 2 * H, 0)
                        and len(p) == 4 and p[2] in messages and len(q) == 9 and q[6]
                        and q[1] == p[0] and q[3:6] == p[1:4]
                        and isinstance(p[0], Temp) and occurrences[p[0]] == 2
                        and isinstance(q[8], Temp) and occurrences[q[8]] == 1):
                    private.append(q)
            if private:
                # Preserve the selected projection widths. Spend recovered space
                # on complete W2 or attention visits within the old arena budget.
                sliced = lengths.copy()
                sliced.update((v, full_lengths[v]) for v in widened)
                for args in private:
                    for v in (args[1], args[8]):
                        sliced[v] = v.bytes_per_token * slice_rows
                layout, used = min((self.place_temporaries(first, last, sliced, by_lifetime)
                                    for by_lifetime in (False, True)), key=lambda result: result[1])
                if used <= size:
                    remaining = {v: width for v, width in full_lengths.items() if v not in widened}
                    improved, fitted, extra = self.widen_prefill_buffers(
                        first, last, sliced, layout, size, remaining)
                    if extra or used < size:
                        offsets, size = (improved, fitted) if extra else (layout, used)
                        widened.update(extra)
                        for args in private:
                            args.append(slice_rows)
        for v, residual in banded.items():
            if v not in widened:
                residual.append(EXPERT_OUTPUT_BAND)
        for v, i in split_heads.items():
            if v not in widened:
                op, n, _, mode, args = self.code[i]
                self.code[i] = (op, n, 4, mode, args)
        if arena is None or arena.numel() < size:
            arena = torch.empty(size, device="cuda", dtype=torch.uint8)
        if getattr(self.engine, "coded_gates", None):
            self.bind_coded_gates()
        if chunk >= COMPACT_PREFILL_MIN_ROWS and not self.short and not self.single_decode:
            self.mark_captured_experts()
            self.mark_sampled_attention()
        self.workspace_bytes = size
        packed = bytearray()
        base = arena.data_ptr()
        for op, n, k, mode, args in self.code:
            ptrs = [base + offsets[v] if isinstance(v, Temp) else v for v in args]
            packed.extend(
                struct.pack("<4i10Q", op, n, k, mode, *ptrs, *([0] * (10 - len(ptrs))))
            )
        self.arena = arena
        self.binary = torch.frombuffer(packed, dtype=torch.uint8).cuda()
        self.short_prefill_binary = None
        if output_conv_tails and self.engine.conv_span > COMPACT_PREFILL_MIN_ROWS:
            # The fused output projection exports a full ring. For a shorter
            # chunk, write dense projected rows and let ConvState update only
            # the slots actually present. Both programs share the same arena.
            short_program = bytearray(packed)
            for i, (op, _, _, _, args) in enumerate(self.code):
                if OPS[op] == "ConvState" and len(args) > 6 and args[1] in output_conv_tails:
                    struct.pack_into("<Q", short_program, i * struct.calcsize("<4i10Q") + struct.calcsize("<4i6Q"), 0)
            self.short_prefill_binary = torch.frombuffer(short_program, dtype=torch.uint8).cuda()
        self.count = len(self.code)


def map_host_int32(lib, shape):
    slot = torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=True)
    address = ctypes.c_void_p()
    mapper = lib.hipHostGetDevicePointer
    mapper.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    mapper.restype = ctypes.c_int
    if mapper(ctypes.byref(address), slot.data_ptr(), 0) == 0 and address.value:
        return slot, address.value
    lib.hipGetLastError()
    return None, 0


class Engine:
    def __init__(self, directory, max_len, chunk, draft_block=0, *, synchronous_readback=False,
                 prefix_caching=False, prompt_rewind=0):
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (
            device.gcnArchName.split(":")[0] != "gfx906"
            or device.multi_processor_count != 60
        ):
            raise ValueError("The resident grid requires gfx906 with 60 compute units")
        pv_bits = os.getenv("INKLING_PREFILL_PV_BITS", "8")
        if pv_bits not in ("8", "16"):
            raise ValueError("INKLING_PREFILL_PV_BITS must be 8 or 16")
        self.byte_prefill_pv = pv_bits == "8"
        self.max_len, self.chunk = max_len, chunk
        rewind = max(draft_block, prompt_rewind)
        self.conv_span = 3 + rewind
        self.features = (
            torch.empty((2048 + rewind, 4, H), dtype=torch.float16, device="cuda")
            if draft_block
            else None
        )
        self.sequence_id = 0
        self.states = {}
        directory = Path(directory)
        self.index = json.loads((directory / "weights.json").read_text())
        path = directory / "weights.bin"
        size = path.stat().st_size
        self.blob = torch.empty(size, dtype=torch.uint8, device="cuda")
        self.base = self.blob.data_ptr()
        with path.open("rb", buffering=0) as f:
            cpu = torch.empty(
                min(size, 32 << 20), dtype=torch.uint8, device="cpu", pin_memory=True
            )
            buf = memoryview(cpu.numpy())
            for pos in range(0, size, len(buf)):
                n = min(len(buf), size - pos)
                if f.readinto(buf[:n]) != n:
                    raise EOFError(path)
                self.blob[pos : pos + n].copy_(cpu[:n])
        self.verify_weights = {}
        verify_path = directory / "verify-projections.pack"
        if verify_path.is_file():
            self.load_verify_projections(verify_path)
        self.pack_device_matrices()
        self.prefill_grid = 0
        library = "libinkling_coded" if self.coded_gates else "libinkling"
        self.lib = ctypes.CDLL(str(Path(__file__).with_name(library + ".so")))
        feature_winner_width = getattr(self.lib, "ink_feature_winner_width", None)
        compact_winner = not draft_block or (feature_winner_width is not None and feature_winner_width() == H + 1)
        self.host_winner = None
        self.host_winner_address = 0
        self.host_verified = None
        self.host_verified_address = 0
        if synchronous_readback:
            slot, address = map_host_int32(self.lib, (1, draft_block or 1))
            if address:
                if draft_block:
                    self.host_verified, self.host_verified_address = slot, address
                if compact_winner:
                    # Each synchronous step returns either one winner or a
                    # verified block. Both can publish into the same CPU slot.
                    self.host_winner, self.host_winner_address = slot[:, :1], address
        if chunk >= COMPACT_PREFILL_MIN_ROWS:
            self.prefill_lib = ctypes.CDLL(str(Path(__file__).with_name(library + "_prefill.so")))
            self.prefill_lib.ink_prefill_grid.argtypes = []
            self.prefill_lib.ink_prefill_grid.restype = ctypes.c_int
            self.prefill_grid = self.prefill_lib.ink_prefill_grid()
            self.projected_local_kv = hasattr(self.prefill_lib, "ink_prefill_projected_local_kv")
            self.projection_rewind = hasattr(self.prefill_lib, "ink_prefill_projection_rewind")
            slice_rows = getattr(self.prefill_lib, "ink_prefill_controller_slice_rows", None)
            self.controller_slice_rows = slice_rows() if slice_rows is not None else 0
        self.prefill_counter = (torch.zeros(2, dtype=torch.int32, device="cuda")
                                if self.prefill_grid else None)
        self.main = Schedule(self)
        self.prompt_checkpoint = None
        if prefix_caching:
            from .prefix_cache import PromptCheckpoint
            self.prompt_checkpoint = PromptCheckpoint()
            self.main.state = self.prompt_checkpoint.reserve
        self.main.backbone()
        if self.prompt_checkpoint is not None:
            self.prompt_checkpoint.bind(self, self.main)
            self.main.state = self.state
        cache_mib = int(os.getenv("INKLING_PREFILL_EXPERT_CACHE_MIB", "0"))
        if cache_mib < 0:
            raise ValueError("INKLING_PREFILL_EXPERT_CACHE_MIB must be nonnegative")
        self.prefill_experts = {}
        cache_init = self.reserve_prefill_experts(cache_mib << 20)
        self.main.compile(chunk, band_experts=bool(self.prefill_grid))
        self.verify = None
        if chunk >= 2 or self.verify_weights:
            self.verify = Schedule(self, short=True)
            self.verify.backbone()
            self.verify.compile(min(chunk, 8), arena=self.main.arena)
        self.decode = Schedule(self, short=bool(self.verify_weights), single_decode=True)
        hidden = self.decode.backbone()
        self.decode.head(hidden=hidden)
        self.decode.compile(1, arena=self.main.arena)
        self.lm = Schedule(self)
        self.lm.head()
        self.head_chunk = min(chunk, 16)
        self.lm.compile(self.head_chunk)
        self.block_verify = None
        if draft_block and chunk >= 2:
            self.block_verify = Schedule(self, short=True)
            hidden = self.block_verify.backbone()
            self.block_verify.head(hidden=hidden)
            self.block_verify.compile(min(chunk, 8), arena=self.main.arena)
        if draft_block:
            self.raw_lm = Schedule(self)
            self.raw_lm.head(raw=True)
            self.raw_lm.compile(draft_block)
        self.decode_flags = torch.zeros(120, dtype=torch.int32, device="cuda")
        self.decode_bank = 0
        self.barrier = torch.empty(60, dtype=torch.int32, device="cuda")
        P, I = ctypes.c_void_p, ctypes.c_int
        self.lib.ink_forward.argtypes = [P, I, I, P, P, P, P, P]
        self.lib.ink_forward.restype = I
        self.lib.ink_forward_ex.argtypes = self.lib.ink_forward.argtypes + [I, P]
        self.lib.ink_forward_ex.restype = I
        self.lib.ink_decode_forward.argtypes = [P, I, P, P, P, P, I, P, P]
        self.lib.ink_decode_forward.restype = I
        self.lib.ink_short_forward.argtypes = [P, I, I, P, P, P, P, I, P, P]
        self.lib.ink_short_forward.restype = I
        self.compact_verify = self.block_verify is not None and hasattr(self.lib, "ink_short_verify_selected")
        if self.compact_verify:
            self.lib.ink_short_verify_selected.argtypes = self.lib.ink_short_forward.argtypes + [P]
            self.lib.ink_short_verify_selected.restype = I
        self.lib.ink_native_decode_schedule.argtypes = [P, I]
        self.lib.ink_native_decode_schedule.restype = I
        program = self.decode.binary.cpu()
        if self.features is None:
            qualified = self.lib.ink_native_decode_schedule
        else:
            qualified = self.lib.ink_native_feature_schedule
            qualified.argtypes, qualified.restype = [P, I], I
            self.lib.ink_feature_decode_forward.argtypes = self.lib.ink_decode_forward.argtypes
            self.lib.ink_feature_decode_forward.restype = I
        self.native_decode = bool(qualified(program.data_ptr(), self.decode.count))

        self.greedy_decode_binary = None
        if self.native_decode and synchronous_readback and compact_winner:
            # Both immutable programs share all device addresses. Only the final
            # DecodeVocabulary mode differs, selecting [hidden, winner] output.
            final = program[-struct.calcsize("<4i10Q"):].view(torch.int32)
            final[3] = 1
            self.greedy_decode_binary = program.to(device=self.decode.binary.device)

        self.prefill_head = None
        self.prefill_kv_prefix_count = 0
        if self.prefill_grid:
            self.prefill_lib.ink_prefill_forward.argtypes = self.lib.ink_forward_ex.argtypes + [I]
            self.prefill_lib.ink_prefill_forward.restype = I
            self.prefill_lib.ink_prefill_resident.argtypes = self.prefill_lib.ink_prefill_forward.argtypes + [P, P]
            self.prefill_lib.ink_prefill_resident.restype = I
            self.prefill_lib.ink_prefill_history.argtypes = self.prefill_lib.ink_prefill_forward.argtypes + [P]
            self.prefill_lib.ink_prefill_history.restype = I
            # A final four-tap expert convolution consumes just four routed
            # rows. Its three-slot ring is the only persistent consumer.
            tail = self.main.code[-11:]
            tail_ops = [OPS[ins[0]] for ins in tail]
            sampled_tail = (
                tail_ops == ["Group", "Tiles", "Quantize", "PackExpertInput", "ExpertGateUp",
                             "QuantizePacked", "Linear", "MoeResidual", "Norm", "MixNorm", "Output"]
                and tail[6][1:4] == (H, 1152, 3) and tail[7][1:4] == (H, 3, 0)
                and tail[8][1:4] == (1, H, 0) and tail[9][1:4] == (5, H, 0)
                and tail[10][1:4] == (H, 0, 0)
                and tail[7][4][1] == tail[6][4][0] and tail[8][4][1] == tail[7][4][0]
                and tail[9][4][6] == tail[8][4][0] and tail[10][4][1] == tail[9][4][0]
            )
            capture, output = self.main.code[-2:]
            captured_tail = (
                self.features is not None and OPS[capture[0]] == "Capture" and capture[3] == 3
                and OPS[output[0]] == "Output" and output[1] == H
                and capture[4][0] == self.features.data_ptr() and capture[4][1] == output[4][1]
            )
            if self.native_decode and ((self.features is None and sampled_tail) or captured_tail):
                # The validated decode program ends in the packed vocabulary descriptor.
                self.prefill_head = self.decode.binary[-struct.calcsize("<4i10Q"):]
                self.prefill_winners = torch.empty(2 * self.prefill_grid, device="cuda", dtype=torch.int64)
                self.prefill_lib.ink_prefill_sample.argtypes = self.prefill_lib.ink_prefill_forward.argtypes + [P, P]
                self.prefill_lib.ink_prefill_sample.restype = I
                if captured_tail:
                    self.prefill_kv_prefix_count = self._final_kv_prefix_count()

        if cache_init is not None:
            # The model's regular stream fills the immutable W8 panels before
            # the first forward. All rows are restored because no routes are set.
            cache_init.compile(1, arena=self.main.arena)
            status = self.lib.ink_forward(cache_init.binary.data_ptr(), cache_init.count, 1,
                                          None, None, None, self.barrier.data_ptr(),
                                          torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"HIP expert cache initialization failed: {status}")
            torch.cuda.current_stream().synchronize()

    def _final_kv_prefix_count(self):
        # After the final global KV write, only the last visit's two causal
        # convolutions and the last feature capture can affect a later row.
        tail = self.main.code[-27:]
        kinds = [OPS[inst[0]] for inst in tail]
        if kinds != [
            "PrefillKVConv", "ConvState", "NormalizeCache", "PrepareAttention", "VerifyRelative",
            "Attention", "MergeAttention", "Linear", "QuantizeGated", "Linear", "ConvState",
            "Norm", "MixNorm", "RouterProjection", "Route", "Group", "Tiles", "Quantize",
            "PackExpertInput", "ExpertGateUp", "QuantizePacked", "Linear", "MoeResidual",
            "Norm", "MixNorm", "Capture", "Output",
        ]:
            return 0
        cache, prepare, attention = tail[2], tail[3], tail[5]
        if (attention[3] != 0 or prepare[3] != 0 or tail[0][3] != 1
                or cache[4][0] != self.states[(47, "kv")].data_ptr()
                or cache[4][0] != prepare[4][1] or cache[4][0] != attention[4][2]):
            return 0
        rings = [self.states[(47, name)] for name in ("attn", "mlp")]
        if any(inst[2] != self.conv_span or inst[4][3] != ring.data_ptr()
               for inst, ring in zip((tail[10], tail[22]), rings)):
            return 0
        # The first resumed chunk can read unused boundary rows before its
        # live suffix. Seed those two rings with finite values on a fresh GPU.
        for ring in rings:
            ring.zero_()
        return self.main.count - 24

    def reserve_prefill_experts(self, budget):
        if not budget or not self.coded_gates:
            return None
        visits = Counter(args[2] for op, _, _, _, args in self.main.code
                         if OPS[op] == "Linear" and args[2] in self.coded_gates)
        sizes = {self.base + e["offset"]: e["shape"][0] * e["shape"][1] * e["shape"][2]
                 for e in self.index.values() if e.get("storage") in ("w8_gate_tables_v1", "w8_down_tables_v1")}
        selected, used = [], 0
        # Each cached byte avoids one expansion per visit. At equal visit
        # counts W2 also benefits single-row decode and the short verifier.
        for key in sorted(visits, key=lambda k: (-visits[k], sizes[k])):
            if used + sizes[key] <= budget:
                selected.append((key, used))
                used += sizes[key]
        if not selected:
            return None
        self.prefill_expert_cache = torch.empty(used, device="cuda", dtype=torch.uint8)
        init = Schedule(self)
        for key, offset in selected:
            desc = self.coded_gates[key]
            target = self.prefill_expert_cache.data_ptr() + offset
            self.prefill_experts[desc] = target
            init.emit("RestoreExpertGate", target, desc, n=H, k=sizes[key] // (128 * H))
        return init

    def load_verify_projections(self, path):
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            layout = (f.metadata() or {}).get("format")
            matrices = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn")
            if layout == "gfx906-attention-n128-k4":
                matrices += ("wo_ud",)
            elif layout != "gfx906-verify-n128-k4":
                raise ValueError(f"Unsupported attention projection layout in {path}")
            for layer in range(24):
                for projection in matrices:
                    name = f"layers.{layer}.attn.{projection}.weight"
                    n, k = self.index[name]["shape"]
                    w, scale = f.get_tensor(name), f.get_tensor(name + ".scale")
                    depth = 3072 if projection == "wo_ud" else H
                    if (k != depth or w.dtype != torch.int8 or w.shape != (n // 128, k // 4, 128, 4)
                            or scale.dtype != torch.float16 or scale.shape != (n,)):
                        raise ValueError(f"Invalid verifier weight or scale for {name}")
                    # The optional pack and both megakernels share this N128/K4
                    # order. Replace the canonical device slice before the
                    # generic startup transpose and retain only one W8 copy.
                    entry = self.index[name]
                    matrix = self.blob.narrow(0, entry["offset"], n * k).view(torch.int8)
                    matrix.copy_(w.reshape(-1))
                    step = scale.cuda()
                    if projection != "wo_ud":
                        # The five shared-input projections read contiguous scales.
                        # The output kernel reads its scales directly from the blob.
                        self.verify_weights[name] = matrix
                        self.verify_weights[name + ".scale"] = step
                    offset = self.index[name + ".scale"]["offset"]
                    groups = k // 128
                    scales = self.blob.narrow(0, offset, n * groups * 2).view(torch.float16)
                    scales.view(n // 128, groups, 128).copy_(step.view(n // 128, 1, 128))
                    entry["layout"] = "n128_k4"
                    entry["projection_channel"] = True


    def pack_device_matrices(self):
        # Transpose one matrix at a time before reserving the long KV cache.
        # The checkpoint offsets stay valid for every batch size.
        self.coded_gates = {}
        self.coded_descriptors = []
        self.expert_workspace = None
        self.sink_panels = []
        self.router_panels = []
        for name, entry in self.index.items():
            if (self.chunk >= COMPACT_PREFILL_MIN_ROWS and name.endswith(".attn_sink_proj.weight")
                    and entry["dtype"] == "F32" and entry["shape"] == [24, H]):
                weights = self.blob.narrow(0, entry["offset"], 24 * H * 4).view(torch.float32)
                # Each lane reads four adjacent K coefficients. Group the eight
                # channels of a wave together so its vector loads share cache lines.
                panel = weights.view(-1, 8, H // 4, 4).transpose(1, 2).contiguous()
                self.sink_panels.append(panel)
                entry["sink_panel"] = panel.data_ptr()
            if (".controllers." in name
                    and name.endswith(".forget_weight") and entry["dtype"] == "F32"
                    and entry["shape"] == [H, 64]):
                gain = self.index.get(name.removesuffix(".forget_weight") + ".gain_weight")
                if gain and gain["dtype"] == "F32" and gain["shape"] == [H, 64]:
                    length = H * 64 * 4
                    forget_bits = self.blob.narrow(0, entry["offset"], length).view(torch.int32)
                    gain_bits = self.blob.narrow(0, gain["offset"], length).view(torch.int32)
                    if not torch.any((forget_bits | gain_bits) & 0xffff).item():
                        # Store row-major pairs for decode and K-major tiles for
                        # prefill in the two original device allocations.
                        pair = forget_bits | ((gain_bits >> 16) & 0xffff)
                        forget_bits.copy_(pair)
                        gain_bits.view(-1, 64, 64).copy_(pair.view(-1, 64, 64).transpose(1, 2))
                        entry["paired_gates"] = True
            if (
                name.endswith(".down_weight")
                and ".controllers." in name
                and entry["shape"] == [64, 2 * H]
                and entry["dtype"] == "F32"
            ):
                w = self.blob.narrow(0, entry["offset"], 64 * 2 * H * 4).view(
                    torch.float32
                )
                scaled = w * 8192
                half = scaled.half()
                if torch.equal(scaled, half.float()):
                    # Two exact FP16 layouts fit the original FP32 slot.
                    # Small batches consume rows, large ones consume K pairs.
                    row, transposed = w.view(torch.float16).chunk(2)
                    row.copy_(half)
                    transposed.copy_(half.view(64, H, 2).transpose(0, 1).reshape(-1))
                    entry["layout"] = "control_down_half"
            if (
                name.endswith(".mlp.gate.weight")
                and entry["shape"] == [128, H]
                and entry["dtype"] == "F32"
            ):
                w = self.blob.narrow(0, entry["offset"], 128 * H * 4).view(
                    torch.float32
                )
                if self.verify_weights:
                    bits = w.view(torch.int32)
                    if not torch.any(bits & 0xffff).item():
                        # The stored values have zero low words. Keep their
                        # exact FP32 bit patterns in four-term lane order.
                        high = (bits >> 16).to(torch.int16)
                        panel = high.view(128, H // 256, 4, 64).transpose(2, 3).contiguous()
                        entry["decode_router"] = panel.data_ptr()
                        self.router_panels.append(panel)
                if self.chunk >= 2048:
                    panel = w.view(2, 64, H).transpose(1, 2).contiguous()
                    entry["router_ptr"] = panel.data_ptr()
                    self.router_panels.append(panel)
            if entry["dtype"] != "I8" or entry.get("layout") == "n128_k4":
                continue
            n, k = entry["shape"][-2:]
            if name == "unembed.weight":
                n = (VOCAB + 127) // 128 * 128
            if n % 128 or k % 128:
                continue
            experts = entry["shape"][0] if len(entry["shape"]) == 3 else 1
            start = entry["offset"]
            if entry.get("storage"):
                storage = entry["storage"]
                gate = storage == "w8_gate_tables_v1" and name.endswith(".mlp.experts.w13_weight") and k == H
                down = storage == "w8_down_tables_v1" and name.endswith(".mlp.experts.w2_weight") and k == 1152
                if not ((gate or down) and (experts, n) == (128, H) and entry.get("output_channel_scale")):
                    raise ValueError(f"Unsupported table-packed matrix {name}")
                words = experts * n * k
                length = words // 2 + words // 16 + 2048
                if entry.get("storage_bytes") != length:
                    raise ValueError(f"Invalid table-packed size for {name}")
                data = self.blob.narrow(0, start, length).data_ptr()
                desc = torch.tensor([data, data + words // 2, data + words // 2 + words // 16],
                                    device="cuda", dtype=torch.int64)
                self.coded_descriptors.append(desc)
                self.coded_gates[data] = desc.data_ptr()
                if self.expert_workspace is None or self.expert_workspace.numel() < words:
                    self.expert_workspace = torch.empty(words, device="cuda", dtype=torch.uint8)
            else:
                raw = self.blob.narrow(0, start, experts * n * k)
                words = raw.view(experts, n // 128, 128, k // 128, 32, 4)
                raw.copy_(words.permute(0, 1, 3, 4, 2, 5).contiguous().view(-1))
            scale = self.index[name + ".scale"]["offset"]
            scales = self.blob.narrow(0, scale, experts * n * (k // 128) * 2)
            scale_tiles = scales.view(experts, n // 128, 128, k // 128, 2)
            scales.copy_(scale_tiles.transpose(2, 3).contiguous().view(-1))
            entry["layout"] = "n128_k4"
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def state(self, key, size):
        if key not in self.states:
            self.states[key] = torch.empty(size, device="cuda", dtype=torch.uint8)
        return self.states[key].data_ptr()

    def run(self, schedule, src, positions, width):
        rows = len(src)
        if not 1 <= rows <= self.chunk:
            raise ValueError(f"chunk size {rows} exceeds {self.chunk}")
        out = torch.empty((rows, width), device=src.device, dtype=torch.float32)
        self.launch(schedule, src, positions, out)
        return out

    def launch(self, schedule, src, positions, out, trace=None, sample_prefill=False, history_only=False, winner_only=False):
        rows = len(src)
        if rows <= 8 and getattr(self, "decode_flags", None) is not None:
            extra = ()
            if winner_only and schedule is self.block_verify and self.compact_verify:
                forward = self.lib.ink_short_verify_selected
                instruction_args = (schedule.binary.data_ptr(), schedule.count, rows)
                # Without mapped readback the kernel publishes just its device result.
                extra = (self.host_verified_address or out.data_ptr() + rows * H * out.element_size(),)
            elif rows == 1 and schedule is self.decode and self.native_decode:
                forward = self.lib.ink_feature_decode_forward if self.features is not None else self.lib.ink_decode_forward
                program = self.greedy_decode_binary if winner_only else schedule.binary
                instruction_args = (program.data_ptr(), schedule.count)
            else:
                forward = self.lib.ink_short_forward
                instruction_args = (schedule.binary.data_ptr(), schedule.count, rows)
            status = forward(
                *instruction_args, src.data_ptr(), positions.data_ptr() if positions is not None else 0,
                out.data_ptr(), self.decode_flags.data_ptr(), self.decode_bank,
                torch.cuda.current_stream().cuda_stream, trace.data_ptr() if trace is not None else 0, *extra,
            )
            if status:
                raise RuntimeError(f"HIP launch error {status}")
            self.decode_bank ^= 1
            return
        compact = (rows >= COMPACT_PREFILL_MIN_ROWS and schedule is getattr(self, "main", None)
                   and self.prefill_grid)
        counter = getattr(self, "prefill_counter", None) if compact else None
        barrier = self.barrier if counter is None else counter
        program = schedule.binary
        if compact and rows < self.conv_span and schedule.short_prefill_binary is not None:
            program = schedule.short_prefill_binary
        args = (
            program.data_ptr(),
            self.prefill_kv_prefix_count if history_only and self.features is not None else schedule.count,
            rows,
            src.data_ptr(),
            positions.data_ptr() if positions is not None else 0,
            out.data_ptr(),
            barrier.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if compact:
            compact_args = (*args, barrier.numel(), trace.data_ptr() if trace is not None else 0,
                            self.prefill_grid)
            if history_only and self.features is None:
                status = self.prefill_lib.ink_prefill_history(*compact_args, self.prefill_head.data_ptr())
            elif counter is not None:
                status = self.prefill_lib.ink_prefill_resident(
                    *compact_args, self.prefill_head.data_ptr() if sample_prefill else 0,
                    self.prefill_winners.data_ptr() if sample_prefill else 0)
            elif sample_prefill:
                status = self.prefill_lib.ink_prefill_sample(
                    *compact_args, self.prefill_head.data_ptr(), self.prefill_winners.data_ptr())
            else:
                status = self.prefill_lib.ink_prefill_forward(*compact_args)
        elif self.barrier.numel() >= 60:
            status = self.lib.ink_forward_ex(
                *args, self.barrier.numel(), trace.data_ptr() if trace is not None else 0
            )
        elif trace is None:
            status = self.lib.ink_forward(*args)
        else:
            profile = self.lib.ink_forward_profile
            profile.argtypes = self.lib.ink_forward.argtypes + [ctypes.c_void_p]
            status = profile(*args, trace.data_ptr())
        if status:
            raise RuntimeError(f"HIP launch error {status}")

    def _track_feature_sequence(self, positions, sequence_start=None):
        if self.features is None:
            return
        if sequence_start is None:
            sequence_start = positions[0].item() == 0
        if sequence_start:
            self.sequence_id += 1
            checkpoint = self.prompt_checkpoint
            if checkpoint is not None:
                # Every target sequence, including one which never proposes,
                # caps how much of the last projected draft KV is still valid.
                checkpoint.draft_shared_until = min(checkpoint.draft_shared_until,
                                                    checkpoint.pending_draft_prefix)
                checkpoint.pending_draft_prefix = 0

    def forward(self, ids, positions, *, sequence_start=None):
        self._track_feature_sequence(positions, sequence_start)
        return self.run(
            self.verify if (2 <= len(ids) <= 8 or (len(ids) == 1 and self.verify_weights)) else self.main,
            ids.to(torch.int32).contiguous(),
            positions.to(torch.int64).contiguous(),
            H,
        )

    def prefill_history(self, ids, positions, *, sequence_start=None):
        """Commit one complete, intermediate prompt chunk without sampling it."""
        if (self.prefill_head is None or self.prefill_counter is None
                or (self.features is not None and not self.prefill_kv_prefix_count)
                or not COMPACT_PREFILL_MIN_ROWS <= len(ids) <= self.chunk or len(ids) != len(positions)):
            raise ValueError("history-only prefill requires a qualified compact program")
        self._track_feature_sequence(positions, sequence_start)
        empty = torch.empty((0, H), device=ids.device, dtype=torch.float32)
        self.launch(self.main, ids.to(torch.int32).contiguous(), positions.to(torch.int64).contiguous(),
                    empty, history_only=True)
        return empty

    def prefill_last_token(self, ids, positions, *, sequence_start=None):
        """Commit one unpadded prompt chunk and score its last token."""
        rows = len(ids)
        if self.prefill_head is None or not 8 < rows <= self.chunk or len(positions) != rows:
            raise ValueError("sampled prefill requires a complete chunk of at least nine rows")
        if rows < COMPACT_PREFILL_MIN_ROWS:
            if self.block_verify is None or not self.verify_weights:
                hidden = self.forward(ids, positions, sequence_start=sequence_start)[-1:]
                return hidden, self.logits(hidden)
            self._track_feature_sequence(positions, sequence_start)
            ids = ids.to(torch.int32).contiguous()
            positions = positions.to(torch.int64).contiguous()
            # The resident verifier supports up to eight real positions. Each
            # launch sees the preceding group's KV and feature writes in order.
            scratch = torch.empty((8, H), device=ids.device, dtype=torch.float32)
            for start in range(0, rows, 8):
                group = ids[start:start + 8]
                pos = positions[start:start + 8]
                if len(group) == 1:
                    return self.decode_token(group, pos, sequence_start=False)
                hidden = scratch[:len(group)]
                self.launch(self.verify, group, pos, hidden)
            last = hidden[-1:]
            return last, self.logits(last)
        self._track_feature_sequence(positions, sequence_start)
        out = torch.empty((1, H + VOCAB + 1), device=ids.device, dtype=torch.float32)
        self.launch(self.main, ids.to(torch.int32).contiguous(), positions.to(torch.int64).contiguous(),
                    out, sample_prefill=True)
        return self._single_token_result(out)

    def _single_token_result(self, out):
        logits = out[:, H:-1]
        winner = out[:, -1:].view(torch.int32)
        if self.native_decode and self.host_winner is not None:
            winner._inkling_host_winner = self.host_winner
        logits._inkling_greedy_token = winner
        if out.shape[1] == H + 1:
            logits._inkling_winner_only = True
        return out[:, :H], logits

    def logits(self, hidden):
        if len(hidden) <= self.head_chunk:
            return self.run(self.lm, hidden.float().contiguous(), None, VOCAB)
        return torch.cat(
            [
                self.run(self.lm, part.float().contiguous(), None, VOCAB)
                for part in hidden.split(self.head_chunk)
            ]
        )

    def verify_block(self, ids, positions, *, sequence_start=None, winner_only=False):
        """Verify an anchor and its consecutive proposals in one resident grid."""
        rows = len(ids)
        if self.block_verify is None or not 2 <= rows <= 8 or len(positions) != rows:
            raise ValueError("verification requires an anchor and one to seven draft tokens")
        self._track_feature_sequence(positions, sequence_start)
        compact = winner_only and self.compact_verify
        score_width = 0 if compact else VOCAB
        out = torch.empty(rows * (H + score_width + 1), device=ids.device, dtype=torch.float32)
        self.launch(self.block_verify, ids.to(torch.int32).contiguous(), positions.to(torch.int64).contiguous(),
                    out, winner_only=compact)
        hidden, scores, selected = out.split((rows * H, rows * score_width, rows))
        logits = scores.view(rows, score_width)
        selected = selected.view(1, rows).view(torch.int32)
        if compact:
            logits._inkling_winner_only = True
            if self.host_verified is not None:
                selected._inkling_host_verified = self.host_verified[:, :rows]
        logits._inkling_verified_tokens = selected
        return hidden.view(rows, H), logits

    def decode_token(self, ids, positions, *, sequence_start=None, winner_only=False):
        """Run a single target token through the backbone and vocabulary head."""
        if self.decode is None or len(ids) != 1 or len(positions) != 1:
            raise ValueError("decode_token requires one autoregressive position")
        self._track_feature_sequence(positions, sequence_start)
        compact = winner_only and self.greedy_decode_binary is not None
        width = H + 1 if compact else H + VOCAB + 1
        out = torch.empty((1, width), device=ids.device, dtype=torch.float32)
        self.launch(self.decode, ids.to(torch.int32).contiguous(), positions.to(torch.int64).contiguous(),
                    out, winner_only=compact)
        return self._single_token_result(out)
