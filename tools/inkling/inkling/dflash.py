"""Single-stream DFlash2 draft proposer for the vLLM custom proposer interface."""

import ctypes
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .runtime import H, VOCAB, map_host_int32
from .dflash_policy import CONFIDENCE_SHIFT, TOKEN_MASK, VerificationPolicy, continuation

BLOCK, WINDOW, HEAD = 8, 2048, 128
MODEL_MESSAGE_TOKEN = 200001  # <|message_model|> in the Inkling vocabulary.


def _pack_linear(weight):
    rows, depth = weight.shape
    return weight.view(rows // 2, 2, depth // 4, 4).transpose(1, 2).contiguous()


def _pack_mlp_int8(weight):
    """Pack four channels per K word, followed by their FP32 channel scales."""
    rows, depth = weight.shape
    packed = torch.empty(rows * depth + 4 * rows, dtype=torch.uint8, device=weight.device)
    words = packed[:rows * depth].view(torch.int8).view(rows // 4, depth // 4, 4, 4)
    scales = packed[rows * depth:].view(torch.float32)
    for start in range(0, rows, 256):
        block = weight[start:start + 256].float()
        scale = block.abs().amax(dim=1) / 127
        scale.masked_fill_(scale == 0, 1)
        quant = (block / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
        stop = start + len(block)
        words[start // 4:stop // 4].copy_(quant.view(-1, 4, depth // 4, 4).transpose(1, 2))
        scales[start:stop].copy_(scale)
    return packed


class DFlashProposer:
    def __init__(self, vllm_config):
        self.directory = Path(
            os.getenv("INKLING_DRAFT_MODEL", "/models/Inkling-2-Mini-DFlash2")
        )
        self.max_len = vllm_config.model_config.max_model_len
        self.kv_sequence_id = -1
        self.cached_until = 0
        self.previous_anchor = -1
        self.lattice_anchor = -BLOCK
        self.lattice = None
        self.max_proposal = min(BLOCK - 1, vllm_config.speculative_config.num_speculative_tokens)
        self.policy = VerificationPolicy()
        self.last_sequence = -1

    def load_model(self, model):
        self.engine = engine = model.engine
        config = json.loads((self.directory / "config.json").read_text())
        spec = config["dflash_config"]
        if (
            spec["target_layer_ids"] != [5, 23, 41, 48]
            or spec["block_size"] != BLOCK
            or spec["selector_softcap_mode"] != "after_correction"
            or spec["selector_top_k"] != 16
            or spec["selector_rank"] != 256
            or config["sliding_window"] != WINDOW
        ):
            raise ValueError("Expected the Inkling-2-Mini-DFlash2 checkpoint")
        with safe_open(
            self.directory / "model.safetensors", framework="pt", device="cpu"
        ) as f:
            # Expand the source BF16 into native FP16 on the host.
            self.w = {k: f.get_tensor(k).half().cuda() for k in f.keys()}
        self.lib = engine.lib
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.context_step = getattr(self.lib, "ink_draft_context_step", None)
        self.context_batch = getattr(self.lib, "ink_draft_context_batch", None)
        if self.context_step is not None and self.context_batch is not None:
            self.lib.ink_draft_context_step_grid.restype = integer
            self.context_step_grid = self.lib.ink_draft_context_step_grid()
            if not self.context_step_grid:
                self.context_step = None
        else:
            self.context_step = None
        self.layer = []
        context_weights = []
        for i in range(config["num_hidden_layers"]):
            prefix = f"layers.{i}."
            layer = {
                k[len(prefix) :]: self.w.pop(k)
                for k in list(self.w)
                if k.startswith(prefix)
            }
            q, k, v = [
                layer.pop(f"self_attn.{name}_proj.weight") for name in ("q", "k", "v")
            ]
            if self.context_step is None:
                context_weights.extend([k, v])
            layer["qkv"] = torch.cat((q, k, v))
            layer["gate_up"] = torch.cat(
                [layer.pop(f"mlp.{s}_proj.weight") for s in ("gate", "up")]
            )
            self.layer.append(layer)
        if self.context_step is None:
            self.context_weight = torch.cat(context_weights)
        self.context_norm = torch.stack(
            [l["self_attn.k_norm.weight"] for l in self.layer]
        )
        self.kv = torch.empty(
            len(self.layer), 2, WINDOW, 8, HEAD, dtype=torch.float16, device="cuda"
        )
        # Keep the oldest rows of the first complete draft window. Generation
        # overwrites these first, even when a follow-up matches the target KV.
        self.saved_context = (self.kv.new_empty((len(self.layer), 2, 256, 8, HEAD))
                              if engine.prompt_checkpoint is not None else None)
        self.saved_start = self.saved_end = 0
        self.freq = 10000.0 ** (-torch.arange(0, HEAD, 2, device="cuda").float() / HEAD)
        entry = engine.index["embed.weight"]
        size = entry["shape"][0] * H * 2
        self.embed = (
            engine.blob.narrow(0, entry["offset"], size).view(torch.float16).view(-1, H)
        )
        norm = engine.index["embed_norm.weight"]["offset"]
        self.embed_norm = engine.blob.narrow(0, norm, H * 4).view(torch.float32)
        self.mask_token = spec["mask_token_id"]
        self.top_k = spec["selector_top_k"]
        self.softcap = spec["final_logit_softcapping"]
        self.lib.ink_draft_linear.argtypes = [
            ptr,
            ptr,
            ptr,
            integer,
            integer,
            integer,
            ptr,
        ]
        self.lib.ink_draft_context.argtypes = [ptr] * 5 + [integer, integer, ptr]
        self.lib.ink_draft_normalize.argtypes = [ptr, ptr, ptr, integer, ptr]
        self.lib.ink_draft_phase.argtypes = [ptr, integer, integer, ptr, ptr, ptr]
        self.lib.ink_draft_confidence.argtypes = [ptr] * 5 + [
            integer,
            ctypes.c_float,
            ptr,
            ptr,
        ]
        self.expected_prefix = getattr(self.lib, "ink_draft_expected_prefix", None)
        if self.expected_prefix is not None:
            self.expected_prefix.argtypes = [ptr] * 5 + [integer, ctypes.c_float, integer, ptr, ptr, ptr]
            self.edge_probabilities = torch.empty((BLOCK - 1, 16, 16), device="cuda",
                                                  dtype=torch.float32)
        self.select_lattice = getattr(self.lib, "ink_draft_select_lattice", None)
        if self.select_lattice is not None and self.expected_prefix is not None:
            self.select_lattice.argtypes = self.expected_prefix.argtypes[:-1] + [ptr, ptr]
            self.select_lattice.restype = integer
            self.selector_counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        else:
            self.select_lattice = None
        self.lib.ink_draft_block_resident.argtypes = [ptr] * 8 + [integer] * 3 + [ptr, integer, ptr]
        self.lib.ink_draft_workspace_bytes.restype = ctypes.c_size_t
        names = (
            "input_layernorm.weight",
            "attention_conv.kernel_projection.weight",
            "attention_conv.base_kernel",
            "qkv",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "gate_up",
            "mlp.down_proj.weight",
        )
        if len(self.layer) != 5:
            raise ValueError("Expected five DFlash2 decoder layers")
        # Both the draft block and the context projections read these packed rows.
        w8 = getattr(self.lib, "ink_draft_block_mlp_int8", None)
        use_int8 = os.getenv("INKLING_DFLASH_MLP_INT8", "0")
        if use_int8 not in ("0", "1"):
            raise ValueError("INKLING_DFLASH_MLP_INT8 must be 0 or 1")
        self.int8_mlp = w8 is not None and use_int8 == "1"
        self.block_forward = w8 if self.int8_mlp else self.lib.ink_draft_block_resident
        self.block_forward.argtypes = self.lib.ink_draft_block_resident.argtypes
        self.block_forward.restype = integer
        for layer in self.layer:
            for name in (
                "attention_conv.kernel_projection.weight", "qkv", "self_attn.o_proj.weight",
                "mlp_conv.kernel_projection.weight", "gate_up", "mlp.down_proj.weight",
            ):
                if self.int8_mlp and name in ("gate_up", "mlp.down_proj.weight"):
                    layer[name] = _pack_mlp_int8(layer[name])
                else:
                    layer[name] = _pack_linear(layer[name])
        grid = self.lib.ink_draft_mlp_int8_grid if self.int8_mlp else self.lib.ink_draft_resident_grid
        grid.restype = integer
        self.block_grid = grid()
        if not self.block_grid:
            raise RuntimeError("DFlash2 resident grid is unavailable on this device")
        self.block_barrier = torch.empty(self.block_grid, dtype=torch.int32, device="cuda")
        self.block_weights = torch.tensor(
            [layer[name].data_ptr() for layer in self.layer for name in names],
            dtype=torch.int64, device="cuda",
        )
        self.workspace = torch.empty(
            self.lib.ink_draft_workspace_bytes(), dtype=torch.uint8, device="cuda"
        )
        if self.context_step is not None:
            self.context_step.argtypes = [ptr] * 8 + [integer] * 3 + [ptr, integer, ptr]
            self.context_batch.argtypes = [ptr] * 8 + [integer, integer, ptr]
            self.context_step.restype = self.context_batch.restype = integer
            self.context_counter = torch.zeros(2, dtype=torch.int32, device="cuda")
            self.context_weights = (
                self.w["fc.weight"].data_ptr(), self.w["hidden_norm.weight"].data_ptr(),
                self.block_weights.data_ptr(), self.context_norm.data_ptr(), self.freq.data_ptr(),
            )
            self.lib.ink_draft_context_batch_bytes.restype = ctypes.c_size_t
            size = self.lib.ink_draft_context_batch_bytes()
            # The shortlist and context update use disjoint intervals on one stream.
            arena = engine.raw_lm.arena
            self.context_scratch = (arena if arena.nbytes >= size else
                                    torch.empty(size, device="cuda", dtype=torch.uint8))
        self.block_output = torch.empty(
            (BLOCK - 1, H), device="cuda", dtype=torch.float16
        )
        if self.context_step is None:
            self.phase_table = torch.empty((2, 256, 64), device="cuda", dtype=torch.float32)
        self.host_edges = None
        if engine.host_verified_address:
            self.host_edges, self.edge_address = map_host_int32(self.lib, (BLOCK - 1, self.top_k))
            self.lattice_ready = torch.cuda.Event()
        if self.host_edges is None:
            self.edges = torch.empty((BLOCK - 1, self.top_k), device="cuda", dtype=torch.int32)
            self.edge_address = self.edges.data_ptr()
        head = engine.index["unembed.weight"]
        scale = engine.index["unembed.weight.scale"]
        self.vocab_top16 = None
        self.vocab_project = None
        if (head.get("layout") == "n128_k4" and head["dtype"] == "I8"
                and head["shape"][-1] == H and scale["dtype"] == "F16"
                and hasattr(self.lib, "ink_draft_vocab_top16")):
            arena = engine.raw_lm.arena
            self.lib.ink_draft_vocab_workspace_bytes.restype = ctypes.c_size_t
            needed = self.lib.ink_draft_vocab_workspace_bytes()
            if arena.nbytes < needed:
                # Target and proposer reuse scratch on the same stream.
                arena = engine.main.arena
            if arena.nbytes >= needed:
                self.vocab_top16 = self.lib.ink_draft_vocab_top16
                self.vocab_top16.argtypes = [ptr] * 7
                self.vocab_top16.restype = integer
                self.vocab_args = (engine.base + head["offset"], engine.base + scale["offset"],
                                   arena.data_ptr())
                self.unary = torch.empty((BLOCK - 1, 16), device="cuda", dtype=torch.float32)
                self.candidate_ids = torch.empty_like(self.unary, dtype=torch.int64)
                self.vocab_project = getattr(self.lib, "ink_draft_vocab_project", None)
                if self.vocab_project is not None:
                    self.vocab_project.argtypes = [ptr] * 9
                    self.vocab_project.restype = integer
                    self.projected = torch.empty((BLOCK - 1, spec["selector_rank"]),
                                                 dtype=torch.float16, device="cuda")

    def linear(self, x, w):
        x = x.contiguous()
        out = torch.empty((len(x), len(w)), dtype=torch.float16, device=x.device)
        err = self.lib.ink_draft_linear(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            len(x),
            len(w),
            x.shape[-1],
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"DFlash2 linear HIP error {err}")
        return out

    def _copy_saved_context(self, start, end, *, restore):
        # KV is [layer, K/V, ring position, head, channel]. A logical interval
        # may straddle physical row zero. The backup itself is chronological.
        while start < end:
            row = start % WINDOW
            count = min(end - start, WINDOW - row)
            saved = self.saved_context.narrow(2, start - self.saved_start, count)
            live = self.kv.narrow(2, row, count)
            dst, src = (live, saved) if restore else (saved, live)
            dst.copy_(src, non_blocking=True)
            start += count

    def _context(self, engine, anchor):
        first = start = max(0, anchor - WINDOW)
        continuing = engine.sequence_id == self.kv_sequence_id and self.cached_until <= anchor
        checkpoint = engine.prompt_checkpoint
        if continuing:
            start = max(start, self.cached_until)
        elif engine.sequence_id > self.kv_sequence_id and checkpoint is not None:
            # cached_until is the physical frontier. The target may have
            # confirmed a shorter prefix on any number of intervening turns.
            shared = min(anchor, checkpoint.draft_shared_until)
            live_start = max(start, self.cached_until - WINDOW)
            saved_start = max(start, self.saved_start)
            saved_end = min(shared, live_start, self.saved_end)
            if saved_start < saved_end:
                if start < saved_start:
                    self._project_context(engine, start, saved_start)
                self._copy_saved_context(saved_start, saved_end, restore=True)
                start = saved_end
            live_end = min(shared, self.cached_until)
            if live_start < live_end:
                if start < live_start:
                    self._project_context(engine, start, live_start)
                start = live_end
        if start < anchor:
            self._project_context(engine, start, anchor)
        if not continuing:
            self.saved_start = self.saved_end = first
            if self.saved_context is not None and anchor >= WINDOW:
                self.saved_end = first + self.saved_context.shape[2]
                self._copy_saved_context(first, self.saved_end, restore=False)
        self.kv_sequence_id = engine.sequence_id
        self.cached_until = anchor
        if checkpoint is not None:
            checkpoint.draft_shared_until = anchor

    def _project_context(self, engine, at, end):
        stream = torch.cuda.current_stream().cuda_stream
        pitch = len(engine.features)
        while at < end:
            row = at % pitch
            rows = min(end - at, pitch - row, 256)
            if self.context_step is not None:
                if rows <= BLOCK:
                    # A short projection can gather both sides of the feature ring.
                    if end - at <= min(BLOCK, pitch):
                        rows = end - at
                    err = self.context_step(
                        engine.features.data_ptr(), *self.context_weights, self.workspace.data_ptr(),
                        self.kv.data_ptr(), at, rows, pitch, self.context_counter.data_ptr(),
                        self.context_step_grid, stream,
                    )
                else:
                    err = self.context_batch(
                        engine.features[row].data_ptr(), *self.context_weights,
                        self.context_scratch.data_ptr(), self.kv.data_ptr(), at, rows, stream,
                    )
                if err:
                    raise RuntimeError(f"DFlash2 context projection HIP error {err}")
                at += rows
                continue
            feature = engine.features[row : row + rows].view(rows, 4 * H)
            ctx = self.linear(feature, self.w["fc.weight"])
            # Normalization reads each row before overwriting any element.
            err = self.lib.ink_draft_normalize(
                ctx.data_ptr(),
                self.w["hidden_norm.weight"].data_ptr(),
                ctx.data_ptr(),
                rows,
                stream,
            )
            if err:
                raise RuntimeError(f"DFlash2 context normalization HIP error {err}")
            kv = self.linear(ctx, self.context_weight)
            cs, sn = self.phase_table.unbind()
            err = self.lib.ink_draft_phase(
                self.freq.data_ptr(), at, rows, cs.data_ptr(), sn.data_ptr(), stream
            )
            if err:
                raise RuntimeError(f"DFlash2 rotary phase HIP error {err}")
            err = self.lib.ink_draft_context(
                kv.data_ptr(),
                self.context_norm.data_ptr(),
                cs.data_ptr(),
                sn.data_ptr(),
                self.kv.data_ptr(),
                at,
                rows,
                stream,
            )
            if err:
                raise RuntimeError(f"DFlash2 context cache HIP error {err}")
            at += rows

    def _block(self, anchor_id, anchor):
        err = self.block_forward(
            self.block_weights.data_ptr(),
            self.workspace.data_ptr(),
            self.block_output.data_ptr(),
            self.embed.data_ptr(),
            self.embed_norm.data_ptr(),
            self.w["norm.weight"].data_ptr(),
            self.freq.data_ptr(),
            self.kv.data_ptr(),
            anchor_id,
            self.mask_token,
            anchor,
            self.block_barrier.data_ptr(),
            self.block_grid,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"DFlash2 block HIP error {err}")
        return self.block_output

    def _score_lattice(self, engine, hidden, anchor_id, rows=BLOCK - 1, *, defer_readback=False):
        selector_weight = self.w["candidate_selector.hidden_projection.weight"]
        if self.vocab_top16 is not None:
            unary, ids = self.unary, self.candidate_ids
            args = (hidden.data_ptr(), *self.vocab_args, unary.data_ptr(), ids.data_ptr())
            stream = torch.cuda.current_stream().cuda_stream
            if self.vocab_project is not None:
                err = self.vocab_project(*args, selector_weight.data_ptr(), self.projected.data_ptr(), stream)
            else:
                err = self.vocab_top16(*args, stream)
            if err:
                raise RuntimeError(f"DFlash2 vocabulary HIP error {err}")
        else:
            logits = engine.run(engine.raw_lm, hidden.float().contiguous(), None, VOCAB)
            unary, ids = logits.topk(self.top_k)
        encode = self.w["candidate_selector.predecessor_codebook"]
        decode = self.w["candidate_selector.successor_codebook"]
        projected = self.projected if self.vocab_project is not None else self.linear(hidden, selector_weight)
        selector = self.select_lattice or self.expected_prefix or self.lib.ink_draft_confidence
        scratch = (rows, self.edge_probabilities.data_ptr()) if self.expected_prefix else ()
        stream = torch.cuda.current_stream()
        counter = (self.selector_counter.data_ptr(),) if self.select_lattice else ()
        err = selector(
            ids.data_ptr(),
            unary.data_ptr(),
            encode.data_ptr(),
            decode.data_ptr(),
            projected.data_ptr(),
            anchor_id,
            self.softcap,
            *scratch,
            self.edge_address,
            *counter,
            stream.cuda_stream,
        )
        if err:
            raise RuntimeError(f"DFlash2 candidate selector HIP error {err}")
        if self.host_edges is not None:
            if defer_readback:
                self.lattice_ready.record(stream)
                return None
            # The scheduler consumes the proposal before advancing this stream.
            stream.synchronize()
            return self.host_edges[:rows].tolist()
        return self.edges[:rows].tolist()

    def lattice_path(self, offset, rank, limit):
        path, probabilities = [], []
        for row in self.lattice[offset : offset + limit]:
            edge = row[rank]
            probabilities.append((edge >> CONFIDENCE_SHIFT) / 255)
            rank = edge & 15
            path.append((row[rank] >> 4) & TOKEN_MASK)
        return path, probabilities

    @torch.inference_mode()
    def propose(
        self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None,
        request=None, *, defer_readback=False, compact_greedy=False,
    ):
        if not sampled_token_ids or not sampled_token_ids[0]:
            return [[] for _ in sampled_token_ids]
        anchor = int(num_tokens_no_spec[0]) - 1
        sampled = sampled_token_ids[0]
        remaining = self.max_len - (anchor + 1)
        stop_ids = set()
        if request is not None and request.sampling_params is not None:
            params = request.sampling_params
            if params.max_tokens is not None:
                remaining = min(remaining, params.max_tokens - len(request.output_token_ids))
            stop_ids.update(params.stop_token_ids or ())
            if params.eos_token_id is not None:
                stop_ids.add(params.eos_token_id)
        # The target samples one additional token after a fully matched prefix.
        limit = min(self.max_proposal, remaining - 1)
        if anchor < 0 or limit <= 0 or any(token in stop_ids for token in sampled):
            self.last_sequence = -1
            return [[]]
        anchor_id = sampled[-1]
        seq = self.engine.sequence_id
        same_round = (
            self.last_sequence == seq
            and anchor == self.previous_anchor + len(sampled)
        )
        if same_round:
            self.policy.observe(len(sampled) - 1, anchor_id)
        else:
            self.policy.start_sequence(anchor, compact_greedy)
            # A new sequence can start with a suffix proposal before it ever
            # looks up a table or projects a new draft window.
            self.lattice = None
        self.previous_anchor = anchor
        self.last_sequence = seq

        checkpoint = self.engine.prompt_checkpoint
        step = None
        if checkpoint is not None and checkpoint.draft_history is not None:
            history = checkpoint.draft_history
            if compact_greedy:
                replay = history.replay(anchor, sampled, limit, stop_ids)
                if replay is not None:
                    self.lattice = None
                    self.policy.choose([], [], "replay", 0, anchor=anchor)
                    return [replay]
            greedy = (request is not None and request.sampling_params is not None
                      and request.sampling_params.temperature == 0)
            step = history.step(anchor, sampled, limit, stop_ids, WINDOW,
                                greedy=greedy, compact=compact_greedy and greedy)

        if not same_round and anchor_id == MODEL_MESSAGE_TOKEN:
            # A chat client may replay only the visible answer. The earlier
            # role marker then introduces text even if this turn starts with
            # a thinking segment. Condition the first draft on the new prompt.
            path, probabilities = [], []
        else:
            history = np.asarray(token_ids_cpu[0, :anchor + 1])
            path, probabilities = continuation(history, limit)
        if len(path) >= 2:
            source, offset = "suffix", 0
        else:
            source = "draft"
            offset = anchor - self.lattice_anchor
            rank = None
            # A target correction changes the hidden features conditioning all
            # remaining mask positions, even when the new anchor is shortlisted.
            if (same_round and len(sampled) - 1 == len(self.policy.previous)
                    and (self.policy.shortened_bonus is None or self.policy.shortened_bonus == anchor_id)
                    and self.lattice is not None
                    and 0 < offset < len(self.lattice)):
                rank = next(
                    (r for r, edge in enumerate(self.lattice[offset - 1])
                     if (edge >> 4) & TOKEN_MASK == anchor_id),
                    None,
                )
            if rank is not None:
                path, probabilities = self.lattice_path(offset, rank, limit)
                if self.policy.refresh(probabilities, offset):
                    rank = None
            if rank is None:
                deferred = defer_readback and self.host_edges is not None
                if (deferred and not same_round and checkpoint is not None
                        and checkpoint.reused_prefix > 0):
                    # Finish publishing this cached turn's first target token
                    # before submitting its first draft. The worker consumes
                    # the callback before another forward can modify the KV.
                    return partial(self._fresh_proposal, anchor_id, anchor, limit, stop_ids, False, False, step)
                return self._fresh_proposal(
                    anchor_id, anchor, limit, stop_ids, same_round, deferred and same_round, step)
        return self._select_proposal(path, probabilities, source, offset, False, stop_ids, step)

    @torch.inference_mode()
    def _fresh_proposal(self, anchor_id, anchor, limit, stop_ids, fresh, defer_readback, step):
        self.lattice_anchor = anchor
        if step is not None and step.lattice is not None:
            self.lattice = step.lattice
        else:
            # Only the draft network consumes projected KV. On a later miss
            # bring the physical window up to this anchor from target features.
            self._context(self.engine, anchor)
            hidden = self._block(anchor_id, anchor)
            self.lattice = self._score_lattice(
                self.engine, hidden, anchor_id, limit, defer_readback=defer_readback)
            if defer_readback:
                return partial(self._finish_pending_draft, limit, stop_ids, fresh, step)
            if step is not None:
                step.lattice = self.lattice
        path, probabilities = self.lattice_path(0, 0, limit)
        return self._select_proposal(path, probabilities, "draft", 0, fresh, stop_ids, step)

    def _finish_pending_draft(self, limit, stop_ids, fresh, step):
        # The single-sequence synchronous scheduler takes this result before
        # starting the next forward. Only this event protects the mapped slot.
        self.lattice_ready.synchronize()
        self.lattice = self.host_edges[:limit].tolist()
        if step is not None:
            step.lattice = self.lattice
        path, probabilities = self.lattice_path(0, 0, limit)
        return self._select_proposal(path, probabilities, "draft", 0, fresh, stop_ids, step)

    def _select_proposal(self, path, probabilities, source, offset, fresh, stop_ids, step):
        # A stop ID needs its predecessor's logits. The target can emit it as
        # the bonus token without evaluating that position or its descendants.
        for i, token in enumerate(path):
            if token in stop_ids:
                path, probabilities = path[:i], probabilities[:i]
                break
        selected = self.policy.choose(
            path, probabilities, source, offset, fresh, anchor=self.previous_anchor
        )
        if step is not None:
            selected = step.trim_rejected_tail(selected)
        return [selected]
