from torch import nn

from .prefix_cache import DFLASH_SESSION_REWIND
from .runtime import Engine, VOCAB


class SingleDecodeMetadata:
    """Upload the changing fields of one synchronous decode step together."""

    def __init__(self, runner, pin_memory):
        import torch

        # Two int32 lengths, a boolean, one int32 token ID, then the
        # int64 position. The positions tensor continues beyond the record
        # so prefill and dummy runs can use their ordinary contiguous views.
        with torch.inference_mode(False):
            host = torch.zeros(3, dtype=torch.int64, pin_memory=pin_memory)
            device = torch.zeros(runner.max_num_tokens + 2, dtype=torch.int64,
                                 device=runner.device)
            runner.seq_lens = device[:1].view(torch.int32)[:1]
            runner.num_computed_tokens = device[:1].view(torch.int32)[1:]
            runner.positions = device[2:]
            runner.optimistic_seq_lens_cpu = host[:1].view(torch.int32)[:1]
            mask = runner.discard_request_mask
            mask.gpu = device[1:2].view(torch.bool)[:1]
            mask.cpu = host[1:2].view(torch.bool)[:1]
            mask.np = mask.cpu.numpy()
        self.target = device[:3]
        self.source = host
        self.lengths = host[:1].view(torch.int32).numpy()
        self.host_token = host.view(torch.int32)[3:4].numpy()
        self.device_token = device[:2].view(torch.int32)[3:4]
        self.discard = mask.np
        self.position = host[2:].numpy()

    def upload(self, position, discard):
        self.lengths[0] = position + 1
        self.lengths[1] = position
        self.discard[0] = discard
        self.position[0] = position
        self.target.copy_(self.source, non_blocking=True)


class VerificationInputs:
    """Stage one synchronous Inkling anchor and its proposals in runner buffers."""

    def __init__(self, runner, pin_memory):
        import torch

        # Eight header words precede the runner's full-size ID array. Prefill
        # and the general preparer can still use each buffer independently.
        with torch.inference_mode(False):
            host = torch.zeros(8 + runner.max_num_tokens, dtype=torch.int32, pin_memory=pin_memory)
            device = torch.zeros_like(host, device=runner.device)
            self.positions = torch.arange(runner.max_model_len, dtype=torch.int64, device=runner.device)
            for buffer, span in (
                (runner.query_start_loc, slice(0, 2)),
                (runner.num_accepted_tokens, slice(5, 6)),
                (runner.num_scheduled_tokens, slice(6, 7)),
                (runner.num_decode_draft_tokens, slice(7, 8)),
                (runner.input_ids, slice(8, None)),
            ):
                buffer.cpu, buffer.gpu = host[span], device[span]
                buffer.np = buffer.cpu.numpy()
            runner.optimistic_seq_lens_cpu, runner.seq_lens = host[2:3], device[2:3]
            runner.num_computed_tokens = device[3:4]
            mask = runner.discard_request_mask
            mask.cpu, mask.gpu = host[4:5].view(torch.bool)[:1], device[4:5].view(torch.bool)[:1]
            mask.np = mask.cpu.numpy()
        self.host, self.device = host, device
        self.header = host[:8].numpy()

    def prepare(self, runner, output, counts):
        rows = output.total_num_scheduled_tokens
        batch = runner.input_batch
        if (not 1 <= rows <= 8 or batch.num_reqs != 1 or counts[0] != rows
                or runner.kv_cache_config.kv_cache_groups or batch.req_prompt_embeds
                or batch.prev_sampled_token_ids is not None or runner._pp_recv_work is not None
                or runner._lfm3_input_prepare is not None):
            return None
        req_id = batch.req_ids[0]
        start = int(batch.num_computed_tokens_cpu[0])
        end = start + rows
        depth = len(output.scheduled_spec_decode_tokens.get(req_id, ()))
        if (start < batch.num_prompt_tokens[0] or end > len(self.positions) or rows != depth + 1
                or (not depth and output.scheduled_spec_decode_tokens)):
            return None
        if not runner._inkling_decode_metadata_ready:
            # A general preparation or dummy run may have touched these two
            # vectors. Every row in this block belongs to request zero.
            width = min(8, runner.max_num_tokens)
            runner.req_indices.np[:width] = 0
            runner.req_indices.copy_to_gpu(width)
            runner.query_pos.np[:width] = runner.arange_np[:width]
            runner.query_pos.copy_to_gpu(width)
            runner._inkling_decode_metadata_ready = True
        runner._async_draft_token_ids_cpu = None
        runner._compute_prev_positions(1)
        self.header[:] = (0, rows, end, start, end < runner.requests[req_id].num_tokens,
                          batch.num_accepted_tokens_cpu[0], rows, depth or -1)
        runner.input_ids.np[:rows] = batch.token_ids_cpu[0, start:end]
        words = 8 + rows
        self.device[:words].copy_(self.host[:words], non_blocking=True)
        runner.positions[:rows].copy_(self.positions[start:end], non_blocking=True)
        if depth:
            spec = runner._inkling_verify_metadata[depth - 1]
            return spec.logits_indices, spec, rows
        return runner.single_decode_logits_indices, None, 1


def build_verification_metadata(input_ids):
    """Index views for one synchronous anchor and up to seven proposals."""
    import torch
    from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

    rows = min(8, input_ids.numel())
    with torch.inference_mode(False):
        counts = torch.arange(rows + 1, dtype=torch.int32, device=input_ids.device)
        indices = torch.arange(rows, dtype=torch.int64, device=input_ids.device)
    # The runner installs the scheduled IDs before forward and consumes the
    # rejection metadata before this single stream starts the next step.
    return tuple(
        SpecDecodeMetadata(
            draft_token_ids=input_ids[1:depth + 1],
            num_draft_tokens=[depth],
            cu_num_draft_tokens=counts[depth:depth + 1],
            cu_num_sampled_tokens=counts[depth + 1:depth + 2],
            target_logits_indices=counts[:depth],
            bonus_logits_indices=counts[depth:depth + 1],
            logits_indices=indices[:depth + 1],
        )
        for depth in range(1, rows)
    )


def _plain_greedy(metadata):
    from vllm.v1.sample.logits_processor.builtin import (
        LogitBiasLogitsProcessor, MinTokensLogitsProcessor,
    )

    if (not metadata.all_greedy or not metadata.no_penalties or metadata.logprob_token_ids
            or metadata.allowed_token_ids_mask is not None or metadata.bad_words_token_ids):
        return False
    holder = metadata.thinking_budget_state_holder
    if holder is not None and holder.has_tracked_requests():
        return False
    for processor in metadata.logitsprocs.non_argmax_invariant:
        if type(processor) is LogitBiasLogitsProcessor and not processor.biases:
            continue
        if type(processor) is MinTokensLogitsProcessor and not processor.min_toks:
            continue
        return False
    return True


def can_use_greedy_winner(metadata):
    return metadata.max_num_logprobs is None and _plain_greedy(metadata)


def can_discard_prompt_sample(metadata, sampler):
    from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS
    from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
    from vllm.v1.sample.sampler import Sampler, mixed_sample_eligible

    holder = metadata.thinking_budget_state_holder
    if type(sampler) is not Sampler or (holder is not None and holder.has_tracked_requests()):
        return False
    processors = metadata.logitsprocs
    if any(type(p) not in BUILTIN_LOGITS_PROCESSORS for p in
           (*processors.non_argmax_invariant, *processors.argmax_invariant)):
        return False
    if metadata.all_greedy:
        return not metadata.generators
    top = sampler.topk_topp_sampler
    return (metadata.all_random and type(top) is TopKTopPSampler
            and top.forward == top.forward_native and not mixed_sample_eligible(metadata, False))


def discard_prompt_sample(hidden, metadata, sampler):
    import torch
    from vllm.v1.outputs import SamplerOutput

    if metadata.all_random:
        # vLLM's native random_sample draws one exponential per vocabulary
        # entry. Keep the draw on its original generator. Bookkeeping applies
        # vLLM's usual offset correction for a discarded, seeded sample.
        dtype = torch.float64 if sampler.topk_topp_sampler.use_fp64_gumbel else torch.float32
        noise = hidden.new_empty((1, VOCAB), dtype=dtype)
        if metadata.generators:
            noise[0].exponential_(generator=metadata.generators[0])
        else:
            noise.exponential_()
    return SamplerOutput(sampled_token_ids=hidden[:0].view(torch.int32).view(1, 0),
                         logprobs_tensors=None)


def gather_block_logprobs(scores, sampled, count):
    import torch
    from vllm.v1.outputs import LogprobsTensors

    # RejectionSampler.parse_output removes the -1 slots after the first
    # correction. Use a valid vocabulary index for the gathers in those slots.
    ids = sampled.reshape(-1, 1).long().clamp_min_(0)
    chosen = scores.gather(1, ids)
    top_scores, top_ids = scores.topk(count, dim=-1)
    # vLLM includes ties when ranking the sampled token. With at most eight
    # rows the eager reduction avoids compiling a rank kernel on the first call.
    ranks = (scores >= chosen).sum(dim=-1)
    return LogprobsTensors(
        torch.cat((ids, top_ids), dim=1).int(),
        torch.cat((chosen, top_scores), dim=1),
        ranks,
    )


def sample_decode_greedy(logits, metadata, spec, sampler, *, defer_block_scores=False):
    from vllm.v1.outputs import SamplerOutput

    count = metadata.max_num_logprobs
    if count is not None and (sampler.logprobs_mode != "raw_logprobs"
                              or not 0 <= count <= logits.shape[-1] or not logits.shape[-1]):
        return None
    if spec is None:
        sampled = getattr(logits, "_inkling_greedy_token", None)
        if len(logits) != 1 or (sampled is None and count is None) or any(metadata.spec_token_ids or []):
            return None
    else:
        sampled = getattr(logits, "_inkling_verified_tokens", None)
        if (sampled is None or spec.num_draft_tokens != [len(logits) - 1]
                or spec.max_spec_len + 1 != len(logits)):
            return None
    if not _plain_greedy(metadata):
        return None
    if sampled is None:
        # Short prefill groups publish only the final vocabulary row.
        sampled = logits.argmax(dim=-1, keepdim=True).int()
    logprobs = None
    if count is not None and spec is not None and defer_block_scores:
        # The synchronous parser knows which verifier rows survived. Attach
        # the logits to a separate view since they already reference sampled.
        sampled = sampled.view_as(sampled)
        sampled._inkling_raw_scores = (logits, count, sampler)
    elif count is not None:
        logprobs = gather_block_logprobs(sampler.compute_logprobs(logits), sampled, count)
    return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=logprobs)


def emitted_block_logprobs(logits, sampled, valid, count, sampler):
    """Score the rows retained by vLLM's synchronous output parser."""
    size = int(valid.sum())
    if valid[:size].all():
        logits = logits[:size]
        ids = sampled[0, :size]
    else:
        # The verifier normally emits a contiguous prefix. Match the parser's
        # actual mask if it removes an invalid ID from the middle of a block.
        import torch

        rows = torch.as_tensor(valid.nonzero()[0], device=logits.device)
        logits = logits.index_select(0, rows)
        ids = sampled[0].index_select(0, rows)
    scores = gather_block_logprobs(sampler.compute_logprobs(logits), ids, count)
    return scores.tolists([0, size])


class InklingMI50ForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        config = vllm_config
        if (
            config.scheduler_config.max_num_seqs != 1
            or config.parallel_config.world_size != 1
        ):
            raise ValueError(
                "This cache layout requires one GPU and one sequence"
            )
        prefix_caching = config.cache_config.enable_prefix_caching
        if prefix_caching and (config.scheduler_config.async_scheduling
                               or config.model_config.enable_sleep_mode
                               or config.kv_transfer_config is not None):
            raise ValueError("MI50 prefix caching requires a synchronous resident worker with local KV")
        spec = config.speculative_config
        if spec is not None and (
            spec.method != "custom_class"
            or spec.model != "inkling.dflash.DFlashProposer"
            or spec.num_speculative_tokens != 7
        ):
            raise ValueError("Inkling MI50 supports the seven-token DFlash2 proposer")
        self.engine = Engine(
            config.model_config.model,
            config.model_config.max_model_len,
            config.scheduler_config.max_num_batched_tokens,
            draft_block=8 if spec is not None else 0,
            prefix_caching=prefix_caching,
            prompt_rewind=DFLASH_SESSION_REWIND if spec is not None and prefix_caching else 0,
            synchronous_readback=(config.model_config.enforce_eager
                                  and not config.scheduler_config.async_scheduling
                                  and not config.model_config.enable_sleep_mode),
        )
        self.prompt_checkpoint = self.engine.prompt_checkpoint
        self._decode_logits = None

    def embed_input_ids(self, input_ids):
        import torch

        info = self.engine.index["embed.weight"]
        base, size = info["offset"], info["shape"][0] * info["shape"][1] * 2
        table = (
            self.engine.blob[base : base + size]
            .view(torch.float16)
            .view(*info["shape"])
        )
        return table[input_ids.long()]

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None,
        inkling_verify=False, inkling_sample_prefill=False, inkling_sequence_start=None,
        inkling_history_only=False, inkling_winner_only=False, inkling_prompt_remaining=0,
        inkling_replay_prompt=False, inkling_read_checkpoint=None,
    ):
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("Inkling MI50 requires token IDs")
        self._decode_logits = None
        if inkling_read_checkpoint is not None:
            return self.prompt_checkpoint.replay_hidden(inkling_winner_only, read_at=inkling_read_checkpoint)
        if inkling_replay_prompt:
            self.engine._track_feature_sequence(positions, inkling_sequence_start)
            return self.prompt_checkpoint.replay_hidden(inkling_winner_only)
        if inkling_verify:
            hidden, logits = self.engine.verify_block(
                input_ids, positions, sequence_start=inkling_sequence_start, winner_only=inkling_winner_only)
            hidden._inkling_block_logits = logits
            return hidden
        if self.engine.decode is not None and len(input_ids) == 1:
            hidden, self._decode_logits = self.engine.decode_token(
                input_ids, positions, sequence_start=inkling_sequence_start, winner_only=inkling_winner_only)
            hidden._inkling_block_logits = self._decode_logits
            return hidden
        if inkling_sample_prefill and self.engine.prefill_head is not None:
            # After the final KV write, each of two four-tap convolutions can
            # affect three subsequent rows. All six have to leave the draft
            # feature ring before the first sample can use this shortcut.
            if inkling_history_only and (self.engine.features is None or
                    (self.engine.prefill_kv_prefix_count and
                     inkling_prompt_remaining >= len(self.engine.features) + 6)):
                empty = self.engine.prefill_history(input_ids, positions, sequence_start=inkling_sequence_start)
                empty._inkling_history_only = True
                return empty
            hidden, logits = self.engine.prefill_last_token(input_ids, positions, sequence_start=inkling_sequence_start)
            hidden._inkling_block_logits = logits
            return hidden
        return self.engine.forward(input_ids, positions, sequence_start=inkling_sequence_start)

    def compute_logits(self, hidden_states):
        block = getattr(hidden_states, "_inkling_block_logits", None)
        if block is not None:
            self._decode_logits = None
            return block
        logits, self._decode_logits = self._decode_logits, None
        if logits is not None and len(hidden_states) == 1:
            return logits
        return self.engine.logits(hidden_states)

    def load_weights(self, weights):
        # Engine loaded the packed device blob during construction.
        return set()
