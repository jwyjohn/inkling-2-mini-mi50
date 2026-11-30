"""vLLM sampling constraints for a single Inkling verification block."""

from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor, MinPLogitsProcessor, MinTokensLogitsProcessor,
)
from vllm.v1.sample.logits_processor.state import LogitsProcessors
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, apply_top_k_top_p


class DFlashLogitsProcessors(LogitsProcessors):
    def __init__(self, config, device, pin_memory):
        self.minimum = MinTokensLogitsProcessor(config, device, pin_memory)
        self.bias = LogitBiasLogitsProcessor(config, device, pin_memory)
        self.min_p = MinPLogitsProcessor(config, device, pin_memory)
        super().__init__([self.minimum, self.bias, self.min_p])
        self.after_minimum = LogitsProcessors([self.bias, self.min_p])

    def bonus_processors(self, depth):
        # This distribution is consumed only if every proposal was accepted.
        entry = self.minimum.min_toks.get(0)
        if entry and len(entry[1]) + depth >= entry[0]:
            return self.after_minimum
        return self

    def apply_block_bias(self, logits):
        if self.bias.biases:
            logits[:, self.bias.logits_slice[1]] += self.bias.bias_tensor

    def filter_block(self, logits, metadata):
        if metadata.all_greedy:
            return logits
        logits.div_(metadata.temperature.reshape(1, 1))
        logits = self.min_p.apply(logits)
        rows = len(logits)
        # vLLM's filter indexes one contiguous parameter per vocabulary row.
        # The single request either has an active top-k on every row or none.
        k = metadata.top_k.expand(rows).contiguous() if metadata.top_k is not None else None
        p = metadata.top_p.expand(rows).contiguous() if metadata.top_p is not None else None
        return apply_top_k_top_p(logits, k, p, has_topp_only_rows=k is None)

    def sample_topk_block(self, logits, metadata, sampler):
        top = sampler.topk_topp_sampler
        holder = metadata.thinking_budget_state_holder
        if (metadata.top_k is None or not metadata.no_penalties or self.minimum.min_toks
                or metadata.allowed_token_ids_mask is not None or metadata.bad_words_token_ids
                or (holder is not None and holder.has_tracked_requests())
                or type(top) is not TopKTopPSampler or top.forward != top.forward_native):
            return None
        # Active top-k uses the same per-row filter for the bonus and draft
        # positions. Keep the raw vocabulary scores if the client requested them.
        work = logits.clone() if metadata.max_num_logprobs is not None else logits
        self.apply_block_bias(work)
        filtered = self.filter_block(work, metadata)
        bonus, _ = top(filtered[-1:], metadata.generators, None, None)
        return filtered[:-1], bonus.int().view(1, 1)
