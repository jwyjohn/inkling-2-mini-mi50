from pathlib import Path
from textwrap import indent

p = Path("/app/vllm/vllm/v1/engine/core.py")
s = p.read_text()
old = "if len(kv_cache_config.kv_cache_groups) == 0:"
assert s.count(old) == 1
p.write_text(s.replace(old, 'if len(kv_cache_config.kv_cache_groups) == 0 and vllm_config.model_config.hf_config.model_type != "inkling_mi50":'))

# The one-slot cache compares exact token IDs on admission. Hashing paged
# KV blocks on every accepted token would duplicate this work.
p = Path("/app/vllm/vllm/v1/engine/core.py")
s = p.read_text()
old = "if vllm_config.cache_config.enable_prefix_caching or kv_connector is not None:"
assert s.count(old) == 1
s = s.replace(old, 'if (vllm_config.cache_config.enable_prefix_caching and vllm_config.model_config.hf_config.model_type != "inkling_mi50") or kv_connector is not None:')
# The synchronous step has finished the worker operation before draining
# cancellations. A queued batch could already have overwritten the live rings.
at = s.index("        self._process_aborts_queue()", s.index("    def step(self)"))
s = s[:at] + """        progress = getattr(model_output, "inkling_prefill_progress", None)
        if progress is not None:
            self.scheduler._inkling_prefix.confirm_prefill(
                model_output.req_ids[0], progress, model_output.inkling_chunk_checkpoint)
""" + s[at:]
p.write_text(s)
p = Path("/app/vllm/vllm/v1/engine/core_client.py")
s = p.read_text()
old = "            outputs = self.get_output()"
at = s.index(old, s.index("class InprocClient(")) + len(old)
# The ROCm API server runs this client on its HTTP event loop. Give ready
# sockets and their ASGI handlers time between multi-second prefill chunks.
s = s[:at] + """
            prefix = getattr(self.engine_core.scheduler, "_inkling_prefix", None)
            if prefix is not None and prefix.confirmed_prefill is not None and prefix.confirmed_prefill[1] is not None:
                await asyncio.sleep(0.001)""" + s[at:]
p.write_text(s)
p = Path("/app/vllm/vllm/v1/core/sched/scheduler.py")
s = p.read_text()
old = "        self.kv_cache_manager = KVCacheManager("
assert s.count(old) == 1
s = s.replace(old, """        self._inkling_prefix = None
        if (vllm_config.model_config.hf_config.model_type == "inkling_mi50"
                and self.cache_config.enable_prefix_caching):
            from inkling.prefix_cache import DFLASH_SESSION_REWIND, SessionPrefix
            self._inkling_prefix = SessionPrefix(DFLASH_SESSION_REWIND if vllm_config.speculative_config else 0)
""" + old)
old = "        if connector is not None and connector.supports_divergent_local_hybrid_hits:"
start = s.index("    def _get_local_prefix_cache_hit(")
at = s.index(old, start)
s = s[:at] + """        if self._inkling_prefix is not None:
            return self.kv_cache_manager.empty_kv_cache_blocks, self._inkling_prefix.match(request), 0, False
""" + s[at:]
# A newly admitted session has no draft yet. vLLM normally appends seven
# placeholder IDs to a one-token hit to fill a captured decode graph.
old = "                        and num_new_tokens == 1\n                        and not prefill_scheduled"
assert s.count(old) == 1
s = s.replace(old, "                        and self._inkling_prefix is None\n" + old)
old = "                self.running.append(request)"
assert s.count(old) == 1
s = s.replace(old, old + """
                if self._inkling_prefix is not None:
                    inkling_rewind_parent = self._inkling_prefix.can_rewind_parent(num_computed_tokens)
                    inkling_draft_prefix_limit = self._inkling_prefix.aborted_prompt_end
                    if self._inkling_prefix.admit(request, num_computed_tokens):
                        inkling_checkpoint_reader = request.request_id""")
old = "        scheduled_new_reqs: list[Request] = []"
assert s.count(old) == 1
s = s.replace(old, "        inkling_checkpoint_reader = None\n        inkling_rewind_parent = False\n"
              "        inkling_draft_prefix_limit = None\n" + old)
old = "        scheduler_output = SchedulerOutput("
assert s.count(old) == 1
s = s.replace(old, old + "\n            inkling_checkpoint_reader=inkling_checkpoint_reader,\n"
              "            inkling_rewind_parent=inkling_rewind_parent,\n"
              "            inkling_draft_prefix_limit=inkling_draft_prefix_limit,")
# Record the tentative end before vLLM subtracts rejected proposals. Those
# writes determine which preceding convolution and feature rows are still live.
old = "            request.num_computed_tokens += num_scheduled_token\n"
assert s.count(old) == 1
s = s.replace(old, old + """            if (self._inkling_prefix is not None and self._inkling_prefix.rewind
                    and self._inkling_prefix.owner == request.request_id):
                self._inkling_prefix.record_write(request.num_computed_tokens)
""")
# Only advertise a chunk the worker actually saved. Its output tells the
# scheduler how much suffix is needed to rebuild any missing draft features.
old = "        sampled_token_ids = model_runner_output.sampled_token_ids"
at = s.index(old, s.index("    def update_from_output("))
s = s[:at] + """        if self._inkling_prefix is not None and model_runner_output.inkling_chunk_checkpoint is not None:
            self._inkling_prefix.record_chunk(model_runner_output.req_ids[0], *model_runner_output.inkling_chunk_checkpoint)
""" + s[at:]
old = "        assert request.is_finished()"
at = s.index(old, s.index("    def _free_request("))
s = s[:at] + """        if self._inkling_prefix is not None:
            self._inkling_prefix.finish(request)
""" + s[at:]
old = "        reset_successful = self.kv_cache_manager.reset_prefix_cache()"
assert s.count(old) == 1
s = s.replace(old, old + """
        if reset_successful and self._inkling_prefix is not None:
            self._inkling_prefix.clear()""")
p.write_text(s)
p = Path("/app/vllm/vllm/v1/core/sched/output.py")
s = p.read_text()
at = s.index("    @classmethod", s.index("class SchedulerOutput:"))
p.write_text(s[:at] + """    # Single-token read from a resident Inkling prompt. It leaves live KV in place.
    inkling_checkpoint_reader: str | None = None
    inkling_rewind_parent: bool = False
    inkling_draft_prefix_limit: int | None = None

""" + s[at:])
p = Path("/app/vllm/vllm/v1/outputs.py")
s = p.read_text()
at = s.index("    @staticmethod", s.index("class ModelRunnerOutput:"))
p.write_text(s[:at] + """    # Local MI50 chunk boundary and minimum suffix for safely restoring it.
    inkling_chunk_checkpoint: tuple[int, int] | None = None
    # A final prompt snapshot has no required continuation.
    inkling_prefill_progress: tuple[int, int | None] | None = None

""" + s[at:])
p = Path("/app/vllm/vllm/v1/core/kv_cache_manager.py")
s = p.read_text()
old = "            enable_caching=self.enable_caching,"
assert s.count(old) == 1
# Empty groups allocate no vLLM KV blocks. Keep request hit statistics on
# the manager while the Inkling worker owns the physical KV and checkpoints.
p.write_text(s.replace(old, "            enable_caching=self.enable_caching and bool(kv_cache_config.kv_cache_groups),"))
p = Path("/app/vllm/vllm/v1/sample/logits_processor/__init__.py")
s = p.read_text()
old = '        logger.warning(\n            "min_p and logit_bias parameters won\'t work with speculative decoding."'
assert s.count(old) == 1
p.write_text(s.replace(old, """        if (vllm_config.model_config.hf_config.model_type == "inkling_mi50"
                and vllm_config.scheduler_config.max_num_seqs == 1
                and vllm_config.speculative_config.model == "inkling.dflash.DFlashProposer"):
            from inkling.sampling import DFlashLogitsProcessors
            return DFlashLogitsProcessors(vllm_config, device, is_pin_memory)
""" + old))
p = Path("/app/vllm/vllm/v1/sample/sampler.py")
s = p.read_text()
old = "        num_logprobs = sampling_metadata.max_num_logprobs"
assert s.count(old) == 1
s = s.replace(old, old + """
        inkling_single_score = (num_logprobs is not None and 0 <= num_logprobs <= logits.shape[1]
                               and logprobs_mode == "raw_logprobs" and sampling_metadata.all_random
                               and logits.shape[0] == 1 and not predict_bonus_token
                               and getattr(logits, "_inkling_greedy_token", None) is not None)""")
old = """            logprobs_tensors = self.gather_logprobs(
                raw_logprobs, num_logprobs, token_ids=sampled
            )"""
assert s.count(old) == 1
s = s.replace(old, """            if inkling_single_score:
                from inkling.vllm_model import gather_block_logprobs
                logprobs_tensors = gather_block_logprobs(raw_logprobs, sampled, num_logprobs)
            else:
""" + indent(old, "    "))
p.write_text(s)
p = Path("/app/vllm/vllm/v1/sample/rejection_sampler.py")
s = p.read_text()
old = "        bonus_logits = logits[bonus_logits_indices]"
assert s.count(old) == 1
s = s.replace(old, """        inkling_random_block = (
            getattr(logits, "_inkling_random_block", False) and draft_probs is None
            and not self.synthetic_mode and self.sampler.logprobs_mode == "raw_logprobs"
            and not sampling_metadata.logprob_token_ids
            and (sampling_metadata.max_num_logprobs is None
                 or 0 <= sampling_metadata.max_num_logprobs <= logits.shape[1])
        )
        bonus_logits = logits[-1:].clone() if inkling_random_block else logits[bonus_logits_indices]""")
old = "                max_num_logprobs=-1,"
assert s.count(old) == 1
s = s.replace(old, "                max_num_logprobs=None if inkling_random_block else -1,")
old = "        raw_target_logits = logits[target_logits_indices]"
assert s.count(old) == 1
s = s.replace(old, "        raw_target_logits = logits[:-1] if inkling_random_block else logits[target_logits_indices]")
old = "        if need_repeat_indices:"
assert s.count(old) == 1
s = s.replace(old, """        block_bias = getattr(sampling_metadata.logitsprocs, "apply_block_bias", None)
        if block_bias is not None:
            block_bias(logits)
""" + old)
old = """        target_logits = apply_sampling_constraints(
            target_logits,
            metadata.cu_num_draft_tokens,
            sampling_metadata,
        )"""
assert s.count(old) == 1
s = s.replace(old, """        if block_filter is not None:
            target_logits = block_filter(target_logits, sampling_metadata)
        else:
""" + indent(old, "    "))
old = "                max_num_logprobs=None if inkling_random_block else -1,"
s = s.replace(old, old + """
                logitsprocs=(processors.bonus_processors(metadata.num_draft_tokens[0])
                             if block_filter is not None else processors),""")
start = s.index("        bonus_logits = logits[-1:]")
end = s.index("        output_token_ids = rejection_sample(", start)
s = s[:start] + """        processors = sampling_metadata.logitsprocs
        block_filter = getattr(processors, "filter_block", None)
        joint = (processors.sample_topk_block(logits, sampling_metadata, self.sampler)
                 if inkling_random_block and block_filter is not None else None)
        if joint is not None:
            target_logits, bonus_token_ids = joint
        else:
""" + indent(s[start:end], "    ") + s[end:]
old = "        if sampling_metadata.max_num_logprobs is not None:\n            logprobs_tensors = self._get_logprobs_tensors("
assert s.count(old) == 1
s = s.replace(old, """        if inkling_random_block and sampling_metadata.max_num_logprobs is not None:
            output_token_ids._inkling_raw_scores = (logits, sampling_metadata.max_num_logprobs, self.sampler)
        elif sampling_metadata.max_num_logprobs is not None:
            logprobs_tensors = self._get_logprobs_tensors(""")
old = "        output_logprobs = None\n        if logprobs_tensors is not None:"
assert s.count(old) == 1
s = s.replace(old, """        output_logprobs = None
        raw_scores = getattr(output_token_ids, "_inkling_raw_scores", None)
        if raw_scores is not None:
            from inkling.vllm_model import emitted_block_logprobs
            logits, count, sampler = raw_scores
            output_logprobs = emitted_block_logprobs(logits, output_token_ids, valid_mask[0], count, sampler)
        elif logprobs_tensors is not None:""")
p.write_text(s)
p = Path("/app/vllm/vllm/v1/worker/gpu_model_runner.py")
s = p.read_text()
old = "        sampler_output = self.rejection_sampler("
assert s.count(old) == 1
s = s.replace(old, """        if (self._inkling_verify_metadata and sampling_metadata.all_random
                and logits is not None and getattr(logits, "_inkling_verified_tokens", None) is not None
                and 2 <= len(logits) <= len(self._inkling_verify_metadata) + 1
                and spec_decode_metadata is self._inkling_verify_metadata[len(logits) - 2]):
            logits._inkling_random_block = True
""" + old)
start = s.index("            from lfm3_megakernel.greedy_sampler import create_lfm3_greedy_samplers")
end = s.index("\n        self.num_spec_tokens = 0", start)
s = s[:start] + '            if vllm_config.model_config.hf_config.model_type != "inkling_mi50":\n' + indent(s[start:end], "    ") + s[end:]
# This backend owns the KV cache. Empty vLLM attention metadata is normal,
# and the proposer checks the remaining sequence capacity before each block.
own_kv = '(self.model_config.hf_config.model_type == "inkling_mi50" and self.speculative_config is not None and self.speculative_config.method == "custom_class")'
for old, new in [
    ("if common_attn_metadata is None:\n            return False", "if common_attn_metadata is None:\n            return " + own_kv),
    ("def propose_draft_token_ids(sampled_token_ids):\n            assert spec_decode_common_attn_metadata is not None", "def propose_draft_token_ids(sampled_token_ids):\n            assert spec_decode_common_attn_metadata is not None or " + own_kv),
]:
    assert s.count(old) == 1
    s = s.replace(old, new)
# The synchronous custom proposer runs after bookkeeping has appended every
# sampled ID. Supply the active request's output budget and stop IDs.
old = '            draft_token_ids = cast(Any, self.drafter).propose('
assert s.count(old) == 1
at = s.index(old)
end = s.index('        elif ', at)
custom = s[at:end].replace('                slot_mappings=slot_mappings,',
                           '                slot_mappings=slot_mappings, **request_kwargs,')
assert custom != s[at:end]
s = (s[:at] + '            request_kwargs = {}\n'
     + '            if ' + own_kv + ' and self.input_batch.num_reqs == 1:\n'
     + '                request_kwargs["request"] = self.requests[self.input_batch.req_ids[0]]\n'
     + """                if (self._reuse_inkling_decode_metadata and not self.use_async_scheduling
                        and self.parallel_config.pipeline_parallel_size == 1
                        and self.parallel_config.data_parallel_size == 1
                        and self.speculative_config.model == "inkling.dflash.DFlashProposer"):
                    from inkling.vllm_model import can_use_greedy_winner
                    request_kwargs["compact_greedy"] = can_use_greedy_winner(self.input_batch.sampling_metadata)
                    request_kwargs["defer_readback"] = True
"""
     + custom + s[end:])
old = "    def _get_draft_token_ids_cpu(self) -> tuple[list[list[int]], list[str]]:\n"
assert s.count(old) == 1
s = s.replace(old, old + """        if self._reuse_inkling_decode_metadata and callable(self._draft_token_ids):
            # The core has published sampled tokens before this synchronous
            # post-step. Preserve the request IDs captured at submission.
            self._draft_token_ids = self._draft_token_ids()
            return self._draft_token_ids, self._draft_token_req_ids
""")
# The single-stream metadata buffers have four constant fields during
# ordinary decode. Other input preparation and dummy runs can overwrite
# these shared buffers, so invalidate the cached values at their writers.
old = "        self._single_decode_block_table_cache: list[tuple[str, int, int] | None] = []"
assert s.count(old) == 1
s = s.replace(old, old + """
        self._reuse_inkling_decode_metadata = (
            self.model_config.hf_config.model_type == "inkling_mi50"
            and self.max_num_reqs == 1 and not self.model_config.enable_sleep_mode
        )
        self._inkling_session_cache = (self.model_config.hf_config.model_type == "inkling_mi50"
                                       and self.cache_config.enable_prefix_caching)
        self._inkling_decode_metadata_ready = False
        self._inkling_step_metadata = None
        self._inkling_step_token = None
        self._inkling_verify_metadata = ()
        self._inkling_verify_inputs = None
        if (self._reuse_inkling_decode_metadata and self.speculative_config is not None
                and self.speculative_config.method == "custom_class" and self.model_config.enforce_eager
                and not self.use_async_scheduling):
            from inkling.vllm_model import VerificationInputs, build_verification_metadata
            if (self.speculative_config.model == "inkling.dflash.DFlashProposer"
                    and self.parallel_config.world_size == self.parallel_config.data_parallel_size == 1
                    and not self._disable_single_decode_prep_fastpath and not self.model_config.is_hybrid
                    and not self.is_pooling_model and not self.supports_mm_inputs
                    and not self.enable_prompt_embeds and not self.uses_mrope and not self.lora_config):
                self._inkling_verify_inputs = VerificationInputs(self, PIN_MEMORY)
            self._inkling_verify_metadata = build_verification_metadata(self.input_ids.gpu)
        if (self._reuse_inkling_decode_metadata and self.speculative_config is None
                and not self.use_async_scheduling and not self._disable_single_decode_prep_fastpath):
            from inkling.vllm_model import SingleDecodeMetadata
            self._inkling_step_metadata = SingleDecodeMetadata(self, PIN_MEMORY)""")
old = "        self._single_decode_block_table_cache = []"
assert s.count(old) == 1
s = s.replace(old, old + "\n        self._inkling_decode_metadata_ready = False")
old = "        single_decode_inputs = self._try_prepare_single_decode_inputs("
assert s.count(old) == 1
s = s.replace(old, """        if self._inkling_verify_inputs is not None:
            prepared = self._inkling_verify_inputs.prepare(self, scheduler_output, num_scheduled_tokens)
            if prepared is not None:
                return prepared
""" + old)
# A single full verification block has identity logits indices. All lengths
# and offsets are fixed by its depth, and the draft IDs follow the anchor.
old = """            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens, cu_num_tokens
            )"""
assert s.count(old) == 1
s = s.replace(old, """            if (self._inkling_verify_metadata and num_reqs == 1
                    and 1 <= (depth := int(num_draft_tokens[0])) <= len(self._inkling_verify_metadata)
                    and total_num_scheduled_tokens == depth + 1):
                spec_decode_metadata = self._inkling_verify_metadata[depth - 1]
            else:
""" + indent(old, "    "))
old = "                self.query_start_loc.np[1 : num_reqs + 1] = cum_num_tokens"
assert s.count(old) == 1
s = s.replace(old, "                self._inkling_decode_metadata_ready = False\n" + old)
begin = s.index("        self.query_start_loc.np[0] = 0", s.index("    def _try_prepare_single_decode_inputs"))
end = s.index("        self._compute_prev_positions(1)", begin)
prep = s[begin:end]
at_lengths = prep.index("        seq_len = position + 1")
at_constants = prep.index("        self.req_indices.np[0] = 0")
constants = prep[:at_lengths].rstrip() + "\n" + prep[at_constants:]
s = (s[:begin] + "        if not self._inkling_decode_metadata_ready:\n"
     + indent(constants, "    ") + "            self._inkling_decode_metadata_ready = self._reuse_inkling_decode_metadata\n\n"
     + prep[at_lengths:at_constants] + s[end:])
# _prepare_inputs calls the single-step probe for every real model forward.
# Only the text branch of _preprocess consumes the optional token alias.
old = '        if self._disable_single_decode_prep_fastpath:'
assert s.count(old) == 1
s = s.replace(old, '        self._inkling_step_token = None\n' + old)
old = '            self.input_ids.cpu[0] = self.input_batch.token_ids_cpu[0, position]\n            copy_input_ids_to_gpu = True'
assert s.count(old) == 1
s = s.replace(old, """            if self._inkling_step_metadata is not None and self.model_config.enforce_eager:
                self._inkling_step_metadata.host_token[0] = self.input_batch.token_ids_cpu[0, position]
                self._inkling_step_token = self._inkling_step_metadata.device_token
                copy_input_ids_to_gpu = False
            else:
                self.input_ids.cpu[0] = self.input_batch.token_ids_cpu[0, position]
                copy_input_ids_to_gpu = True""")
old = '            input_ids = self.input_ids.gpu[:num_input_tokens]\n            inputs_embeds = None'
assert s.count(old) == 1
s = s.replace(old, """            if self._inkling_step_token is not None and num_input_tokens == 1:
                input_ids = self._inkling_step_token
            else:
                if self._inkling_step_token is not None:
                    self.input_ids.gpu[:1].copy_(self._inkling_step_token)
                input_ids = self.input_ids.gpu[:num_input_tokens]
            self._inkling_step_token = None
            inputs_embeds = None""")
# In ordinary decode the scheduler already knows the two lengths, discard
# decision and absolute position on the CPU. Their disjoint device views
# can be refreshed with a single transfer before the resident model call.
start = s.index("        seq_len = position + 1", begin)
s = s[:start] + """        if self._inkling_step_metadata is not None:
            self._inkling_step_metadata.upload(position, position + 1 < self.requests[req_id].num_tokens)
            self._compute_prev_positions(1)
            if copy_input_ids_to_gpu:
                self.input_ids.copy_to_gpu(1)
            return self.single_decode_logits_indices, None, 1

""" + s[start:]
# For one request, vLLM selects an increasing suffix of the scheduled rows.
# When its length equals the whole unpadded input, the selection is identity.
old = "            model_output = self._model_forward("
assert s.count(old) == 1
s = s.replace(old, """            # Synchronous single-stream positions start at the scheduler's
            # committed CPU count. Async speculation can correct it on device.
            discard_prompt_sample = False
            if (self.model_config.hf_config.model_type == "inkling_mi50"
                    and self.speculative_config is not None and not self.use_async_scheduling
                    and num_reqs == 1 and input_ids is not None):
                model_kwargs = dict(model_kwargs, inkling_sequence_start=bool(
                    self.input_batch.num_computed_tokens_cpu[0] == 0))
            if (self.model_config.hf_config.model_type == "inkling_mi50"
                    and spec_decode_metadata is not None and num_reqs == 1
                    and input_ids is not None and 2 <= input_ids.shape[0] <= 8
                    and input_ids.shape[0] == num_tokens_unpadded == logits_indices.shape[0]):
                from inkling.vllm_model import can_use_greedy_winner
                selected_only = (self.model_config.enforce_eager and not self.use_async_scheduling
                    and not self.num_prompt_logprobs and not self.is_pooling_model
                    and not self.broadcast_pp_output and not scheduler_output.has_structured_output_requests
                    and not envs.VLLM_COMPUTE_NANS_IN_LOGITS and not self.rejection_sampler.synthetic_mode
                    and spec_decode_metadata.num_draft_tokens == [num_tokens_unpadded - 1]
                    and spec_decode_metadata.max_spec_len == num_tokens_unpadded - 1
                    and can_use_greedy_winner(self.input_batch.sampling_metadata))
                model_kwargs = dict(model_kwargs, inkling_verify=True, inkling_winner_only=selected_only)
            elif (self.model_config.hf_config.model_type == "inkling_mi50"
                    and not self.use_async_scheduling and self.model_config.enforce_eager
                    and spec_decode_metadata is None and num_reqs == 1 and input_ids is not None
                    and input_ids.shape[0] == num_tokens_unpadded == logits_indices.shape[0] == 1
                    and not self.num_prompt_logprobs and not self.is_pooling_model
                    and not self.broadcast_pp_output and not scheduler_output.has_structured_output_requests
                    and not envs.VLLM_COMPUTE_NANS_IN_LOGITS):
                from inkling.vllm_model import can_use_greedy_winner
                metadata = self.input_batch.sampling_metadata
                if not any(metadata.spec_token_ids or []) and can_use_greedy_winner(metadata):
                    model_kwargs = dict(model_kwargs, inkling_winner_only=True)
            # One ordinary request samples query_start_loc[1] - 1. The custom
            # proposer reads target features from its separate device ring.
            elif (self.model_config.hf_config.model_type == "inkling_mi50"
                    and spec_decode_metadata is None
                    and num_reqs == 1 and input_ids is not None and not self.num_prompt_logprobs
                    and not self.is_pooling_model and not self.broadcast_pp_output
                    and logits_indices.shape[0] == 1
                    and input_ids.shape[0] == num_tokens_unpadded
                    and (num_tokens_unpadded >= 32 or
                         (self.speculative_config is not None and num_tokens_unpadded > 8))):
                history_only = False
                prompt_remaining = 0
                if (num_tokens_unpadded >= 32 and not self.use_async_scheduling
                        and self.model_config.enforce_eager and self.discard_request_mask.np[0]
                        and not scheduler_output.has_structured_output_requests
                        and not envs.VLLM_COMPUTE_NANS_IN_LOGITS):
                    from inkling.vllm_model import can_discard_prompt_sample, can_use_greedy_winner
                    metadata = self.input_batch.sampling_metadata
                    plain_greedy = not self.input_batch.generators and can_use_greedy_winner(metadata)
                    discard_prompt_sample = plain_greedy or can_discard_prompt_sample(metadata, self.sampler)
                    prompt_remaining = int(self.input_batch.num_prompt_tokens[0]
                        - self.input_batch.num_computed_tokens_cpu[0] - num_tokens_unpadded)
                    if self._inkling_session_cache and not plain_greedy:
                        # These requests used to retain a complete checkpoint
                        # before their final chunk. Its features must already
                        # be valid at that boundary, even for a one-token read.
                        prompt_remaining -= self.scheduler_config.max_num_batched_tokens
                    history_only = discard_prompt_sample and prompt_remaining > 0
                model_kwargs = dict(model_kwargs, inkling_sample_prefill=True, inkling_history_only=history_only,
                                    inkling_prompt_remaining=prompt_remaining)
""" + old)
# Restore before the new request's forward. Reserve the ordinary prompt
# checkpoint and let an unused parent bank hold one intermediate boundary.
old = "            model_output = self._model_forward("
assert s.count(old) == 1
s = s.replace(old, """            checkpoint_length = 0
            if self._inkling_session_cache and num_reqs == 1:
                begin = int(self.input_batch.num_computed_tokens_cpu[0])
                prompt_len = int(self.input_batch.num_prompt_tokens[0])
                read_only = scheduler_output.inkling_checkpoint_reader == self.input_batch.req_ids[0]
                if read_only:
                    if begin != prompt_len - 1 or num_tokens_unpadded != 1 or spec_decode_metadata is not None:
                        raise RuntimeError("Checkpoint read requires one scheduled prompt row")
                    last_id = int(self.input_batch.token_ids_cpu[0, begin])
                    model_kwargs["inkling_read_checkpoint"] = (prompt_len, last_id)
                elif (scheduler_output.scheduled_new_reqs
                        or scheduler_output.scheduled_cached_reqs.resumed_req_ids):
                    last_id = int(self.input_batch.token_ids_cpu[0, prompt_len - 1]) if begin and prompt_len else None
                    if self.get_model().prompt_checkpoint.begin(begin, prompt_len, last_id,
                            rewind_parent=scheduler_output.inkling_rewind_parent,
                            draft_prefix_limit=scheduler_output.inkling_draft_prefix_limit):
                        if num_tokens_unpadded != 1 or spec_decode_metadata is not None:
                            raise RuntimeError("Prompt checkpoint replay requires one scheduled sampling row")
                        model_kwargs["inkling_replay_prompt"] = True
                    model_kwargs["inkling_sequence_start"] = True
                if (not read_only and begin < prompt_len and begin + num_tokens_unpadded <= prompt_len
                        and not model_kwargs.get("inkling_replay_prompt")):
                    checkpoint_length = begin + num_tokens_unpadded
""" + old)
at = s.index(old)
end = s.index("            )\n", at) + len("            )\n")
s = s[:end] + """            if discard_prompt_sample:
                model_output._inkling_discard_sample = True
            if checkpoint_length:
                last_id = int(self.input_batch.token_ids_cpu[0, checkpoint_length - 1])
                checkpoint = self.get_model().prompt_checkpoint
                if checkpoint_length == prompt_len:
                    checkpoint.save(checkpoint_length, model_output, last_id)
                    model_output._inkling_prefill_progress = (checkpoint_length, None)
                else:
                    saved = checkpoint.save_chunk(checkpoint_length, prompt_len,
                        self.scheduler_config.max_num_batched_tokens, model_output, last_id)
                    model_output._inkling_prefill_progress = checkpoint.live_prefill
                    if saved is not None:
                        model_output._inkling_chunk_checkpoint = saved
""" + s[end:]
old = "                req_ids=req_ids_output_copy,"
assert s.count(old) == 1
s = s.replace(old, old + '\n                inkling_chunk_checkpoint=getattr(hidden_states, "_inkling_chunk_checkpoint", None),'
              '\n                inkling_prefill_progress=getattr(hidden_states, "_inkling_prefill_progress", None),')
old = "                sample_hidden_states = hidden_states[logits_indices]\n                logits = self.model.compute_logits(sample_hidden_states)"
assert s.count(old) == 1
s = s.replace(old, """                if getattr(hidden_states, "_inkling_discard_sample", False):
                    sample_hidden_states, logits = hidden_states, None
                else:
                    sample_hidden_states = (hidden_states
                        if (getattr(hidden_states, "_inkling_block_logits", None) is not None
                            and hidden_states.shape[0] == logits_indices.shape[0])
                        else hidden_states[logits_indices])
                    logits = self.model.compute_logits(sample_hidden_states)""")
# Recompute scores from the retained hidden row if sampling requirements
# change after forward. The view drops the cached compact-output attribute.
old = "        if grammar_output is not None:\n            apply_grammar_bitmask("
assert s.count(old) == 1
s = s.replace(old, """        if grammar_output is not None:
            if getattr(logits, "_inkling_winner_only", False):
                logits = self.model.compute_logits(hidden_states.view_as(hidden_states))
            apply_grammar_bitmask(""")
old = "            sampler_output = self._sample(logits, spec_decode_metadata)"
assert s.count(old) == 1
s = s.replace(old, '''            sampler_output = None
            if getattr(hidden_states, "_inkling_discard_sample", False):
                from inkling.vllm_model import discard_prompt_sample
                sampler_output = discard_prompt_sample(hidden_states, self.input_batch.sampling_metadata, self.sampler)
            elif (grammar_output is None and logits is not None
                    and self.model_config.hf_config.model_type == "inkling_mi50"
                    and (spec_decode_metadata is None or not self.rejection_sampler.synthetic_mode)
                    and (self.input_batch.sampling_metadata.max_num_logprobs is None
                         or not self.use_async_scheduling)):
                from inkling.vllm_model import sample_decode_greedy
                sampler_output = sample_decode_greedy(
                    logits, self.input_batch.sampling_metadata, spec_decode_metadata, self.sampler,
                    defer_block_scores=not self.use_async_scheduling)
            if sampler_output is None:
                if getattr(logits, "_inkling_winner_only", False):
                    logits = self.model.compute_logits(hidden_states.view_as(hidden_states))
                sampler_output = self._sample(logits, spec_decode_metadata)
            else:
                self.input_batch.update_async_output_token_ids()''')
old = "                if max_gen_len == 1:\n                    # No spec decode tokens."
assert s.count(old) == 1
s = s.replace(old, """                if max_gen_len == 0 and getattr(hidden_states, "_inkling_discard_sample", False):
                    assert num_reqs == 1 and len(discard_sampled_tokens_req_indices) == 1
                    self.transfer_event.record()
                    self.transfer_event.synchronize()
                    valid_sampled_token_ids = [[]]
                elif max_gen_len == 1:
                    # No spec decode tokens.""")
# The compact verifier publishes accepted IDs to mapped memory on the same
# stream. Keep vLLM's existing placeholder, vocabulary and discard filtering.
old = """                    # Includes spec decode tokens.
                    valid_sampled_token_ids, logprobs_lists = (
                        RejectionSampler.parse_output(
                            sampled_token_ids,"""
assert s.count(old) == 1
s = s.replace(old, """                    # Includes spec decode tokens.
                    verified = getattr(sampled_token_ids, "_inkling_host_verified", None)
                    if verified is not None:
                        self.transfer_event.record()
                        self.transfer_event.synchronize()
                    valid_sampled_token_ids, logprobs_lists = (
                        RejectionSampler.parse_output(
                            verified if verified is not None else sampled_token_ids,""")
compile(s, str(p), "exec")
# A synchronous resident greedy step can write the int32 winner into
# mapped host memory. Keep the existing stream completion event before
# CPU access. Every other sampler uses its ordinary pinned copy.
old = """        pinned = self.sampled_token_ids_pinned_cpu[: sampled_token_ids.shape[0]]
        pinned.copy_(sampled_token_ids, non_blocking=True)"""
assert s.count(old) == 1
s = s.replace(old, """        pinned = getattr(sampled_token_ids, "_inkling_host_winner", None)
        if pinned is None:
            pinned = self.sampled_token_ids_pinned_cpu[: sampled_token_ids.shape[0]]
            pinned.copy_(sampled_token_ids, non_blocking=True)""")
p.write_text(s)
