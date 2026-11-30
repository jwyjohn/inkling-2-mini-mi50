"""Cross-request reuse of one MI50 sequence's resident causal state."""

# A 32-row compact prefill can save 29 rewind positions plus the three
# preceding convolution taps. The target verifier still accepts up to eight rows.
DFLASH_SESSION_REWIND = 32 - 3


class SessionPrefix:
    """Scheduler-side ownership and exact token identity for the worker's one slot."""

    def __init__(self, rewind):
        self.rewind = rewind
        self.clear()

    def clear(self):
        self.owner = None
        self.tokens = []
        self.salt = None
        self.prompt_end = 0
        self.written_end = 0
        self.prompt_written_end = 0
        self.parent_end = self.parent_written_end = 0
        self.parent_min_suffix = 0
        self.aborted_prompt_end = None
        self.confirmed_prefill = None
        self.partial_min_suffix = None

    def can_rewind_parent(self, start):
        return (not self.parent_min_suffix
                and max(1, self.parent_written_end - self.rewind) <= start < self.parent_end)

    def admit(self, request, start=0):
        """Return True for a checkpoint read, otherwise take ownership for new writes."""
        # Every retained boundary must also be a prefix of the new global KV.
        parent, parent_written, min_suffix = self.parent_end, self.parent_written_end, self.parent_min_suffix
        n = request.num_prompt_tokens
        # match() compared the prefix through start. vLLM schedules its final
        # row even when a complete checkpoint already holds that row's output.
        exact = (0 < n <= len(self.tokens) and start == n - 1 and request.prompt_token_ids
                 and request.prompt_token_ids[-1] == self.tokens[n - 1])
        primary_replay = exact and n == self.prompt_end
        parent_replay = exact and n == parent and not min_suffix
        if ((primary_replay or parent_replay) and getattr(request.sampling_params, "max_tokens", None) == 1
                and self._can_match(request)):
            return True
        inherited = 0
        if start:
            if not primary_replay and ((start == parent and n - parent >= min_suffix)
                                       or parent_replay or self.can_rewind_parent(start)):
                inherited = parent_written
            else:
                inherited = self.written_end if start > self.prompt_end else self.prompt_written_end
            if start >= self.prompt_end and self.prompt_end:
                parent, parent_written, min_suffix = self.prompt_end, self.prompt_written_end, 0
        if not start or start < parent:
            parent = parent_written = min_suffix = 0
        self.clear()
        self.parent_end, self.parent_written_end = parent, parent_written
        self.parent_min_suffix = min_suffix
        self.owner = request.request_id
        self.written_end = inherited
        self.prompt_written_end = max(inherited, request.num_prompt_tokens)
        return False

    def record_write(self, end):
        # A rejected speculative row still occupies a physical ring slot.
        self.written_end = max(self.written_end, end)

    def record_chunk(self, request_id, end, min_suffix):
        if self.owner == request_id:
            self.parent_end = end
            self.parent_written_end = max(end, self.written_end)
            self.parent_min_suffix = min_suffix

    def confirm_prefill(self, request_id, progress, saved_chunk):
        if self.owner == request_id:
            self.confirmed_prefill = progress
            if saved_chunk is not None:
                self.record_chunk(request_id, *saved_chunk)

    def finish(self, request):
        if self.owner != request.request_id:
            return
        written_end, prompt_written_end = self.written_end, self.prompt_written_end
        parent, parent_written, min_suffix = self.parent_end, self.parent_written_end, self.parent_min_suffix
        confirmed = self.confirmed_prefill
        self.clear()
        status = request.status.name
        if (status not in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED", "FINISHED_ABORTED")
                or request.resumable or request.prompt_embeds is not None
                or request.has_encoder_inputs or request.lora_request is not None):
            return
        # The last sample and rejected proposals have no committed target KV.
        end = min(request.num_computed_tokens, request.num_tokens - 1)
        if status == "FINISHED_ABORTED":
            # A preempted request can carry output IDs from an earlier admission.
            if request.num_preemptions:
                return
            if end < request.num_prompt_tokens:
                # An abort can arrive before the first token, even for a chunk
                # that has finished on the device. Require its worker result.
                if confirmed is None or confirmed[0] != request.num_computed_tokens:
                    return
                end, suffix = confirmed
                if end < request.num_prompt_tokens:
                    self.partial_min_suffix = max(1, suffix)
            elif not self.rewind or written_end - end > self.rewind:
                # A verification in flight can overwrite the live rolling state.
                end = request.num_prompt_tokens
            # Draft projections beyond this boundary depend on how far the
            # proposer ran before cancellation. Rebuild them from target features.
            self.aborted_prompt_end = min(end, request.num_prompt_tokens)
        elif end < request.num_prompt_tokens:
            return
        self.tokens = request.all_token_ids[:end]
        self.salt = request.cache_salt
        self.prompt_end = request.num_prompt_tokens if self.partial_min_suffix is None else 0
        self.written_end = written_end if written_end >= end else end + self.rewind
        self.prompt_written_end = prompt_written_end
        self.parent_end, self.parent_written_end = parent, parent_written
        self.parent_min_suffix = min_suffix

    def _can_match(self, request):
        return (bool(self.tokens) and bool(request.prompt_token_ids) and self.salt == request.cache_salt
                and not request.skip_reading_prefix_cache and not request.resumable
                and request.prompt_embeds is None and not request.has_encoder_inputs
                and request.lora_request is None and not request.num_preemptions
                and request.sampling_params is not None
                and request.sampling_params.prompt_logprobs is None)

    def _match_window(self, ids, first, end):
        if first > end or ids[:first] != self.tokens[:first]:
            return 0
        for i in range(first, end):
            if ids[i] != self.tokens[i]:
                return i
        return end

    def match(self, request):
        ids = request.prompt_token_ids
        if not self._can_match(request):
            return 0
        # Keep the last input for logits. Check the full live prefix first.
        limit = len(ids) - 1
        live = len(self.tokens)
        if self.partial_min_suffix is not None:
            # No last-row output exists here. A KV-only chunk also needs
            # enough new positions to refill the drafter's feature window.
            return live if len(ids) - live >= self.partial_min_suffix and ids[:live] == self.tokens else 0
        if limit >= live and ids[:live] == self.tokens:
            return live
        # Rejected proposals also write physical ring slots. Count those
        # writes when finding the oldest restorable committed position.
        first_live = max(self.prompt_end + 1, self.written_end - self.rewind)
        live_end = min(limit, live)
        if first_live < live:
            hit = self._match_window(ids, first_live, live_end)
            if hit:
                return hit
        # The prompt checkpoint contains the preceding convolution taps, local
        # KV window and draft features for every supported rewind position.
        if ((not self.rewind or getattr(request.sampling_params, "max_tokens", None) == 1)
                and len(ids) == self.prompt_end
                and ids == self.tokens[:self.prompt_end]):
            # The saved output is readable even if later writes passed the
            # speculative rewind window. vLLM still schedules one sampling row.
            return limit
        end = min(limit, self.prompt_end)
        earliest = max(1, self.prompt_written_end - self.rewind)
        hit = self._match_window(ids, earliest, end)
        if hit:
            return hit
        parent = self.parent_end
        if parent and len(ids) - parent >= self.parent_min_suffix and ids[:parent] == self.tokens[:parent]:
            return min(limit, parent)
        # A complete parent also retains its preceding convolution taps,
        # local KV and draft features. A KV-only chunk requires its full prefix.
        if parent and not self.parent_min_suffix:
            return self._match_window(ids, max(1, self.parent_written_end - self.rewind), min(limit, parent))
        return 0


class DraftStep:
    __slots__ = ("key", "lattice", "proposal", "submitted", "rejected_at", "compact")

    def __init__(self, key):
        self.key = key
        self.lattice = None
        self.proposal = None
        self.submitted = None
        self.rejected_at = None
        self.compact = False

    def trim_rejected_tail(self, path):
        if self.submitted is None:
            return path
        ids = tuple(path)
        keep = len(ids)
        if self.proposal == ids and self.rejected_at is not None:
            # The target can emit the first rejected edge as its bonus.
            # Preserve the verifier's row group and last global-KV partition.
            anchor = self.key[0]
            partition_start = ((anchor + keep) // 64) * 64
            keep = max(self.rejected_at, 4 if keep >= 4 else 1, partition_start - anchor)
        self.proposal = ids
        self.rejected_at = None
        self.submitted = keep
        return path[:keep] if keep < len(ids) else path


class PromptDraftHistory:
    """Fresh draft lattices for one exact prompt and one verified continuation."""

    def __init__(self, prompt_end):
        self.prompt_end = prompt_end
        self.steps = []
        self.cursor = 0
        self.stop_ids = frozenset()
        self.next_replay = None

    def replay(self, anchor, sampled, limit, stop_ids):
        """Propose previously verified greedy IDs for this exact prompt."""
        if self.cursor == 0:
            self.next_replay = None
            if not self.steps or self.steps[0].key != (anchor, tuple(sampled), limit):
                return None
            index = 0
        elif self.next_replay is not None:
            index, expected = self.next_replay
            self.next_replay = None
            if tuple(sampled) != expected:
                return None
        else:
            return None
        first = self.steps[index]
        if (first.key[0] != anchor or first.key[2] != limit or not first.compact or first.proposal is None
                or stop_ids != self.stop_ids or index + 1 >= len(self.steps)):
            # Resume the lattice path at an original boundary when possible.
            if first.key == (anchor, tuple(sampled), limit):
                self.cursor = index
            return None

        width = first.submitted
        group = 4 if width >= 4 else 1 if width else 0
        partition = (anchor + width) // 64
        # A single replayed block can drop rejected rows after its bonus
        # while retaining the original geometry and final KV partition.
        emitted = self.steps[index + 1].key[1]
        if len(emitted) > width + 1 or emitted[:-1] != first.proposal[:len(emitted) - 1]:
            return None
        keep = min(width, max(len(emitted) - 1, group, 64 * partition - anchor))
        proposal = list(first.proposal[:keep])
        next_index, expected = index + 1, emitted
        joined = list(emitted)
        # Leave a recorded single block at the end so normal draft history
        # can resume if a replay continues beyond the recorded output.
        for i in range(index + 1, len(self.steps) - 2):
            step = self.steps[i]
            if not step.compact or not step.submitted or not width:
                break
            if (step.submitted >= 4) != (width >= 4) or (step.key[0] + step.submitted) // 64 != partition:
                break
            more = self.steps[i + 1].key[1]
            if (step.proposal is None or len(more) > step.submitted + 1
                    or more[:-1] != step.proposal[:len(more) - 1]):
                break
            joined.extend(more)
            depth = len(joined) - 1
            if depth > limit:
                break
            if depth >= group and (depth >= 4) == (width >= 4) and (anchor + depth) // 64 == partition:
                proposal = joined[:-1]
                next_index, expected = i + 1, tuple(joined)
        self.next_replay = next_index, expected
        self.cursor = None
        return proposal

    def step(self, anchor, sampled, limit, stop_ids, window, *, greedy=False, compact=False):
        # Limit retained CPU data to one draft window of generated positions.
        self.next_replay = None
        index = self.cursor
        if index is None:
            return None
        expected = self.steps[index - 1].key[0] + len(sampled) if index else self.prompt_end
        if (anchor != expected or (not index and len(sampled) != 1)
                or anchor - self.prompt_end >= window):
            self.cursor = None
            return None
        if not index and stop_ids != self.stop_ids:
            # Stops can truncate a verifier block. The draft network and its
            # selector only consumed the verified prefix and proposal length.
            self.stop_ids = frozenset(stop_ids)
            for step in self.steps:
                step.rejected_at = None
                step.compact = False
        if index:
            previous = self.steps[index - 1]
            accepted = len(sampled) - 1
            # The bonus also observes the first omitted proposal when a
            # previously shortened block matches every submitted candidate.
            previous.rejected_at = None
            if (previous.submitted is not None and previous.proposal is not None
                    and accepted <= previous.submitted and accepted < len(previous.proposal)
                    and sampled[-1] != previous.proposal[accepted]):
                previous.rejected_at = accepted
        key = (anchor, tuple(sampled), limit)
        if index < len(self.steps) and key != self.steps[index].key:
            del self.steps[index:]
        if index == len(self.steps):
            self.steps.append(DraftStep(key))
        self.cursor += 1
        step = self.steps[index]
        # A non-greedy request still uses its draft lattice. Only a greedy
        # proposal submitted from this step can establish a rejection hint.
        step.submitted = 0 if greedy else None
        step.compact = compact
        return step


class PromptCheckpoint:
    """Current and parent prompt boundaries for the sliding KV, convolution and draft rings."""

    def __init__(self):
        self.sizes = {}
        self.length = 0
        self.parent_length = 0
        self.parent_min_suffix = 0
        self.features_ready_at = 0
        self.parent_output = None
        self.reused_prefix = 0
        self.pending_draft_prefix = 0
        self.draft_shared_until = 0
        self.draft_history = None
        self.live_prefill = None

    def reserve(self, key, size):
        # The backbone describes its state before the instruction stream is
        # compiled. Use its actual sizes for all supported context/chunk sizes.
        self.sizes[key] = size
        return key

    def bind(self, engine, schedule):
        import torch

        self.rewind = engine.conv_span - 3
        # Each six-visit cycle ends with full attention. The eight global KV
        # arrays stay in place while either branch appends to their prefix.
        global_kv = {key for key in self.sizes if key[1] == "kv" and key[0] % 6 == 5}
        size = sum(n for key, n in self.sizes.items() if key not in global_kv)
        self.live = torch.empty(size, dtype=torch.uint8, device=engine.blob.device)
        self.saved = torch.empty_like(self.live)
        self.features = engine.features
        self.saved_features = torch.empty_like(self.features) if self.features is not None else None
        self.parent_saved = torch.empty_like(self.saved)
        self.parent_features = torch.empty_like(self.features) if self.features is not None else None
        self.last_hidden = None
        at = 0
        for key, n in self.sizes.items():
            if key in global_kv:
                tensor = torch.empty(n, dtype=torch.uint8, device=engine.blob.device)
            else:
                tensor = self.live.narrow(0, at, n)
                at += n
            engine.states[key] = tensor
        pointers = {key: value.data_ptr() for key, value in engine.states.items()}
        for _, _, _, _, operands in schedule.code:
            for i, arg in enumerate(operands):
                if isinstance(arg, tuple) and arg in pointers:
                    operands[i] = pointers[arg]

    def _snapshot_output(self, length, hidden, last_token_id):
        last_scores = last_winner = history = None
        if self.rewind:
            # The sampler can modify scores and the next step overwrites the
            # mapped host winner. Snapshot the original device values.
            scores = getattr(hidden, "_inkling_block_logits", None)
            if scores is not None:
                if scores.numel():
                    last_scores = scores[-1:].clone()
                winner = getattr(scores, "_inkling_greedy_token", None)
                if winner is not None:
                    last_winner = winner.clone()
            history = PromptDraftHistory(length)
        return last_token_id, hidden[-1:].clone(), last_scores, last_winner, history

    def save(self, length, hidden, last_token_id=None):
        self.live_prefill = None
        self.saved.copy_(self.live, non_blocking=True)
        if self.features is not None:
            self.saved_features[:length].copy_(self.features[:length], non_blocking=True)
        (self.last_token_id, self.last_hidden, self.last_scores,
         self.last_winner, self.draft_history) = self._snapshot_output(length, hidden, last_token_id)
        self.length = length

    def save_chunk(self, end, prompt_length, chunk_size, hidden, last_token_id):
        """Use the spare parent bank for the boundary before the final chunk."""
        if getattr(hidden, "_inkling_history_only", False):
            # DFlash history-only prefill stops at the final KV write. Two
            # four-tap convolutions must age out before the feature ring fills.
            self.features_ready_at = end + (len(self.features) + 6 if self.features is not None else 1)
        min_suffix = max(0, self.features_ready_at - end)
        self.live_prefill = (end, min_suffix)
        if self.parent_length or prompt_length - end > chunk_size:
            return None
        self.parent_saved.copy_(self.live, non_blocking=True)
        if self.features is not None and min_suffix < len(self.features):
            self.parent_features[:end].copy_(self.features[:end], non_blocking=True)
        self.parent_output = None if min_suffix else self._snapshot_output(end, hidden, last_token_id)
        self.parent_length, self.parent_min_suffix = end, min_suffix
        return end, min_suffix

    def replay_hidden(self, winner_only, read_at=None):
        if read_at is None or read_at == (self.length, self.last_token_id):
            hidden, scores, winner = self.last_hidden, self.last_scores, self.last_winner
        elif (self.parent_output is not None and read_at == (self.parent_length, self.parent_output[0])):
            _, hidden, scores, winner, _ = self.parent_output
        else:
            raise RuntimeError("Requested output has no matching resident prompt checkpoint")
        hidden = hidden.view_as(hidden)
        if scores is not None:
            scores = scores.clone()
        elif winner_only and winner is not None:
            scores = hidden[:, :0]
            scores._inkling_winner_only = True
        else:
            return hidden
        if winner is not None:
            scores._inkling_greedy_token = winner.clone()
        hidden._inkling_block_logits = scores
        return hidden

    def begin(self, start, prompt_length=None, last_token_id=None, *, rewind_parent=False,
              draft_prefix_limit=None):
        self.features_ready_at = 0
        live, self.live_prefill = self.live_prefill, None
        if start and not self.length:
            if (live is None or live[0] != start or prompt_length is None
                    or prompt_length - start < max(1, live[1])):
                raise RuntimeError("Prefix hit without a matching resident prefill boundary")
            self.features_ready_at = start + live[1]
        # The scheduler already compared every ID up to start. A speculative
        # rewind can also land here when only the final input changed.
        replay_last = bool(start and start == self.length - 1 and (
            (not self.rewind and prompt_length is None)
            or (prompt_length == self.length and last_token_id is not None
                and last_token_id == self.last_token_id)))
        parent_replay = (self.parent_output is not None and start > 0 and start == self.parent_length - 1
                         and prompt_length == self.parent_length and last_token_id is not None
                         and last_token_id == self.parent_output[0])
        if parent_replay:
            # The older prompt is now the active one. Its former descendant
            # cannot be retained across a different continuation.
            self.saved, self.parent_saved = self.parent_saved, self.saved
            self.saved_features, self.parent_features = self.parent_features, self.saved_features
            self.length = self.parent_length
            (self.last_token_id, self.last_hidden, self.last_scores,
             self.last_winner, self.draft_history) = self.parent_output
            replay_last = True

        if 0 < start <= self.length:
            if rewind_parent and not replay_last and (self.parent_output is None or
                    not max(1, self.parent_length - self.rewind) <= start < self.parent_length):
                raise RuntimeError("Prefix hit exceeds the resident parent rewind window")
            at_parent = (start == self.parent_length and (not self.parent_min_suffix
                         or (prompt_length is not None and prompt_length - start >= self.parent_min_suffix)))
            if not replay_last and (rewind_parent or at_parent):
                source, features, count = self.parent_saved, self.parent_features, self.parent_length
                if self.parent_min_suffix:
                    self.features_ready_at = start + self.parent_min_suffix
                    if features is not None and self.parent_min_suffix >= len(features):
                        count = 0
            else:
                if not replay_last and start < self.length - self.rewind:
                    raise RuntimeError("Prefix hit exceeds the resident prompt checkpoint")
                source, features, count = self.saved, self.saved_features, self.length
            self.live.copy_(source, non_blocking=True)
            if self.features is not None and count:
                self.features[:count].copy_(features[:count], non_blocking=True)

        if self.length and start >= self.length:
            # Rotate the two destinations. Saving a new child costs the same
            # number of copies as saving a single prompt.
            self.saved, self.parent_saved = self.parent_saved, self.saved
            self.saved_features, self.parent_features = self.parent_features, self.saved_features
            self.parent_length = self.length
            self.parent_min_suffix = 0
            self.parent_output = (self.last_token_id, self.last_hidden, self.last_scores,
                                  self.last_winner, self.draft_history)
        elif not start or start < self.parent_length:
            self.parent_length = 0
            self.parent_min_suffix = 0
            self.parent_output = None
        if not replay_last:
            self.length = 0
            self.draft_history = None
        elif self.draft_history is not None:
            self.draft_history.cursor = 0
        self.reused_prefix = self.length if replay_last else start
        self.pending_draft_prefix = self.reused_prefix
        if draft_prefix_limit is not None:
            self.pending_draft_prefix = min(self.pending_draft_prefix, draft_prefix_limit)
        return replay_last
