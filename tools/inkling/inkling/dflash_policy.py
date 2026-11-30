"""Choose the depth of a single-stream DFlash verification block."""

import numpy as np

TOKEN_MASK = (1 << 18) - 1
CONFIDENCE_SHIFT = 22
_SUFFIX_OFFSETS = np.arange(32)


def continuation(history, limit):
    """Find the longest repeated suffix and its observed continuation."""
    n = len(history)
    if n < 8:
        return [], []
    # Every eligible continuation has a matching four-token suffix. Gather
    # the earlier three IDs only at actual occurrences of the anchor token.
    ends = np.flatnonzero(history[3:-1] == history[-1]) + 3
    ends = ends[(history[ends - 1] == history[-2]) & (history[ends - 2] == history[-3])
                & (history[ends - 3] == history[-4])]
    if not len(ends):
        return [], []
    length = 4
    bound = min(n - 1, 32)
    while length < bound:
        if len(ends) == 1:
            # Its endpoint also bounds the backward comparison at position zero.
            end = int(ends[0])
            width = min(bound, end + 1)
            mismatches = np.flatnonzero(history[end - width + 1:end + 1] != history[-width:])
            length = width - 1 - int(mismatches[-1]) if len(mismatches) else width
            break
        if len(ends) <= 256:
            # Compare the remaining suffix in one gather. Bound the temporary
            # index matrix to at most 28 x 256 machine words for repetitive text.
            offsets = _SUFFIX_OFFSETS[length:bound]
            positions = ends[:, None] - offsets
            mismatch = (positions < 0) | (history[positions] != history[-1 - offsets])
            first_miss = np.where(mismatch.any(axis=1), mismatch.argmax(axis=1), len(offsets))
            extra = first_miss.max()
            ends = ends[first_miss == extra]
            length += int(extra)
            break
        previous = ends[ends >= length]
        previous = previous[history[previous - length] == history[-length - 1]]
        if not len(previous):
            break
        ends = previous
        length += 1
    if length < 6 and len(ends) < 2:
        return [], []
    path, probabilities = [], []
    for step in range(1, min(limit, length) + 1):
        ends = ends[ends + step < n]
        if not len(ends):
            break
        if len(ends) == 1:
            end = int(ends[0])
            stop = min(limit, length, n - end - 1)
            path.extend(history[end + step:end + stop + 1].tolist())
            for offset in range(step, stop + 1):
                support = length - offset + 1
                probabilities.append(support / (support + 2))
            break
        next_ids = history[ends + step]
        token = int(next_ids[0])
        matching = next_ids == token
        votes = np.count_nonzero(matching)
        if 4 * votes < 3 * len(ends):
            if 4 * votes > len(ends):
                break
            # A 75-percent winner is also the median, including when exactly
            # three of four endpoints agree. Selection needs no frequency sort.
            mid = len(ends) // 2
            token = int(np.partition(next_ids, mid)[mid])
            matching = next_ids == token
            votes = np.count_nonzero(matching)
            if 4 * votes < 3 * len(ends):
                break
        support = length - step + votes
        path.append(token)
        probabilities.append(float(support / (support + 2) * votes / len(ends)))
        ends = ends[matching]
    return path, probabilities


class VerificationPolicy:
    # MI50 resident target latency (s) indexed by the number of draft tokens.
    # The fifth target row switches verifier geometry. Keep that discontinuity
    # when interpolating the incremental cost of reading global KV.
    _short = (.0135, .0222, .0254, .0276, .0320, .0345, .0371, .0386)
    _long = (.0166, .0352, .0382, .0403, .0492, .0515, .0536, .0551)

    # Measured MI50 costs. A cache hit or a host scheduling delay must not
    # select a different verification width for the same greedy history.
    _fresh_draft = .0048
    _cached_path = .0001
    _scheduler = .0015

    def __init__(self):
        self.start_sequence(8192)

    def start_sequence(self, anchor, compact_greedy=False):
        self.short_prompt = anchor <= 8192
        self.short_greedy = self.short_prompt and compact_greedy
        self.shortened_bonus = None
        fraction = min(1., max(0., (anchor - 8192) / (131072 - 8192)))
        self.costs = [short + fraction * (long - short)
                      for short, long in zip(self._short, self._long)]
        self.hits = {}
        self.counts = {}
        self.previous = []
        self.previous_path = []
        self.bonus_edge = None
        self.fresh_samples = 0
        self.fresh_tokens = 0.
        self.fresh_variance = 0.
        self.fresh_seconds = 0.
        self.previous_fresh = False

    def observe(self, accepted, bonus_token=None):
        depth = len(self.previous)
        if self.previous_fresh:
            seconds = self.costs[depth] + self._fresh_draft + self._scheduler
            self.fresh_samples += 1
            weight = 1 / min(24, self.fresh_samples)
            reward = 1 + accepted
            delta = reward - self.fresh_tokens
            self.fresh_tokens += weight * delta
            self.fresh_variance += weight * (delta * (reward - self.fresh_tokens) - self.fresh_variance)
            self.fresh_seconds += weight * (seconds - self.fresh_seconds)
        for i, key in enumerate(self.previous[:accepted + 1]):
            self._observe_edge(key, i < accepted or self.previous_path[i] == bonus_token)
        if accepted == depth and self.bonus_edge is not None and bonus_token is not None:
            key, token = self.bonus_edge
            self._observe_edge(key, token == bonus_token)

    def _observe_edge(self, key, matched):
        self.counts[key] = self.counts.get(key, 0) + 1
        self.hits[key] = self.hits.get(key, 0) + matched

    def _best_depth(self, probabilities, source, offset, prefix_survival=None):
        """Maximize expected verified tokens per second over prefix lengths."""
        keys = []
        expected, survival = 1.0, 1.0
        best = 0
        fixed = self._scheduler + (self._fresh_draft if source == "draft" and offset == 0 else self._cached_path)
        rate = 1 / (self.costs[0] + fixed)
        for i, p in enumerate(probabilities):
            key = (source, min((offset + i) // 2, 3), min(int(p * 8), 7))
            keys.append(key)
            # Four observations of prior weight let each confidence bin adapt
            # to the target quantization and the current decoding workload.
            p = (4 * p + self.hits.get(key, 0)) / (4 + self.counts.get(key, 0))
            survival *= p
            if prefix_survival is not None:
                prefix_survival.append(survival)
            expected += survival
            candidate = expected / (self.costs[i + 1] + fixed)
            if candidate >= rate:
                rate, best = candidate, i + 1
        return best, rate, keys

    def refresh(self, probabilities, offset):
        """Redraft when a cached suffix is slower than recent fresh blocks."""
        if self.fresh_samples < 8 or offset == 0:
            return False
        _, reuse_rate, _ = self._best_depth(probabilities, "draft", offset)
        # Replacing a usable suffix incurs a full fresh draft. Allow for
        # variation in how many tokens recent fresh blocks actually earned.
        margin = 2 * (max(0., self.fresh_variance) / min(24, self.fresh_samples)) ** .5
        return reuse_rate * self.fresh_seconds < self.fresh_tokens - margin

    def _greedy_depth(self, anchor, survival):
        # A fully accepted block emits a bonus. Omitting its tail only costs
        # another step if the target also accepts the first omitted candidate.
        full = len(survival)
        seconds_per_token = self.fresh_seconds / self.fresh_tokens if self.fresh_samples >= 8 else None
        best, saving = full, 0.
        for depth in range(1 if full < 4 and seconds_per_token is not None else 4, full):
            # Stay in the same verifier geometry and 64-key KV partition.
            if (anchor + depth) // 64 != (anchor + full) // 64:
                continue
            if seconds_per_token is not None:
                # Each omitted matching edge costs one emitted token. Price
                # those tokens at this conversation's modeled fresh-block rate.
                loss = sum(survival[depth:]) * seconds_per_token
            else:
                recovery = self._fresh_draft + self._scheduler + self.costs[full - depth - 1]
                loss = survival[depth] * recovery
            net = self.costs[full] - self.costs[depth] - loss
            if net > saving:
                best, saving = depth, net
        return best

    def choose(self, path, probabilities, source, offset, fresh=False, *, anchor):
        survival = [] if self.short_greedy and source == "draft" and offset == 0 else None
        best, _, keys = self._best_depth(probabilities, source, offset, survival)
        self.shortened_bonus = None
        # On short prompts a fresh block has already paid for all mask rows.
        # Truncation can require redrafting after only a few committed tokens.
        if self.short_prompt and source == "draft" and offset == 0 and best:
            best = len(path) if survival is None else self._greedy_depth(anchor, survival)
            if best < len(path):
                self.shortened_bonus = path[best]
        self.previous = keys[:best]
        self.previous_path = path
        self.bonus_edge = (keys[best], path[best]) if best < len(path) else None
        self.previous_fresh = fresh
        return path[:best]
