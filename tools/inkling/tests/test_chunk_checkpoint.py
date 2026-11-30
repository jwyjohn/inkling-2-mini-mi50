import unittest
from types import SimpleNamespace

import torch
from inkling.prefix_cache import DFLASH_SESSION_REWIND, PromptCheckpoint, PromptDraftHistory, SessionPrefix


def checkpoint():
    p = PromptCheckpoint()
    p.rewind = 8
    p.live = torch.tensor([1])
    p.saved = torch.zeros_like(p.live)
    p.parent_saved = torch.zeros_like(p.live)
    p.features = torch.arange(8)
    p.saved_features = torch.zeros_like(p.features)
    p.parent_features = torch.zeros_like(p.features)
    return p


def request(ids, salt="chat"):
    return SimpleNamespace(request_id="r", prompt_token_ids=ids, num_prompt_tokens=len(ids), cache_salt=salt,
                           sampling_params=SimpleNamespace(prompt_logprobs=None, max_tokens=1),
                           skip_reading_prefix_cache=False, resumable=False,
                           prompt_embeds=None, has_encoder_inputs=False,
                           lora_request=None, num_preemptions=0)


class ChunkCheckpointTests(unittest.TestCase):
    def test_tail_edit_accounts_for_speculative_writes_past_each_boundary(self):
        session = SessionPrefix(DFLASH_SESSION_REWIND)
        session.salt, session.tokens = "chat", list(range(194))
        session.prompt_end, session.prompt_written_end = 128, 133
        session.written_end = 200

        def edit(at):
            return session.match(request(session.tokens[:at] + [999] * 32))

        first_prompt = session.prompt_written_end - DFLASH_SESSION_REWIND
        first_live = session.written_end - DFLASH_SESSION_REWIND
        self.assertEqual(edit(first_prompt), first_prompt)
        self.assertEqual(edit(first_prompt - 1), 0)
        self.assertEqual(edit(first_live), first_live)
        self.assertEqual(edit(first_live - 1), session.prompt_end)

    def test_changed_stops_keep_lattices_only_on_the_verified_continuation(self):
        history = PromptDraftHistory(16)
        def step(anchor, sampled, stops, limit=7):
            return history.step(anchor, sampled, limit, stops, 2048, greedy=True)

        path = [4, 5, 6, 7, 8, 9, 10]
        first = step(16, [3], {80})
        first.lattice = object()
        first.trim_rejected_tail(path)
        second = step(18, [4, 11], {80})
        self.assertEqual(first.rejected_at, 1)
        history.cursor = 0
        replay = step(16, [3], {81})
        self.assertIs(replay, first)
        self.assertIsNotNone(replay.lattice)
        self.assertEqual(replay.trim_rejected_tail(path), path)
        self.assertIs(step(18, [4, 11], {81}), second)

        history.cursor = 0
        step(16, [3], {81})
        self.assertIsNot(step(18, [4, 12], {81}), second)
        history.cursor = 0
        self.assertIsNone(step(16, [3], {81}, limit=3).lattice)

    def test_one_token_read_keeps_both_outputs_and_the_live_continuation(self):
        p = checkpoint()
        hidden = torch.tensor([[0.5]])
        hidden._inkling_block_logits = torch.tensor([[2., 3.]])
        p.save(16, hidden, 15)
        p.begin(16, 24, 23)
        p.live.fill_(2)
        p.save(24, hidden + 1, 23)
        p.live.fill_(3)
        history = p.draft_history

        s = SessionPrefix(8)
        s.tokens, s.salt = list(range(30)), "chat"
        s.prompt_end, s.prompt_written_end, s.written_end = 24, 34, 34
        s.parent_end, s.parent_written_end = 16, 16
        for length in (16, 24):
            req = request(s.tokens[:length])
            self.assertTrue(s.admit(req, s.match(req)))
            s.finish(req)
            output = p.replay_hidden(False, read_at=(length, length - 1))
            self.assertEqual(output.item(), 0.5 if length == 16 else 1.5)
            if length == 16:
                output._inkling_block_logits.zero_()
                again = p.replay_hidden(False, read_at=(length, 15))
                self.assertEqual(again._inkling_block_logits.tolist(), [[2., 3.]])
        self.assertEqual(s.match(request(list(range(32)))), 30)
        self.assertEqual((p.length, p.parent_length, p.live.item()), (24, 16, 3))
        self.assertIs(p.draft_history, history)

    def test_single_token_prompt_read_requires_a_cache_match_even_at_start_zero(self):
        s = SessionPrefix(8)
        s.tokens, s.salt, s.prompt_end = [4, 5], "chat", 1
        req = request([4])
        self.assertTrue(s.admit(req, 0))
        req.cache_salt = "other"
        self.assertFalse(s.admit(req, 0))
        self.assertEqual(s.tokens, [])
        s.tokens, s.prompt_end = [4, 5], 1
        req.prompt_token_ids = None
        req.prompt_embeds = object()
        self.assertFalse(s.admit(req, 0))

    def test_history_only_boundary_needs_a_full_replacement_suffix(self):
        p = checkpoint()
        empty = torch.empty(0, 1)
        empty._inkling_history_only = True
        end, min_suffix = p.save_chunk(16, 32, 16, empty, 15)
        self.assertEqual(min_suffix, 14)
        self.assertIsNone(p.parent_output)
        p.live.fill_(2)
        p.save(32, torch.ones(1, 1), 31)

        s = SessionPrefix(8)
        s.tokens = list(range(36))
        s.prompt_end, s.prompt_written_end, s.written_end = 32, 32, 36
        s.owner, s.salt = "r", "chat"
        s.record_chunk("other", end, min_suffix)
        self.assertEqual(s.parent_end, 0)
        s.record_chunk("r", end, min_suffix)
        prefix = list(range(end))
        self.assertEqual(s.match(request(prefix)), 0)
        self.assertEqual(s.match(request(prefix + [99] * 13)), 0)
        self.assertEqual(s.match(request(prefix + [99] * 14, salt="other")), 0)
        self.assertEqual(s.match(request(prefix + [99] * 14)), end)
        p.features.fill_(99)
        self.assertFalse(p.begin(end, end + min_suffix, 99))
        self.assertEqual(p.live.item(), 1)
        self.assertTrue(torch.all(p.features == 99))

    def test_partial_feature_window_and_exact_complete_chunk(self):
        p = checkpoint()
        empty = torch.empty(0, 1)
        empty._inkling_history_only = True
        self.assertIsNone(p.save_chunk(16, 40, 16, empty, 15))
        hidden = torch.tensor([[0.5]])
        self.assertEqual(p.save_chunk(24, 40, 16, hidden, 23), (24, 6))
        p.save(40, hidden, 39)
        p.features.fill_(99)
        self.assertFalse(p.begin(24, 30, 99))
        self.assertTrue(torch.equal(p.features, torch.arange(8)))

        p = checkpoint()
        self.assertEqual(p.save_chunk(16, 17, 16, hidden, 15), (16, 0))
        p.live.fill_(2)
        p.save(17, hidden + 1, 16)
        self.assertTrue(p.begin(15, 16, 15))
        self.assertEqual(p.live.item(), 1)
        self.assertTrue(torch.equal(p.replay_hidden(False), hidden))


if __name__ == "__main__":
    unittest.main()
