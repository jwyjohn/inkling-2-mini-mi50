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
    def test_abort_during_prefill_requires_completed_rows_and_a_rebuildable_suffix(self):
        ids = list(range(64))
        req = request(ids)
        req.status = SimpleNamespace(name="FINISHED_ABORTED")
        req.num_tokens = len(ids)
        req.all_token_ids = ids
        req.num_computed_tokens = 32
        session = SessionPrefix(8)
        session.admit(req)
        session.confirm_prefill("other", (32, 14), None)
        session.confirm_prefill(req.request_id, (16, 14), None)
        session.finish(req)
        self.assertEqual(session.match(request(ids)), 0)

        session.admit(req)
        session.confirm_prefill(req.request_id, (32, 14), None)
        session.finish(req)
        self.assertEqual(session.match(request(ids[:45])), 0)
        self.assertEqual(session.match(request([99] + ids[1:])), 0)
        self.assertEqual(session.match(request(ids, salt="other")), 0)
        retry = request(ids[:32] + [99] * 14)
        self.assertEqual(session.match(retry), 32)
        self.assertFalse(session.admit(retry, 32))

        p = checkpoint()
        hidden = torch.empty(0, 1)
        hidden._inkling_history_only = True
        self.assertIsNone(p.save_chunk(32, 64, 16, hidden, 31))
        p.live.fill_(7)
        self.assertFalse(p.begin(32, 46, 99))
        self.assertEqual((p.live.item(), p.features_ready_at), (7, 46))
        self.assertEqual((p.reused_prefix, p.pending_draft_prefix), (32, 32))

        session.admit(req)
        req.num_computed_tokens = len(ids)
        session.confirm_prefill(req.request_id, (len(ids), None), None)
        session.finish(req)
        self.assertEqual(session.match(request(ids)), len(ids) - 1)
        self.assertEqual(session.match(request(ids + [99])), len(ids))

    def test_abort_only_retains_confirmed_and_restorable_positions(self):
        ids = list(range(40))
        req = request(ids[:32])
        req.status = SimpleNamespace(name="FINISHED_ABORTED")
        req.all_token_ids = ids
        for rewind, outputs, scheduled, preemptions, retained in (
            (8, 0, 32, 0, 0),    # final prefill scheduled, no output received
            (8, 8, 46, 0, 39),   # seven committed output positions, one pending block
            (8, 8, 48, 0, 32),   # live frontier too far ahead of acknowledged KV
            (0, 8, 40, 0, 32),   # target-only convolution state has no rewind
            (8, 8, 40, 1, 0),    # outputs may predate the latest admission
        ):
            with self.subTest(rewind=rewind, outputs=outputs, scheduled=scheduled,
                              preemptions=preemptions):
                session = SessionPrefix(rewind)
                session.admit(req)
                req.num_preemptions = preemptions
                req.num_computed_tokens = scheduled
                req.num_tokens = req.num_prompt_tokens + outputs
                session.record_write(scheduled)
                session.finish(req)
                self.assertEqual(session.tokens, ids[:retained])
                self.assertEqual(session.match(request(ids + [99])), retained)
                self.assertEqual(session.match(request(ids + [99], salt="different")), 0)
                self.assertEqual(session.aborted_prompt_end, 32 if retained else None)

        p = checkpoint()
        p.save(32, torch.ones(1, 1), 31)
        p.begin(39, 42, 99, draft_prefix_limit=32)
        self.assertEqual((p.reused_prefix, p.pending_draft_prefix), (39, 32))

    def test_edit_restores_parent_bank_and_its_write_frontier(self):
        s = SessionPrefix(8)
        s.salt, s.tokens = "chat", list(range(43))
        s.parent_end, s.parent_written_end = 16, 19
        s.prompt_end, s.prompt_written_end, s.written_end = 40, 40, 45
        self.assertEqual(s.match(request(s.tokens[:10] + [99] * 16)), 0)
        edit = request(s.tokens[:11] + [99] * 16)
        s.parent_min_suffix = 1
        self.assertEqual(s.match(edit), 0)
        s.parent_min_suffix = 0
        self.assertEqual(s.match(request(edit.prompt_token_ids, salt="different")), 0)
        hit = s.match(edit)
        self.assertEqual(hit, 11)
        self.assertTrue(s.can_rewind_parent(hit))
        self.assertFalse(s.admit(edit, hit))
        self.assertEqual((s.written_end, s.parent_end), (19, 0))

        p = checkpoint()
        hidden = torch.ones(1, 1)
        p.save(16, hidden, 15)
        p.begin(16, 40, 39)
        p.live.fill_(2)
        p.features.fill_(99)
        p.save(40, hidden + 1, 39)
        self.assertFalse(p.begin(hit, 27, 99, rewind_parent=True))
        self.assertEqual(p.live.item(), 1)
        self.assertEqual(p.features.tolist(), list(range(8)))
        self.assertEqual((p.length, p.parent_length, p.pending_draft_prefix), (0, 0, hit))
        self.assertIsNone(p.draft_history)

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

    def test_compact_replay_matches_every_target_token_before_advancing(self):
        def recorded(start, second_width=7):
            history = PromptDraftHistory(start)
            for offset, sampled, path in (
                (0, [1], [2, 99, 99, 99, 99, 99, 99]),
                (2, [2, 3], [4, 5, 99, 99, 99, 99, 99][:second_width]),
                (5, [4, 5, 6], [7]),
                (7, [7, 8], [9]),
            ):
                step = history.step(start + offset, sampled, 7, {19}, 2048, greedy=True, compact=True)
                step.trim_rejected_tail(path)
            history.cursor = 0
            return history

        history = recorded(16)
        self.assertEqual(history.replay(16, [1], 7, {19}), [2, 3, 4, 5])
        self.assertIsNone(history.replay(21, [2, 3, 4, 42, 6], 7, {19}))
        history.cursor = 0
        self.assertIsNone(history.replay(16, [1], 7, {20}))
        self.assertEqual(history.replay(16, [1], 7, {19}), [2, 3, 4, 5])
        self.assertEqual(history.replay(21, [2, 3, 4, 5, 6], 7, {19}), [7])
        self.assertIsNone(history.replay(23, [7, 8], 7, {19}))
        self.assertEqual(history.cursor, 3)
        self.assertEqual(recorded(16, 3).replay(16, [1], 7, {19}), [2, 99, 99, 99])
        self.assertEqual(recorded(58).replay(58, [1], 7, {19}), [2, 99, 99, 99, 99, 99])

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
