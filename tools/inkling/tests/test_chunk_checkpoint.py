import unittest
from types import SimpleNamespace

import torch
from inkling.prefix_cache import PromptCheckpoint, SessionPrefix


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
    return SimpleNamespace(request_id="r", prompt_token_ids=ids, cache_salt=salt,
                           sampling_params=SimpleNamespace(prompt_logprobs=None),
                           skip_reading_prefix_cache=False, resumable=False,
                           prompt_embeds=None, has_encoder_inputs=False,
                           lora_request=None, num_preemptions=0)


class ChunkCheckpointTests(unittest.TestCase):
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
