import unittest
from types import SimpleNamespace

import torch
from inkling.runtime import VOCAB
from inkling.vllm_model import discard_prompt_sample
from vllm.v1.sample.ops.topk_topp_sampler import random_sample


class DiscardedPrefillTests(unittest.TestCase):
    def test_discard_preserves_native_random_stream(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        probs = torch.full((1, VOCAB), 1 / VOCAB, device=device)
        default = (torch.cuda.default_generators[torch.cuda.current_device()]
                   if device.type == "cuda" else torch.default_generator)
        original = default.get_state()
        self.addCleanup(default.set_state, original)
        for seeded in (False, True):
            gen = torch.Generator(device=device) if seeded else default
            generators = {0: gen} if seeded else {}
            metadata = SimpleNamespace(all_random=True, generators=generators)
            for fp64 in (False, True):
                with self.subTest(seeded=seeded, fp64=fp64):
                    gen.manual_seed(42)
                    initial_default = default.get_state()
                    random_sample(probs.clone(), generators, fp64)
                    expected = gen.get_state()
                    expected_default = default.get_state()
                    default.set_state(initial_default)
                    gen.manual_seed(42)
                    sampler = SimpleNamespace(topk_topp_sampler=SimpleNamespace(use_fp64_gumbel=fp64))
                    output = discard_prompt_sample(probs[:, :0], metadata, sampler)
                    self.assertTrue(torch.equal(expected, gen.get_state()))
                    self.assertTrue(torch.equal(expected_default, default.get_state()))
                    self.assertEqual(tuple(output.sampled_token_ids.shape), (1, 0))
                    self.assertIsNone(output.logprobs_tensors)


if __name__ == "__main__":
    unittest.main()
