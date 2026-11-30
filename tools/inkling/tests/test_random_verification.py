import unittest

import numpy as np
import torch
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler


@unittest.skipUnless(torch.cuda.is_available(), "vLLM reference scoring needs a GPU")
class RandomVerificationTests(unittest.TestCase):
    def test_reported_rows_match_vllm(self):
        sampler = Sampler(logprobs_mode="raw_logprobs")
        logits = torch.tensor([[2., 2., 0., 1.], [1., 2., 3., 4.], [3., 0., 1., 2.]], device="cuda")
        for ids, count in (([1, -1, -1], 0), ([0, 3, -1], 3), ([1, 2, 0], 2), ([1, -1, 2], 2)):
            with self.subTest(ids=ids, count=count):
                sampled = torch.tensor([ids], dtype=torch.int32, device=logits.device)
                all_rows = sampler.gather_logprobs(sampler.compute_logprobs(logits), count,
                                                   sampled.flatten().long().clamp_min_(0))
                tokens, expected = RejectionSampler.parse_output(sampled, logits.shape[1], logprobs_tensors=all_rows)
                sampled._inkling_raw_scores = (logits, count, sampler)
                output, actual = RejectionSampler.parse_output(sampled, logits.shape[1])
                self.assertEqual(output, tokens)
                self.assertEqual(actual.cu_num_generated_tokens, expected.cu_num_generated_tokens)
                np.testing.assert_array_equal(actual.logprob_token_ids, expected.logprob_token_ids)
                np.testing.assert_array_equal(actual.logprobs, expected.logprobs)
                np.testing.assert_array_equal(actual.sampled_token_ranks, expected.sampled_token_ranks)


if __name__ == "__main__":
    unittest.main()
