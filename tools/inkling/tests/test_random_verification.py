import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from inkling.sampling import DFlashLogitsProcessors
from inkling.vllm_model import build_verification_metadata
from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import BatchUpdate
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler


@unittest.skipUnless(torch.cuda.is_available(), "vLLM reference scoring needs a GPU")
class RandomVerificationTests(unittest.TestCase):
    def test_block_constraints_match_serial_history(self):
        device = torch.device("cuda")
        config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1))
        params = SamplingParams(min_tokens=3, stop_token_ids=[4], min_p=0.3, logit_bias={1: 2.5})
        history = [1]
        draft = [3, 1, 2]
        prompt = [2, 3]
        update = BatchUpdate(batch_size=1, removed=[], added=[(0, params, prompt, history)], moved=[])
        block = DFlashLogitsProcessors(config, device, False)
        serial = DFlashLogitsProcessors(config, device, False)
        for processor in [*block.all, *serial.all]:
            processor.update_state(update)

        def scalar(value):
            return torch.tensor([value], device=device)

        meta = SamplingMetadata(
            temperature=scalar(0.8), all_greedy=False, all_random=True, top_k=None, top_p=None,
            generators={}, max_num_logprobs=None, no_penalties=False,
            prompt_token_ids=torch.tensor([prompt], device=device),
            frequency_penalties=scalar(0.1), presence_penalties=scalar(0.25),
            repetition_penalties=scalar(1.5), output_token_ids=[history],
            allowed_token_ids_mask=None, bad_words_token_ids={}, logitsprocs=block,
            spec_token_ids=[draft],
        )
        logits = torch.tensor([[0.1, 1.1, -2., 2.9, 3.8]] * 4, device=device)
        spec = build_verification_metadata(torch.tensor([0, *draft], device=device))[-1]
        sampler = Sampler(logprobs_mode="raw_logprobs")
        verifier = RejectionSampler(sampler)
        target = verifier.apply_logits_processors(logits[:-1].clone(), meta, spec)
        target = block.filter_block(target, meta)
        self.assertIs(block.bonus_processors(1), block)
        bonus_meta = replace(meta, logitsprocs=block.bonus_processors(len(draft)))
        bonus = sampler.apply_logits_processors(logits[-1:].clone(), bonus_meta, predict_bonus_token=True)
        actual = torch.cat((target, block.filter_block(bonus, bonus_meta)))

        serial_meta = replace(meta, logitsprocs=serial, spec_token_ids=None)
        for i, row in enumerate(logits.split(1)):
            if i:
                history.append(draft[i - 1])
            for processor in serial.all:
                processor.update_state(None)
            expected = sampler.apply_logits_processors(row.clone(), serial_meta, predict_bonus_token=False)
            expected = sampler.apply_temperature(expected, meta.temperature, True)
            expected = serial.min_p.apply(expected)
            torch.testing.assert_close(actual[i:i + 1], expected, rtol=0, atol=0)
        self.assertTrue(torch.isneginf(actual[:, 2]).all())
        self.assertTrue(torch.isneginf(actual[:2, 4]).all())
        self.assertTrue(torch.isfinite(actual[2:, 4]).all())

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
