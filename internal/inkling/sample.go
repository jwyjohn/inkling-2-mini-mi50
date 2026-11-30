package inkling

import (
	"math"
	"math/rand/v2"

	"lfm3-1.7b-mi50/internal/model"
	"lfm3-1.7b-mi50/internal/sample"
)

type targetSampler struct {
	req     *model.Request
	rng     *rand.Rand
	history *sample.State
	adjust  bool
	scratch []float32
}

func newTargetSampler(req *model.Request) targetSampler {
	seed := rand.Uint64()
	if req.Seed != nil {
		seed = *req.Seed
	}
	s := targetSampler{req: req, rng: rand.New(rand.NewPCG(seed, 42))}
	p := &req.Params
	if (p.RepetitionPenalty != 0 && p.RepetitionPenalty != 1) || p.PresencePenalty != 0 || p.FrequencyPenalty != 0 {
		s.history = sample.NewState(vocab, req.Prompt)
	}
	s.adjust = s.history != nil || len(p.LogitBias) != 0 || len(p.AllowedTokens) != 0
	if req.Logprobs >= 0 && (s.adjust || req.MinTokens > 0) {
		s.scratch = make([]float32, vocab)
	}
	return s
}

// A verified block can use device winners only if every row in it is ordinary
// greedy. After a masked correction the device can return -1 for later rows.
func (s *targetSampler) deviceGreedy(produced int) bool {
	return s.req.Params.Greedy() && !s.adjust && produced >= s.req.MinTokens
}

func (s *targetSampler) draw(raw []float32, produced int) int32 {
	lg := raw
	if s.adjust || produced < s.req.MinTokens {
		// Each host staging row is consumed once. Preserve it when the API
		// also needs the original target distribution for output logprobs.
		if s.scratch != nil {
			lg = s.scratch[:len(raw)]
			copy(lg, raw)
		}
		if produced < s.req.MinTokens {
			for id := range s.req.StopTokens {
				if id >= 0 && int(id) < len(lg) {
					lg[id] = float32(math.Inf(-1))
				}
			}
		}
		if s.adjust {
			sample.Penalize(lg, &s.req.Params, s.history)
		}
	}
	return sample.Draw(lg, &s.req.Params, s.rng)
}
