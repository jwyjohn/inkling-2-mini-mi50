package inkling

import (
	"math"
	"math/rand/v2"
	"sync"

	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/sample"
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

// selectToken updates penalty history in sampling order. Reporting logprobs
// only reads the original row and can run concurrently with later selections.
func (s *targetSampler) selectToken(raw []float32, winner int32, produced int, direct bool) int32 {
	if !direct {
		if s.adjust || produced < s.req.MinTokens {
			winner = s.draw(raw, produced)
		} else {
			winner = sample.DrawWithWinner(raw, &s.req.Params, s.rng, winner)
		}
	}
	if s.history != nil {
		s.history.Observe(winner)
	}
	return winner
}

func (s *targetSampler) stops(id int32, produced int) bool {
	return !s.req.IgnoreEOS && produced > s.req.MinTokens && s.req.StopTokens[id]
}

func (s *targetSampler) scoredBlock(raw []float32, winners, proposed []int32, produced int, direct bool) []model.Step {
	steps := make([]model.Step, len(winners))
	var workers sync.WaitGroup
	for i, winner := range winners {
		row := raw[i*vocab : (i+1)*vocab]
		step := &steps[i]
		step.Token = s.selectToken(row, winner, produced+i, direct)
		score := func() {
			step.LogProb, step.Top = sample.LogSoftmaxTop(row, step.Token, s.req.Logprobs)
		}
		// The caller caps the block at the remaining token budget. Only rows
		// through a correction, stop or bonus belong to the response.
		if i == len(proposed) || step.Token != proposed[i] || s.stops(step.Token, produced+i+1) {
			steps = steps[:i+1]
			score()
			break
		}
		workers.Go(score)
	}
	workers.Wait() // the next GPU submission can now reuse the staging rows
	return steps
}
