package inkling

import (
	"slices"
	"testing"

	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/sample"
)

func TestVerifiedRowsFollowCommittedHistory(t *testing.T) {
	for _, logprobs := range []int{-1, 3} {
		req := model.Request{
			Prompt: []int32{0}, MinTokens: 2, StopTokens: map[int32]bool{3: true}, Logprobs: logprobs,
			Params: sample.Params{RepetitionPenalty: 2, FrequencyPenalty: 0.5, PresencePenalty: 0.5, LogitBias: map[int32]float32{1: 0.25}},
		}
		s := newTargetSampler(&req)
		rows := [][]float32{{6, 3.1, 3.25, 20}, {6, 8, 3.25, 20}, {6, 8, 3.25, 20}}
		for i, want := range []int32{1, 2, 3} {
			raw := slices.Clone(rows[i])
			if s.deviceGreedy(i) || s.draw(raw, i) != want {
				t.Fatalf("logprobs=%d row=%d: expected adjusted token %d", logprobs, i, want)
			}
			if logprobs >= 0 && !slices.Equal(raw, rows[i]) {
				t.Fatal("modified target logits used for output logprobs")
			}
			s.history.Observe(want)
		}
	}
}

func TestMinimumLengthWithinVerifiedBlock(t *testing.T) {
	req := model.Request{MinTokens: 1, StopTokens: map[int32]bool{1: true}, Logprobs: -1}
	s := newTargetSampler(&req)
	if s.deviceGreedy(0) || !s.deviceGreedy(1) {
		t.Fatal("minimum length must switch the next block back to device winners")
	}
	// The verifier can return -1 in this block after its raw greedy token
	// disagrees with a masked proposal. Both tokens come from the raw rows.
	if s.draw([]float32{1, 9}, 0) != 0 || s.draw([]float32{1, 9}, 1) != 1 {
		t.Fatal("minimum length was applied to the whole block")
	}
}

func TestScoredBlockStopsAtCommittedRow(t *testing.T) {
	// A minimum length masks the raw winner on the first two rows. The
	// third row either rejects the draft or accepts EOS before the bonus.
	raw := make([]float32, 4*vocab)
	for i, vals := range [][]float32{{6, 3.1, 3.25, 20}, {6, 8, 3.25, 20}, {6, 8, 3.25, 20}} {
		copy(raw[i*vocab:], vals)
	}
	for _, third := range []int32{2, 3} {
		req := model.Request{Prompt: []int32{0}, MinTokens: 2, StopTokens: map[int32]bool{3: true}, Logprobs: 3,
			Params: sample.Params{RepetitionPenalty: 2, FrequencyPenalty: .5, PresencePenalty: .5, LogitBias: map[int32]float32{1: .25}}}
		s := newTargetSampler(&req)
		got := s.scoredBlock(raw, []int32{3, -1, -1, -1}, []int32{1, 2, third}, 0, false)
		if len(got) != 3 {
			t.Fatalf("expected three committed rows, got %d", len(got))
		}
		for i, id := range []int32{1, 2, 3} {
			lp, top := sample.LogSoftmaxTop(raw[i*vocab:(i+1)*vocab], id, 3)
			if got[i].Token != id || got[i].LogProb != lp || !slices.Equal(got[i].Top, top) || s.history.Counts[id] != 1 {
				t.Fatalf("row %d did not preserve the original scores or committed history", i)
			}
		}
	}
}
