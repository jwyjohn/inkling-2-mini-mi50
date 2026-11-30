package inkling

import (
	"slices"
	"testing"

	"lfm3-1.7b-mi50/internal/model"
	"lfm3-1.7b-mi50/internal/sample"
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
