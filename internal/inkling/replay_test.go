package inkling

import (
	"testing"

	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/sample"
)

func TestReplayCorrectionIsReturnedByBonus(t *testing.T) {
	path := []int32{3, 5, 7, 9, 11, 13, 15}
	for _, tc := range []struct{ anchor, full, rejected, want int }{
		{8192, 7, 5, 5}, {8192, 7, 0, 4}, {8192 + 58, 7, 1, 6},
		{8192 + 57, 7, 1, 7}, {8192, 3, 0, 1}, {8192, 3, 2, 2},
	} {
		d := draftStep{anchor: tc.anchor, rejected: tc.rejected, proposal: append([]int32(nil), path[:tc.full]...)}
		if got := len(d.trim(path[:tc.full])); got != tc.want {
			t.Fatalf("anchor %d width %d rejection %d: got %d, want %d", tc.anchor, tc.full, tc.rejected, got, tc.want)
		}
	}
}

func TestReplayDrawChangeInvalidatesOnlyRejectionHints(t *testing.T) {
	seed := uint64(7)
	req := model.Request{Params: sample.Params{Temperature: 1, TopP: 0.9, LogitBias: map[int32]float32{3: 0.25}}, Seed: &seed}
	h := draftHistory{steps: []draftStep{{lattice: &table{}}}}
	if !h.bind(&req) {
		t.Fatal("seeded draw must record hints")
	}
	h.steps[0].proposal, h.steps[0].rejected = []int32{3, 4}, 1
	req.Logprobs = 3
	if !h.bind(&req) || h.steps[0].rejected != 1 {
		t.Fatal("logprob output changed the draw")
	}
	req.StopTokens = map[int32]bool{80: true}
	if !h.bind(&req) || h.steps[0].rejected != -1 || h.steps[0].proposal != nil || h.steps[0].lattice == nil {
		t.Fatal("changed stops must clear rejection hints and preserve the candidate table")
	}
	h.steps[0].proposal, h.steps[0].rejected = []int32{3, 4}, 1
	req.Params.LogitBias[3] = 0.5
	if !h.bind(&req) || h.steps[0].rejected != -1 || h.steps[0].proposal != nil || h.steps[0].lattice == nil {
		t.Fatal("changed bias must clear rejection hints and preserve the candidate table")
	}
	h.steps[0].rejected = 1
	seed++
	if !h.bind(&req) || h.steps[0].rejected != -1 {
		t.Fatal("changed seed kept rejection hints")
	}
	req.Seed = nil
	if h.bind(&req) {
		t.Fatal("unseeded random draws used rejection hints")
	}
	req.Params.Temperature = 0
	if !h.bind(&req) {
		t.Fatal("greedy draws require no seed")
	}
}
