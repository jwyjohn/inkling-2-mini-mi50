package inkling

import "testing"

func TestGreedyDepthChargesForLostBonus(t *testing.T) {
	p := newPolicy(8192, true)
	likely := []float64{1, 1, 1, 1, 1, 1, 1}
	// The first four proposals are certain. A target correction at the
	// fifth is already returned as the four-proposal block's bonus.
	earlyCorrection := []float64{1, 1, 1, 1, 0.02, 0.01, 0.005}
	for _, tc := range []struct {
		anchor   int
		survival []float64
		want     int
	}{
		{8192, likely, 7},
		{8192, earlyCorrection, 4},
		{8192 + 58, earlyCorrection, 6}, // both end in the next 64-key partition
		{8192 + 57, earlyCorrection, 7},
		{8192, earlyCorrection[:3], 3},
	} {
		if got := p.greedyDepth(tc.anchor, tc.survival); got != tc.want {
			t.Errorf("anchor %d with survival %v: got %d, want %d", tc.anchor, tc.survival, got, tc.want)
		}
	}
}
