package inkling

import "testing"

func TestChunkCheckpointNeedsCompleteFeatures(t *testing.T) {
	const end = 24576
	tail := featureRows + 6
	p := promptBoundary{length: end, written: end, minSuffix: tail}
	if p.canResume(end-1, end+tail) || p.canResume(end, end+tail-1) || p.canResume(end, end) {
		t.Fatal("accepted a divergent prefix or an incomplete suffix")
	}
	if !p.canResume(end, end+tail) || p.savedFeatureRows() != 0 {
		t.Fatal("a full replacement window can resume from KV and convolution state")
	}
	p.minSuffix = tail - 32
	if !p.canResume(end, end+p.minSuffix) || p.savedFeatureRows() != featureRows {
		t.Fatal("a partially overwritten feature ring must be saved")
	}
	p.minSuffix = 0
	if !p.canResume(end, end) || p.savedFeatureRows() != featureRows || (promptBoundary{}).canResume(0, 1) {
		t.Fatal("only a populated complete checkpoint can replay the boundary")
	}
}
