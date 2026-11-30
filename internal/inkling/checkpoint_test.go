package inkling

import (
	"reflect"
	"slices"
	"testing"

	"lfm3-1.7b-mi50/internal/model"
)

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

func TestParentRewindCountsPhysicalWrites(t *testing.T) {
	p := promptBoundary{length: 128, written: 132}
	if !p.canRewind(124) || p.canRewind(123) || p.canRewind(128) {
		t.Fatal("edited prefix must lie in the parent's retained window")
	}
	p.minSuffix = 1
	if p.canRewind(127) {
		t.Fatal("a partial feature window needs the full parent prefix")
	}
}

func TestOneTokenCheckpointReadPreservesContinuation(t *testing.T) {
	live := []int32{5, 6, 7, 8, 9, 10}
	old := session{tokens: slices.Clone(live), prompt: 4, written: 7, promptWritten: 4, salt: "session", winner: 11,
		parent: promptBoundary{length: 2, written: 2, winner: 12}, draft: draftCache{written: 6, shared: 6}}
	current, parent := snapshotBuffers{output: 1}, snapshotBuffers{output: 2}
	e := Engine{p: plan{Context: 32}, cache: old, currentSnapshot: current, parentSnapshot: parent}
	for _, tc := range []struct {
		n      int
		winner int32
	}{{2, 12}, {4, 11}, {2, 12}} {
		req := model.Request{Prompt: live[:tc.n], MaxTokens: 1, Logprobs: -1, Salt: old.salt,
			StopTokens: map[int32]bool{tc.winner: true}}
		var output []int32
		res, err := e.Generate(&req, func(step model.Step) bool {
			output = append(output, step.Token)
			return true
		})
		if err != nil || !slices.Equal(output, []int32{tc.winner}) || !res.Stopped || res.Output != 1 || res.CachedTokens != tc.n {
			t.Fatalf("checkpoint at %d: output %v, result %+v, error %v", tc.n, output, res, err)
		}
		if !reflect.DeepEqual(e.cache, old) || !slices.Equal(live, old.tokens) || e.currentSnapshot != current || e.parentSnapshot != parent {
			t.Fatal("checkpoint read changed the conversation, draft state, banks or caller's prompt")
		}
	}
}
