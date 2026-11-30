package inkling

import (
	"maps"
	"reflect"
	"slices"

	"lfm3-1.7b-mi50/internal/model"
	"lfm3-1.7b-mi50/internal/sample"
)

type replayDraw struct {
	params    sample.Params
	seed      uint64
	minTokens int
	ignoreEOS bool
}

type draftHistory struct {
	steps []draftStep
	draw  *replayDraw
}

// A previous rejection is a width hint for the same sampling rules. Draft
// tables remain usable across sampler changes on matching token histories.
func (h *draftHistory) bind(req *model.Request) bool {
	var next *replayDraw
	if req.Params.Greedy() || req.Seed != nil {
		next = &replayDraw{params: req.Params, minTokens: req.MinTokens, ignoreEOS: req.IgnoreEOS}
		if !req.Params.Greedy() {
			next.seed = *req.Seed
		}
	}
	if !reflect.DeepEqual(h.draw, next) {
		for i := range h.steps {
			h.steps[i].rejected = -1
			h.steps[i].proposal = nil
		}
		if next != nil {
			next.params.LogitBias = maps.Clone(next.params.LogitBias)
			next.params.AllowedTokens = maps.Clone(next.params.AllowedTokens)
		}
		h.draw = next
	}
	return next != nil
}

// A lattice belongs to one exact verified history. Keep at most one draft window
// and discard its suffix when either the sampled tokens or request limits change.
type draftStep struct {
	anchor, limit, rejected  int
	sampled, stops, proposal []int32
	lattice                  *table
}

func stopKey(r *model.Request) []int32 {
	if r.IgnoreEOS && r.MinTokens <= 0 {
		return nil
	}
	ids := make([]int32, 0, len(r.StopTokens))
	for id := range r.StopTokens {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}
func (d *draftStep) matches(anchor int, sampled []int32, limit int, stops []int32) bool {
	return d.anchor == anchor && d.limit == limit && slices.Equal(d.sampled, sampled) && slices.Equal(d.stops, stops)
}
func (d *draftStep) trim(path []int32) []int32 {
	keep := len(path)
	if d.rejected >= 0 && slices.Equal(d.proposal, path) {
		minimum := 1
		if keep >= 4 {
			minimum = 4
		}
		// The verifier emits the correction as its bonus after the last
		// match. Keep the original row group and final 64-key partition.
		partitionStart := (d.anchor + keep) / 64 * 64
		keep = max(minimum, d.rejected, partitionStart-d.anchor)
	}
	d.rejected = -1
	d.proposal = append(d.proposal[:0], path...)
	return path[:keep]
}
