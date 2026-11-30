package inkling

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"time"
	"unsafe"

	"lfm3-1.7b-mi50/internal/model"
	"lfm3-1.7b-mi50/internal/sample"
)

type promptBoundary struct {
	length, written int
	winner          int32
	history         []draftStep
}

type session struct {
	parent                         promptBoundary
	draft                          draftCache
	tokens                         []int32
	salt                           string
	prompt, written, promptWritten int
	history                        []draftStep
	winner                         int32
}

func (e *Engine) ResetCache() { e.cache = session{} }
func (e *Engine) snapshot(n int, bank snapshotBuffers, restore bool) {
	slot := e.p.Slots["live"]
	for _, part := range []struct{ src, dst, size uint64 }{
		{e.slots["live"], bank.state, e.p.Buffers[slot[0]].Size - slot[1]},
		{e.slots["features"], bank.features, uint64(min(n, featureRows) * 4 * hidden * 2)},
	} {
		src, dst := part.src, part.dst
		if restore {
			src, dst = dst, src
		}
		e.copy(src, dst, part.size)
	}
}

func (e *Engine) Generate(req *model.Request, emit func(model.Step) bool) (*model.Result, error) {
	n := len(req.Prompt)
	if n == 0 || req.MaxTokens < 1 || n+req.MaxTokens > e.p.Context {
		return nil, fmt.Errorf("invalid prompt or generation length")
	}
	for _, id := range req.Prompt {
		if id < 0 || int(id) >= vocab {
			return nil, fmt.Errorf("invalid token %d", id)
		}
	}
	res := &model.Result{PromptTokens: n}
	speculative := req.Params.RepetitionPenalty == 1 && req.Params.FrequencyPenalty == 0 && req.Params.PresencePenalty == 0 && len(req.Params.LogitBias) == 0 && len(req.Params.AllowedTokens) == 0 && req.MinTokens == 0
	directGreedy := speculative && req.Params.Greedy()
	e.scores = !directGreedy || req.Logprobs >= 0
	old := e.cache
	e.ResetCache() // A cancelled or failed generation may overwrite the physical rings.
	start := time.Now()
	common := 0
	if old.salt == req.Salt {
		for common < min(n, len(old.tokens)) && old.tokens[common] == req.Prompt[common] {
			common++
		}
	}
	parent := old.parent
	var steps []draftStep
	hit, inherited := 0, 0
	winner := old.winner
	replay := common == n && n == old.prompt
	parentReplay := common == n && n == parent.length
	limit := min(common, n-1)
	switch {
	case replay:
		steps = old.history
		hit, inherited = n, old.promptWritten
		e.snapshot(n, e.currentSnapshot, true)
	case parentReplay:
		steps = parent.history
		hit, inherited = n, parent.written
		e.currentSnapshot, e.parentSnapshot = e.parentSnapshot, e.currentSnapshot
		e.snapshot(n, e.currentSnapshot, true)
		winner = parent.winner
		parent = promptBoundary{}
		replay = true
	case limit > old.prompt && (common == len(old.tokens) || limit >= old.written-8):
		hit, inherited = limit, old.written
	case old.prompt > 0 && limit >= max(1, old.promptWritten-8):
		hit = min(old.prompt, limit)
		inherited = old.promptWritten
		if parent.length > 0 && hit == parent.length {
			inherited = parent.written
			e.snapshot(parent.length, e.parentSnapshot, true)
		} else {
			e.snapshot(old.prompt, e.currentSnapshot, true)
		}
	case parent.length > 0 && limit >= parent.length:
		hit, inherited = parent.length, parent.written
		e.snapshot(parent.length, e.parentSnapshot, true)
	}
	if !replay && old.prompt > 0 && hit >= old.prompt {
		// The new child will be saved into the other bank. Global KV up to
		// the parent remains valid while the child appends beyond that prefix.
		e.currentSnapshot, e.parentSnapshot = e.parentSnapshot, e.currentSnapshot
		parent = promptBoundary{length: old.prompt, written: old.promptWritten, winner: old.winner, history: old.history}
	} else if hit < parent.length {
		parent = promptBoundary{}
	}
	res.CachedTokens = hit
	tokens := slices.Clone(req.Prompt)
	rngSeed := rand.Uint64()
	if req.Seed != nil {
		rngSeed = *req.Seed
	}
	rng := rand.New(rand.NewPCG(rngSeed, 42))
	var state *sample.State
	if !speculative {
		state = sample.NewState(vocab, req.Prompt)
	}
	resultStep := func(id int32, row int) model.Step {
		step := model.Step{Token: id}
		if !e.scores {
			return step
		}
		raw := unsafe.Slice((*float32)(unsafe.Add(e.stage.Ptr(), row*vocab*4)), vocab)
		if !speculative {
			v := slices.Clone(raw)
			if res.Output < req.MinTokens {
				for stop := range req.StopTokens {
					if stop >= 0 && int(stop) < vocab {
						v[stop] = float32(math.Inf(-1))
					}
				}
			}
			sample.Penalize(v, &req.Params, state)
			step.Token = sample.Draw(v, &req.Params, rng)
		} else if !directGreedy {
			step.Token = sample.Draw(raw, &req.Params, rng)
		}
		if req.Logprobs >= 0 {
			step.LogProb, step.Top = sample.LogSoftmaxTop(raw, step.Token, req.Logprobs)
		}
		return step
	}
	if !replay {
		for at := hit; at < n; {
			end := min(at+e.p.Chunk, n)
			var promptOutput uint64
			if end == n {
				promptOutput = e.currentSnapshot.output
			}
			program := "main"
			switch {
			case end-at == 1:
				// A single-row prompt still needs its full distribution for a
				// later replay with new sampling parameters.
				program = "decode"
			case end-at <= 8:
				program = "verify"
			}
			var err error
			// The tail after the last target KV write contains two four-tap
			// convolutions and a draft feature capture. Their effect must have
			// aged out before the first DFlash proposal consumes the ring.
			historyOnly := n-end >= featureRows+6
			winner, err = e.target(program, tokens[at:end], at, historyOnly, promptOutput)
			if err != nil {
				return nil, err
			}
			at = end
		}
		e.snapshot(n, e.currentSnapshot, false)
	}
	if e.scores && replay {
		e.copy(e.currentSnapshot.output+hidden*4, e.stage.VA, vocab*4)
		if err := e.wait(); err != nil {
			return nil, err
		}
	}
	step := resultStep(winner, 0)
	res.PrefillTime = time.Since(start)
	decodeStart := time.Now()
	deliver := func(x model.Step) bool {
		res.Output++
		tokens = append(tokens, x.Token)
		if state != nil {
			state.Observe(x.Token)
		}
		if !emit(x) {
			return false
		}
		if !req.IgnoreEOS && res.Output > req.MinTokens && req.StopTokens[x.Token] {
			res.Stopped = true
			res.StopToken = x.Token
			return false
		}
		return res.Output < req.MaxTokens
	}
	promptWritten := max(n, inherited)
	written := promptWritten

	stops := stopKey(req)
	var memo *draftStep
	prevAnchor := n - 1
	draft := old.draft
	// Every intervening target turn constrains the same physical draft KV,
	// including turns which never invoke the proposer.
	draft.shared = min(draft.shared, hit)
	needFirstContext := true
	prepareContext := func(anchor int) {
		first := max(0, anchor-draftWindow)
		if !needFirstContext {
			e.projectContext(max(first, draft.written), anchor)
			draft.written, draft.shared = anchor, anchor
			return
		}
		at := first
		liveStart := max(at, draft.written-draftWindow)
		savedStart := max(at, draft.savedStart)
		savedEnd := min(anchor, draft.shared, liveStart, draft.savedEnd)
		if savedStart < savedEnd {
			e.projectContext(at, savedStart)
			e.copyDraftRows(draft.savedStart, savedStart, savedEnd, true)
			at = savedEnd
		}
		liveEnd := min(anchor, draft.shared)
		if liveStart < liveEnd {
			e.projectContext(at, liveStart)
			at = liveEnd
		}
		e.projectContext(at, anchor)
		res.DraftWindowRows = anchor - first
		res.DraftWindowReused = max(0, savedEnd-savedStart) + max(0, liveEnd-liveStart)
		draft.savedStart, draft.savedEnd = 0, 0
		if anchor >= draftWindow {
			draft.savedStart, draft.savedEnd = first, first+savedDraftRows
			e.copyDraftRows(first, first, draft.savedEnd, false)
		}
		draft.written, draft.shared = anchor, anchor
		needFirstContext = false
	}
	var lattice table
	depth := newPolicy(n, directGreedy)
	acceptedLast := 0
	round := 0
	latticeStart, available := -8, 0
	prevAccepted := false
	for more := deliver(step); more; {
		anchor := len(tokens) - 1
		limit := min(7, req.MaxTokens-res.Output-1)
		var proposed []int32
		if speculative && limit > 0 {
			if round > 0 {
				depth.observe(acceptedLast, tokens[anchor])
			}
			memo = nil
			if anchor-n < 2048 {
				sampled := tokens[prevAnchor+1:]
				if round < len(steps) && !steps[round].matches(anchor, sampled, limit, stops) {
					steps = steps[:round]
				}
				if round == len(steps) {
					steps = append(steps, draftStep{anchor: anchor, limit: limit, sampled: slices.Clone(sampled), stops: stops, rejected: -1})
				}
				memo = &steps[round]
			}
			prevAnchor = anchor
			path, confidence := continuation(tokens, limit)
			suffix := len(path) >= 2 && (round > 0 || tokens[anchor] != 200001)
			off := 0
			fresh := false
			if !suffix {
				off = anchor - latticeStart
				rank := -1
				if prevAccepted && off > 0 && off < available {
					for i, v := range lattice[off-1] {
						if int32(v>>4&0x3ffff) == tokens[anchor] {
							rank = i
							break
						}
					}
				}
				if rank >= 0 {
					path, confidence = lattice.path(off, rank, min(limit, available-off))
					if depth.refresh(confidence, off) {
						rank = -1
					}
				}
				if rank < 0 {
					if memo != nil && memo.lattice != nil {
						lattice = *memo.lattice
						res.DraftLatticeHits++
					} else {
						// Only the proposer reads draft KV. A later miss
						// installs its window from verified target features.
						prepareContext(anchor)
						var err error
						lattice, err = e.lattice(anchor, tokens[anchor], limit)
						if err != nil {
							return nil, err
						}
						res.DraftLatticeBuilds++
						if memo != nil {
							saved := lattice
							memo.lattice = &saved
						}
					}
					latticeStart, available, off = anchor, limit, 0
					path, confidence = lattice.path(0, 0, limit)
					fresh = round > 0
				}
			}
			for i, id := range path {
				if !req.IgnoreEOS && req.StopTokens[id] {
					path, confidence = path[:i], confidence[:i]
					break
				}
			}
			proposed = depth.choose(path, confidence, suffix, off, fresh)
			if memo != nil && directGreedy {
				proposed = memo.trim(proposed)
			}
			acceptedLast = 0
			round++
		}
		if len(proposed) == 0 {
			prog := "greedy"
			if e.scores {
				prog = "decode"
			}
			id, err := e.target(prog, tokens[anchor:], anchor, false, 0)
			if err != nil {
				return nil, err
			}
			written = max(written, anchor+1)
			more = deliver(resultStep(id, 0))
			prevAccepted = len(depth.previous) == 0
			continue
		}
		block := append([]int32{tokens[anchor]}, proposed...)
		if _, err := e.target("block_verify", block, anchor, false, 0); err != nil {
			return nil, err
		}
		written = max(written, anchor+len(block))
		res.Rounds++
		res.Verified += len(proposed)
		winners := e.winner.Ptr()
		if e.scores {
			winners = unsafe.Add(e.stage.Ptr(), len(block)*vocab*4)
		}
		verified := unsafe.Slice((*int32)(winners), len(block))
		prevAccepted = true
		for i, id := range verified {
			// A stochastic draw can match beyond the device's greedy rejection.
			// Sample only the next row conditioned on the committed prefix.
			step := resultStep(id, i)
			if i < len(proposed) {
				if step.Token == proposed[i] {
					res.Accepted++
					acceptedLast++
				} else {
					prevAccepted = false
					if memo != nil && directGreedy {
						memo.rejected = i
					}
				}
			}
			more = deliver(step)
			if !more || !prevAccepted {
				break
			}
		}
	}
	if err := e.wait(); err != nil {
		return nil, err
	}
	res.DecodeTime = time.Since(decodeStart)
	e.cache = session{parent: parent, tokens: slices.Clone(tokens[:len(tokens)-1]), prompt: n, salt: req.Salt, written: written, winner: winner, promptWritten: promptWritten, draft: draft, history: steps}
	return res, nil
}

// A lattice belongs to one exact verified history. Keep at most one draft window
// and discard its suffix when either the sampled tokens or request limits change.
type draftStep struct {
	anchor, limit, rejected  int
	sampled, stops, proposal []int32
	lattice                  *table
}

func stopKey(r *model.Request) []int32 {
	if r.IgnoreEOS {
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
		keep = max(minimum, d.rejected+1)
		if (d.anchor+keep)/64 != (d.anchor+len(path))/64 {
			keep = len(path)
		}
	}
	d.rejected = -1
	d.proposal = slices.Clone(path)
	return path[:keep]
}
