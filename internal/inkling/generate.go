package inkling

import (
	"fmt"
	"slices"
	"time"
	"unsafe"

	"lfm3-1.7b-mi50/internal/model"
	"lfm3-1.7b-mi50/internal/sample"
)

const rewindRows = featureRows - draftWindow

type promptBoundary struct {
	length, written int
	minSuffix       int // rows needed after a KV-only chunk to rebuild the final features
	winner          int32
	history         draftHistory
}

func (p promptBoundary) canResume(common, length int) bool {
	return p.length > 0 && common >= p.length && length-p.length >= p.minSuffix
}

func (p promptBoundary) canRewind(at int) bool {
	return p.minSuffix == 0 && at >= max(1, p.written-rewindRows) && at < p.length
}

func (p promptBoundary) savedFeatureRows() int {
	// An eligible suffix of this length overwrites every feature ring slot.
	if p.minSuffix >= featureRows {
		return 0
	}
	return min(p.length, featureRows)
}

type session struct {
	parent                         promptBoundary
	draft                          draftCache
	tokens                         []int32
	salt                           string
	prompt, written, promptWritten int
	history                        draftHistory
	winner                         int32
}

func (e *Engine) ResetCache() { e.cache = session{} }
func (e *Engine) snapshot(rows int, bank snapshotBuffers, restore bool) {
	slot := e.p.Slots["live"]
	for _, part := range []struct{ src, dst, size uint64 }{
		{e.slots["live"], bank.state, e.p.Buffers[slot[0]].Size - slot[1]},
		{e.slots["features"], bank.features, uint64(min(rows, featureRows) * 4 * hidden * 2)},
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
	old := e.cache
	start := time.Now()
	common := 0
	if old.salt == req.Salt {
		for common < min(n, len(old.tokens)) && old.tokens[common] == req.Prompt[common] {
			common++
		}
	}
	parent := old.parent
	var history draftHistory
	hit, inherited := 0, 0
	winner := old.winner
	replay := common == n && n == old.prompt
	parentHit := parent.canResume(common, n)
	parentReplay := !replay && parentHit && n == parent.length
	readOnly := req.MaxTokens == 1 && (replay || parentReplay)
	if !readOnly {
		e.ResetCache() // A failed generation may overwrite the physical rings.
	}
	limit := min(common, n-1)
	switch {
	case replay:
		history = old.history
		hit, inherited = n, old.promptWritten
	case parentReplay:
		history = parent.history
		hit, inherited = n, parent.written
		winner = parent.winner
		parent = promptBoundary{}
		replay = true
	case limit > old.prompt && (common == len(old.tokens) || limit >= old.written-rewindRows):
		hit, inherited = limit, old.written
	case old.prompt > 0 && limit >= max(1, old.promptWritten-rewindRows):
		hit = min(old.prompt, limit)
		inherited = old.promptWritten
		if parentHit && hit == parent.length {
			inherited = parent.written
			e.snapshot(parent.savedFeatureRows(), e.parentSnapshot, true)
		} else {
			e.snapshot(old.prompt, e.currentSnapshot, true)
		}
	case parentHit || parent.canRewind(limit):
		hit, inherited = min(parent.length, limit), parent.written
		e.snapshot(parent.savedFeatureRows(), e.parentSnapshot, true)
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
	// Borrow the prompt until a second output needs its predecessor. The
	// capped capacity prevents append from writing into the caller's slice.
	tokens := req.Prompt[:n:n]
	sampler := newTargetSampler(req)
	directGreedy := sampler.deviceGreedy(0)
	e.scores = !directGreedy || req.Logprobs >= 0
	resultStep := func(id int32, row int) model.Step {
		step := model.Step{Token: id}
		if !e.scores {
			return step
		}
		raw := unsafe.Slice((*float32)(unsafe.Add(e.stage.Ptr(), row*vocab*4)), vocab)
		step.Token = sampler.selectToken(raw, id, res.Output, directGreedy)
		if req.Logprobs >= 0 {
			step.LogProb, step.Top = sample.LogSoftmaxTop(raw, step.Token, req.Logprobs)
		}
		return step
	}
	if !replay {
		featuresReadyAt := 0
		for at := hit; at < n; {
			end := min(at+e.p.Chunk, n)
			var err error
			// The tail after the last target KV write contains two four-tap
			// convolutions and a draft feature capture. Their effect must have
			// aged out before the first DFlash proposal consumes the ring.
			historyOnly := n-end >= featureRows+6
			if historyOnly {
				featuresReadyAt = end + featureRows + 6
			}
			// An empty parent bank can hold the boundary before the final
			// chunk. Keep the cold request's chunk sizes and instruction counts.
			saveChunk := parent.length == 0 && end < n && n-end <= e.p.Chunk
			var promptOutput uint64
			switch {
			case end == n:
				promptOutput = e.currentSnapshot.output
			case saveChunk && end >= featuresReadyAt:
				promptOutput = e.parentSnapshot.output
			}
			winner, err = e.target("main", tokens[at:end], at, historyOnly, promptOutput)
			if err != nil {
				return nil, err
			}
			if saveChunk {
				parent = promptBoundary{length: end, written: max(inherited, end), minSuffix: max(0, featuresReadyAt-end), winner: winner}
				e.snapshot(parent.savedFeatureRows(), e.parentSnapshot, false)
			}
			at = end
		}
		e.snapshot(n, e.currentSnapshot, false)
	} else {
		bank := e.currentSnapshot
		if parentReplay {
			bank = e.parentSnapshot
		}
		if !readOnly {
			if parentReplay {
				e.currentSnapshot, e.parentSnapshot = e.parentSnapshot, e.currentSnapshot
			}
			e.snapshot(n, bank, true)
		}
		if e.scores {
			e.copy(bank.output+hidden*4, e.stage.VA, vocab*4)
			if err := e.wait(); err != nil {
				return nil, err
			}
		}
	}
	step := resultStep(winner, 0)
	res.PrefillTime = time.Since(start)
	decodeStart := time.Now()
	deliver := func(x model.Step) bool {
		res.Output++
		if !emit(x) {
			return false
		}
		if sampler.stops(x.Token, res.Output) {
			res.Stopped = true
			res.StopToken = x.Token
			return false
		}
		if res.Output == req.MaxTokens {
			return false
		}
		tokens = append(tokens, x.Token)
		return true
	}
	more := deliver(step)
	if readOnly {
		// Sampling saved logits writes no target or draft KV. Leave the
		// live continuation, both checkpoints and their histories intact.
		res.DecodeTime = time.Since(decodeStart)
		return res, nil
	}
	promptWritten := max(n, inherited)
	written := promptWritten

	trackRejection := req.MaxTokens > 2 && len(req.Params.AllowedTokens) == 0 && history.bind(req)
	steps := history.steps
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
	for more {
		anchor := len(tokens) - 1
		limit := min(7, req.MaxTokens-res.Output-1)
		var proposed []int32
		// Keep the sampling mode fixed across a block that crosses MinTokens.
		directGreedy = sampler.deviceGreedy(res.Output)
		e.scores = !directGreedy || req.Logprobs >= 0
		if len(req.Params.AllowedTokens) == 0 && limit > 0 {
			if round > 0 {
				// A bonus that contradicts the omitted edge is a target
				// correction, even when the shorter block fully matched.
				if depth.shortened && acceptedLast == len(depth.previous) && depth.bonusID != tokens[anchor] {
					prevAccepted = false
				}
				depth.observe(acceptedLast, tokens[anchor])
			}
			memo = nil
			if anchor-n < 2048 {
				sampled := tokens[prevAnchor+1:]
				if round < len(steps) && !steps[round].matches(anchor, sampled, limit) {
					steps = steps[:round]
				}
				if round == len(steps) {
					steps = append(steps, draftStep{anchor: anchor, limit: limit, sampled: slices.Clone(sampled), rejected: -1})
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
				if req.StopTokens[id] && (!req.IgnoreEOS || res.Output+i < req.MinTokens) {
					path, confidence = path[:i], confidence[:i]
					break
				}
			}
			proposed = depth.choose(path, confidence, suffix, off, fresh, anchor)
			if memo != nil && trackRejection {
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
		var scored []model.Step
		ready := 0
		prevAccepted = true
		for i, id := range verified {
			if e.scores && i == ready {
				// A sampled token can match the proposal where greedy would
				// reject it. Only that continuation needs the second window.
				var err error
				ready, err = e.stageVerifyWindow(verified, i)
				if err != nil {
					return nil, err
				}
				res.VerifyScoreRows += ready - i
				if i > 0 {
					res.VerifyScoreTailReads++
				}
				if req.Logprobs >= 0 {
					raw := unsafe.Slice((*float32)(unsafe.Add(e.stage.Ptr(), i*vocab*4)), (ready-i)*vocab)
					scored = sampler.scoredBlock(raw, verified[i:ready], proposed[i:], res.Output, directGreedy)
				}
			}
			var step model.Step
			if len(scored) != 0 {
				step, scored = scored[0], scored[1:]
			} else {
				step = resultStep(id, i)
			}
			if i < len(proposed) {
				if step.Token == proposed[i] {
					res.Accepted++
					acceptedLast++
				} else {
					prevAccepted = false
				}
			} else if trackRejection && memo != nil && i < len(memo.proposal) {
				// The bonus is the target draw for the first omitted edge.
				prevAccepted = step.Token == memo.proposal[i]
			}
			if !prevAccepted && trackRejection && memo != nil {
				memo.rejected = i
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
	history.steps = steps
	e.cache = session{parent: parent, tokens: slices.Clone(tokens), prompt: n, salt: req.Salt, written: written, winner: winner, promptWritten: promptWritten, draft: draft, history: history}
	return res, nil
}
