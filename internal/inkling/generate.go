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

type session struct {
	draftSavedStart, draftSavedEnd            int
	tokens                                    []int32
	salt                                      string
	prompt, written, promptWritten, projected int
	history                                   []draftStep
	winner                                    int32
	scores                                    []float32
}

func (e *Engine) ResetCache() { e.cache = session{} }
func (e *Engine) snapshot(n int, restore bool) {
	for _, p := range [][2]string{{"live", "saved"}, {"features", "saved_features"}} {
		src, dst := p[0], p[1]
		slot := e.p.Slots[src]
		size := e.p.Buffers[slot[0]].Size - slot[1]
		if src == "features" {
			size = uint64(min(n, featureRows) * 4 * hidden * 2)
		}
		if restore {
			src, dst = dst, src
		}
		e.copy(e.slots[src], e.slots[dst], size)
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
	e.scores = !(req.Params.Greedy() && req.Params.RepetitionPenalty == 1 && req.Params.FrequencyPenalty == 0 && req.Params.PresencePenalty == 0 && len(req.Params.LogitBias) == 0 && len(req.Params.AllowedTokens) == 0 && req.MinTokens == 0 && req.Logprobs < 0)
	old := e.cache
	e.ResetCache() // A cancelled or failed generation may overwrite the physical rings.
	start := time.Now()
	common := 0
	if old.salt == req.Salt {
		for common < min(n, len(old.tokens)) && old.tokens[common] == req.Prompt[common] {
			common++
		}
	}
	hit, inherited := 0, 0
	replay := common == n && n == old.prompt && (!e.scores || len(old.scores) == vocab)
	switch {
	case replay:
		hit = n
		inherited = old.promptWritten
		e.snapshot(n, true)
	case min(common, n-1) > old.prompt && (common == len(old.tokens) || min(common, n-1) >= old.written-8):
		hit = min(n-1, common)
		inherited = old.written
	case old.prompt > 0 && min(common, n-1) >= max(1, old.promptWritten-8):
		hit = min(old.prompt, common, n-1)
		inherited = old.promptWritten
		e.snapshot(old.prompt, true)
	}
	res.CachedTokens = hit
	tokens := slices.Clone(req.Prompt)
	rngSeed := rand.Uint64()
	if req.Seed != nil {
		rngSeed = *req.Seed
	}
	rng := rand.New(rand.NewPCG(rngSeed, 42))
	var state *sample.State
	if e.scores {
		state = sample.NewState(vocab, req.Prompt)
	}
	logits := unsafe.Slice((*float32)(e.stage.Ptr()), vocab)
	hostSample := func(raw []float32) model.Step {
		v := slices.Clone(raw)
		if res.Output < req.MinTokens {
			for id := range req.StopTokens {
				if id >= 0 && int(id) < vocab {
					v[id] = float32(math.Inf(-1))
				}
			}
		}
		sample.Penalize(v, &req.Params, state)
		id := sample.Draw(v, &req.Params, rng)
		step := model.Step{Token: id}
		if req.Logprobs >= 0 {
			step.LogProb, step.Top = sample.LogSoftmaxTop(raw, id, req.Logprobs)
		}
		return step
	}
	winner := old.winner
	if !replay {
		for at := hit; at < n; {
			end := min(at+e.p.Chunk, n)
			program := "main"
			switch {
			case end-at == 1:
				program = "greedy"
				if e.scores {
					program = "decode"
				}
			case end-at <= 8:
				program = "verify"
			}
			var err error
			// The tail after the last target KV write contains two four-tap
			// convolutions and a draft feature capture. Their effect must have
			// aged out before the first DFlash proposal consumes the ring.
			historyOnly := n-end >= featureRows+6
			winner, err = e.target(program, tokens[at:end], at, historyOnly)
			if err != nil {
				return nil, err
			}
			at = end
		}
		e.snapshot(n, false)
	}
	var saved []float32
	step := model.Step{Token: winner}
	if e.scores {
		if replay {
			saved = old.scores
		} else {
			saved = slices.Clone(logits)
		}
		step = hostSample(saved)
	}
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

	var steps []draftStep
	if replay {
		steps = old.history
	}
	var memo *draftStep
	prevAnchor := n - 1
	// Only a request that actually prepares the draft ring may hand its
	// frontier to a subsequent request. Sampling and one-token turns can
	// replace the target session without writing any draft KV.
	draftUntil := 0
	draftSavedStart, draftSavedEnd := 0, 0
	needFirstContext := true
	prepareContext := func(anchor int) {
		first := max(0, anchor-draftWindow)
		if !needFirstContext {
			e.projectContext(max(first, draftUntil), anchor)
			draftUntil = anchor
			return
		}
		at := first
		liveStart := max(at, old.projected-draftWindow)
		savedStart := max(at, old.draftSavedStart)
		savedEnd := min(anchor, hit, liveStart, old.draftSavedEnd)
		if savedStart < savedEnd {
			e.projectContext(at, savedStart)
			e.copyDraftRows(old.draftSavedStart, savedStart, savedEnd, true)
			at = savedEnd
		}
		liveEnd := min(anchor, old.projected, hit)
		if liveStart < liveEnd {
			e.projectContext(at, liveStart)
			at = liveEnd
		}
		e.projectContext(at, anchor)
		if anchor >= draftWindow {
			draftSavedStart, draftSavedEnd = first, first+savedDraftRows
			e.copyDraftRows(first, first, draftSavedEnd, false)
		}
		draftUntil, needFirstContext = anchor, false
	}
	var lattice table
	depth := newPolicy(n)
	acceptedLast := 0
	round := 0
	latticeStart, available := -8, 0
	prevAccepted := false
	for more := deliver(step); more; {
		anchor := len(tokens) - 1
		limit := min(7, req.MaxTokens-res.Output-1)
		var proposed []int32
		if !e.scores && limit > 0 {
			if round > 0 {
				depth.observe(acceptedLast, tokens[anchor])
			}
			memo = nil
			if anchor-n < 2048 {
				sampled := tokens[prevAnchor+1:]
				if round < len(steps) && !steps[round].matches(anchor, sampled, limit, req) {
					steps = steps[:round]
				}
				if round == len(steps) {
					steps = append(steps, draftStep{anchor: anchor, limit: limit, sampled: slices.Clone(sampled), stops: stopKey(req), rejected: -1})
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
					var err error
					prepareContext(anchor)
					if memo != nil && memo.lattice != nil {
						lattice = *memo.lattice
					} else {
						lattice, err = e.lattice(anchor, tokens[anchor], limit)
						if err == nil && memo != nil {
							saved := lattice
							memo.lattice = &saved
						}
					}
					if err != nil {
						return nil, err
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
			if memo != nil {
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
			id, err := e.target(prog, tokens[anchor:], anchor, false)
			if err != nil {
				return nil, err
			}
			written = max(written, anchor+1)
			next := model.Step{Token: id}
			if e.scores {
				next = hostSample(logits)
			}
			more = deliver(next)
			prevAccepted = len(depth.previous) == 0
			continue
		}
		block := append([]int32{tokens[anchor]}, proposed...)
		if _, err := e.target("block_verify", block, anchor, false); err != nil {
			return nil, err
		}
		written = max(written, anchor+len(block))
		res.Rounds++
		res.Verified += len(proposed)
		verified := unsafe.Slice((*int32)(e.winner.Ptr()), len(block))
		prevAccepted = true
		for i, id := range verified {
			if id < 0 {
				break
			}
			if i < len(proposed) {
				if id == proposed[i] {
					res.Accepted++
					acceptedLast++
				} else {
					prevAccepted = false
					if memo != nil {
						memo.rejected = i
					}
				}
			}
			more = deliver(model.Step{Token: id})
			if !more {
				break
			}
		}
	}
	if err := e.wait(); err != nil {
		return nil, err
	}
	res.DecodeTime = time.Since(decodeStart)
	e.cache = session{tokens: slices.Clone(tokens[:len(tokens)-1]), prompt: n, salt: req.Salt, written: written, winner: winner, scores: saved, promptWritten: promptWritten, projected: draftUntil, draftSavedStart: draftSavedStart, draftSavedEnd: draftSavedEnd, history: steps}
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
func (d *draftStep) matches(anchor int, sampled []int32, limit int, r *model.Request) bool {
	return d.anchor == anchor && d.limit == limit && slices.Equal(d.sampled, sampled) && slices.Equal(d.stops, stopKey(r))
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
