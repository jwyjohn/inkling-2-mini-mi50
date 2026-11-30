// Package sample turns logits into a token, in the order vLLM's sampler applies its
// steps: logit bias and min tokens, penalties, then temperature, min-p, top-k and
// top-p, then a categorical draw.
package sample

import (
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"sort"
)

// Params are the per-request sampling settings.
type Params struct {
	Temperature       float32
	TopP              float32
	TopK              int
	MinP              float32
	RepetitionPenalty float32
	FrequencyPenalty  float32
	PresencePenalty   float32
	LogitBias         map[int32]float32
	AllowedTokens     map[int32]bool
}

// GreedyEps is the temperature below which sampling is an argmax.
const GreedyEps = 1e-5

// Greedy reports whether the draw is deterministic.
func (p *Params) Greedy() bool { return p.Temperature < GreedyEps }

// State is the token history the penalties look at.
type State struct {
	Seen   []uint64 // tokens of the prompt and the output
	Counts map[int32]int
}

// NewState marks the prompt tokens.
func NewState(vocab int, prompt []int32) *State {
	s := &State{Seen: make([]uint64, (vocab+63)/64), Counts: map[int32]int{}}
	for _, t := range prompt {
		s.Mark(t)
	}
	return s
}

// Mark records a token as present without counting it as output.
func (s *State) Mark(t int32) {
	if t >= 0 && int(t)>>6 < len(s.Seen) {
		s.Seen[t>>6] |= 1 << (uint(t) & 63)
	}
}

// Observe records an output token.
func (s *State) Observe(t int32) {
	s.Mark(t)
	s.Counts[t]++
}

// Penalize applies logit bias, the allow-list and the penalties in place.
func Penalize(lg []float32, p *Params, st *State) {
	if len(p.AllowedTokens) > 0 {
		for i := range lg {
			if !p.AllowedTokens[int32(i)] {
				lg[i] = float32(math.Inf(-1))
			}
		}
	}
	for t, b := range p.LogitBias {
		if int(t) < len(lg) && t >= 0 {
			lg[t] += b
		}
	}
	if rep := p.RepetitionPenalty; rep != 1 && rep != 0 {
		for w, seen := range st.Seen {
			for seen != 0 {
				b := bits.TrailingZeros64(seen)
				seen &= seen - 1
				i := w*64 + b
				if i >= len(lg) {
					continue
				}
				if lg[i] > 0 {
					lg[i] /= rep
				} else {
					lg[i] *= rep
				}
			}
		}
	}
	if p.FrequencyPenalty != 0 || p.PresencePenalty != 0 {
		for t, n := range st.Counts {
			if int(t) < len(lg) && t >= 0 {
				lg[t] -= p.FrequencyPenalty*float32(n) + p.PresencePenalty
			}
		}
	}
}

// Argmax returns the first maximum, as torch.argmax does.
func Argmax(lg []float32) int32 {
	best, bv := 0, float32(math.Inf(-1))
	for i, v := range lg {
		if v > bv {
			best, bv = i, v
		}
	}
	return int32(best)
}

type cand struct {
	v float32
	i int32
}

// Reverse the IEEE-754 float order for ascending radix passes. Both zero
// encodings share a key, so a stable pass keeps tied token IDs in input order.
func scoreKey(v float32) uint32 {
	if v == 0 {
		return 0x7fffffff
	}
	bits := math.Float32bits(v)
	if bits>>31 != 0 {
		return bits
	}
	return bits ^ 0x7fffffff
}

func radixSortScores(candidates []cand) {
	// Counts for each byte are independent of the preceding stable passes.
	var counts [4][256]int
	for _, c := range candidates {
		key := scoreKey(c.v)
		counts[0][byte(key)]++
		counts[1][byte(key>>8)]++
		counts[2][byte(key>>16)]++
		counts[3][byte(key>>24)]++
	}
	src, dst := candidates, make([]cand, len(candidates))
	for pass := range counts {
		offset := &counts[pass]
		shift := uint(pass * 8)
		total := 0
		for i, count := range offset {
			offset[i] = total
			total += count
		}
		for _, c := range src {
			bucket := byte(scoreKey(c.v) >> shift)
			dst[offset[bucket]] = c
			offset[bucket]++
		}
		src, dst = dst, src
	}
	// Four passes leave the result in candidates.
}

// topCandidates returns the k largest logits, plus any ties with the k-th, in
// descending order. A scan with a small buffer costs far less than sorting the vocab.
func topCandidates(lg []float32, k int) []cand {
	if k <= 0 || k >= len(lg) {
		out := make([]cand, 0, len(lg))
		hasNaN := false
		for i, v := range lg {
			if !math.IsInf(float64(v), -1) {
				out = append(out, cand{v, int32(i)})
				hasNaN = hasNaN || math.IsNaN(float64(v))
			}
		}
		if len(out) >= 4096 && !hasNaN {
			radixSortScores(out)
			return out
		}
		sort.Slice(out, func(a, b int) bool {
			if out[a].v != out[b].v {
				return out[a].v > out[b].v
			}
			return out[a].i < out[b].i
		})
		return out
	}
	limit := 4*k + 64
	buf := make([]cand, 0, limit)
	floor := float32(math.Inf(-1))
	compact := func() {
		sort.Slice(buf, func(a, b int) bool {
			if buf[a].v != buf[b].v {
				return buf[a].v > buf[b].v
			}
			return buf[a].i < buf[b].i
		})
		if len(buf) > k {
			kth := buf[k-1].v
			n := k
			for n < len(buf) && buf[n].v == kth {
				n++
			}
			buf = buf[:n]
			floor = kth
		}
	}
	for i, v := range lg {
		if v < floor || math.IsInf(float64(v), -1) {
			continue
		}
		buf = append(buf, cand{v, int32(i)})
		if len(buf) == limit {
			compact()
		}
	}
	compact()
	return buf
}

// Certify a draw, or a nucleus cutoff, in the leading ranks. An ambiguous
// boundary or a surviving tail goes back to the full ranked sampler.
func drawLeading(lg []float32, leading []cand, p *Params, uniform float64) (int32, bool) {
	temp := float64(p.Temperature)
	top := float64(leading[0].v) / temp
	if p.MinP > 0 {
		// Once even the last leader falls below min-p, every omitted score
		// has zero weight in the reference top-p and draw calculations.
		last := math.Exp(float64(leading[len(leading)-1].v)/temp - top)
		if last < float64(p.MinP) {
			return drawRanked(leading, p, uniform), true
		}
		return 0, false
	}
	fraction := uniform
	if p.TopP < 1 {
		fraction = float64(p.TopP)
	}
	// At this cutoff at most 1/n total mass is omitted before rounding the
	// cutoff to FP32. Use that actual rounded cutoff for the upper bound.
	cutoff := float32(float64(leading[0].v) - 2*math.Log(float64(len(lg)))*temp)
	// Every normalized weight is at most one. Once the observed mass alone
	// puts the draw past all leaders, the ranked sampler can handle the tail.
	tailAt := float64(len(leading)) / fraction
	var mass float64
	skipped := 0
	for _, v := range lg {
		if v < cutoff {
			skipped++
			continue
		}
		mass += math.Exp(float64(v)/temp - top)
		if mass > tailAt {
			return 0, false
		}
	}
	upper := mass + float64(skipped)*math.Exp(float64(cutoff)/temp-top)
	return drawBounded(leading, p, uniform, top, mass, upper, len(lg))
}

func drawBounded(leading []cand, p *Params, uniform, top, mass, upper float64, size int) (int32, bool) {
	temp := float64(p.Temperature)
	fraction := uniform
	if p.TopP < 1 {
		fraction = float64(p.TopP)
	}
	// Reordering n positive binary64 additions can change the normalizer.
	// Four machine epsilons per term cover both orders and the rounded bounds.
	margin := upper * (float64(size) * 0x1p-50)
	low, high := fraction*(mass-margin), fraction*(upper+margin)
	if p.TopP < 1 {
		// The reference sums the removed tail in reverse order. Include its
		// absolute rounding error even when top-p is close to zero.
		low, high = fraction*mass-margin, fraction*upper+margin
	}
	var prefix float64
	for i, c := range leading {
		prefix += math.Exp(float64(c.v)/temp - top)
		if high < prefix {
			if p.TopP < 1 {
				// Both mass bounds require precisely these ranks. Sum and
				// sample them in the same order as the full reference.
				unfiltered := *p
				unfiltered.TopP = 1
				return drawRanked(leading[:i+1], &unfiltered, uniform), true
			}
			return c.i, true
		}
		if low <= prefix {
			break
		}
	}
	return 0, false
}

// A verifier winner supplies the maximum before scanning the vocabulary.
// Keep all scores above a cutoff and bound the mass of every omitted token.
// A dense row or ambiguous boundary uses the usual ranked draw.
func drawSparse(lg []float32, p *Params, winner int32, uniform float64) (int32, bool) {
	temp := float64(p.Temperature)
	top := float64(lg[winner]) / temp
	// At the unrounded cutoff the entire omitted mass is at most 1/128
	// of the winner's weight. Bound it with the actual FP32 threshold.
	cutoff := float32(float64(lg[winner]) - temp*math.Log(float64(len(lg))*128))
	var storage [64]cand
	head := storage[:0]
	for id, score := range lg {
		if score < cutoff {
			continue
		}
		if len(head) == len(storage) {
			return 0, false
		}
		head = append(head, cand{score, int32(id)})
	}
	// The scan appends tied logits in token-ID order.
	slices.SortStableFunc(head, func(a, b cand) int {
		if a.v > b.v {
			return -1
		}
		if a.v < b.v {
			return 1
		}
		return 0
	})
	var mass float64
	for _, c := range head {
		mass += math.Exp(float64(c.v)/temp - top)
	}
	upper := mass + float64(len(lg)-len(head))*math.Exp(float64(cutoff)/temp-top)
	return drawBounded(head, p, uniform, top, mass, upper, len(lg))
}

// Draw selects the next token from penalized logits.
func Draw(lg []float32, p *Params, rng *rand.Rand) int32 {
	return DrawWithWinner(lg, p, rng, -1)
}

// DrawWithWinner accepts the raw logits' device argmax, or -1 when no
// winner is available. A probabilistic draw advances the RNG once.
func DrawWithWinner(lg []float32, p *Params, rng *rand.Rand, winner int32) int32 {
	if p.Greedy() {
		return Argmax(lg)
	}
	k := p.TopK
	tryLeading := len(lg) >= 4096 && (k <= 0 || k >= len(lg)) && p.TopP > 0 && p.TopP <= 1 && p.MinP >= 0 && p.MinP <= 1
	uniform := -1.
	if tryLeading {
		if winner >= 0 && int(winner) < len(lg) && p.MinP == 0 && !math.IsNaN(float64(lg[winner])) && !math.IsInf(float64(lg[winner]), 0) {
			uniform = rng.Float64()
			if id, ok := drawSparse(lg, p, winner, uniform); ok {
				return id
			}
		}
		k = 16
	}
	cands := topCandidates(lg, k)
	if len(cands) == 0 {
		return Argmax(lg)
	}
	if uniform < 0 {
		uniform = rng.Float64()
	}
	if tryLeading && len(cands) >= k && len(cands) < len(lg) {
		if id, ok := drawLeading(lg, cands, p, uniform); ok {
			return id
		}
		cands = topCandidates(lg, p.TopK)
	}
	return drawRanked(cands, p, uniform)
}

func drawRanked(cands []cand, p *Params, uniform float64) int32 {
	temp := float64(p.Temperature)
	top := float64(cands[0].v) / temp
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		probs[i] = math.Exp(float64(c.v)/temp - top)
		sum += probs[i]
	}
	if p.MinP > 0 {
		// The threshold is relative to the most likely token and can never remove it.
		keep := float64(p.MinP) * probs[0]
		sum = 0
		for i := range probs {
			if probs[i] < keep {
				probs[i] = 0
			}
			sum += probs[i]
		}
	}
	if p.TopP < 1 && p.TopP > 0 {
		// Drops the low-probability tail whose total mass is at most 1 - p; the most
		// likely token always survives.
		limit := (1 - float64(p.TopP)) * sum
		var tail float64
		for i := len(probs) - 1; i > 0; i-- {
			tail += probs[i]
			if tail > limit {
				break
			}
			probs[i] = 0
		}
		sum = 0
		for _, q := range probs {
			sum += q
		}
	}
	r := uniform * sum
	var acc float64
	last := 0
	for i, q := range probs {
		if q == 0 {
			continue
		}
		acc += q
		last = i
		if r < acc {
			return cands[i].i
		}
	}
	return cands[last].i
}

// LogProb is one entry of a logprobs response.
type LogProb struct {
	Token int32
	Value float32
}

// LogSoftmaxTop returns the log-probability of chosen and the n most likely tokens.
func LogSoftmaxTop(raw []float32, chosen int32, n int) (float32, []LogProb) {
	maxv := float64(math.Inf(-1))
	for _, v := range raw {
		if float64(v) > maxv {
			maxv = float64(v)
		}
	}
	var sum float64
	for _, v := range raw {
		sum += math.Exp(float64(v) - maxv)
	}
	norm := maxv + math.Log(sum)
	var top []LogProb
	if n > 0 {
		cands := topCandidates(raw, n)
		if len(cands) > n {
			cands = cands[:n]
		}
		top = make([]LogProb, len(cands))
		for i, c := range cands {
			top[i] = LogProb{c.i, float32(float64(c.v) - norm)}
		}
	}
	return float32(float64(raw[chosen]) - norm), top
}
