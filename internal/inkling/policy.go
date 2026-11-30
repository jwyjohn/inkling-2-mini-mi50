package inkling

import "math"

type edgeKey struct {
	suffix               bool
	position, confidence int
}
type evidence struct{ hits, count int }

const (
	draftSeconds     = 0.0048
	schedulerSeconds = 0.0015
)

type depthEstimate struct {
	depth    int
	rate     float64
	keys     []edgeKey
	survival [7]float64 // probability of accepting through this position
}

type policy struct {
	costs                        [8]float64
	shortPromptGreedy, shortened bool
	bins                         map[edgeKey]evidence
	previous                     []edgeKey
	previousPath                 []int32
	bonus                        *edgeKey
	bonusID                      int32
	fresh                        bool
	samples                      int
	tokens, variance, seconds    float64
}

func newPolicy(anchor int, greedy bool) *policy {
	short := [8]float64{.0135, .0222, .0254, .0276, .0320, .0345, .0371, .0386}
	long := [8]float64{.0166, .0352, .0382, .0403, .0492, .0515, .0536, .0551}
	fraction := min(1., max(0., float64(anchor-8192)/(131072-8192)))
	p := &policy{shortPromptGreedy: greedy && anchor <= 8192, bins: map[edgeKey]evidence{}}
	for i, v := range short {
		p.costs[i] = v + fraction*(long[i]-v)
	}
	return p
}
func (p *policy) observe(accepted int, bonus int32) {
	if p.fresh {
		p.samples++
		weight := 1 / float64(min(p.samples, 24))
		reward := float64(accepted + 1)
		delta := reward - p.tokens
		p.tokens += weight * delta
		p.variance += weight * (delta*(reward-p.tokens) - p.variance)
		p.seconds += weight * (p.costs[len(p.previous)] + draftSeconds + schedulerSeconds - p.seconds)
	}
	record := func(k edgeKey, match bool) {
		v := p.bins[k]
		v.count++
		if match {
			v.hits++
		}
		p.bins[k] = v
	}
	for i, k := range p.previous[:min(accepted+1, len(p.previous))] {
		// A cropped replay can emit the next logical proposal as its bonus.
		record(k, i < accepted || p.previousPath[i] == bonus)
	}
	if accepted == len(p.previous) && p.bonus != nil {
		record(*p.bonus, p.bonusID == bonus)
	}
}
func (p *policy) best(conf []float64, suffix bool, offset int) depthEstimate {
	fixed := schedulerSeconds + .0001
	if !suffix && offset == 0 {
		fixed = schedulerSeconds + draftSeconds
	}
	e := depthEstimate{rate: 1 / (p.costs[0] + fixed), keys: make([]edgeKey, len(conf))}
	expected, survival := 1., 1.
	for i, c := range conf {
		k := edgeKey{suffix, min((offset+i)/2, 3), min(int(c*8), 7)}
		e.keys[i] = k
		v := p.bins[k]
		survival *= (4*c + float64(v.hits)) / (4 + float64(v.count))
		e.survival[i] = survival
		expected += survival
		next := expected / (p.costs[i+1] + fixed)
		if next >= e.rate {
			e.depth, e.rate = i+1, next
		}
	}
	return e
}

// A block with k proposals still emits a bonus token when all k match.
// Only a match through proposal k+1 can let the longer block emit more.
func (p *policy) greedyDepth(anchor int, survival []float64) int {
	full := len(survival)
	best, saving := full, 0.
	for k := 4; k < full; k++ {
		// Keep the five-to-eight-row verifier and its 64-key KV split.
		if (anchor+k)/64 != (anchor+full)/64 {
			continue
		}
		recovery := draftSeconds + schedulerSeconds + p.costs[full-k-1]
		net := p.costs[full] - p.costs[k] - survival[k]*recovery
		if net > saving {
			best, saving = k, net
		}
	}
	return best
}
func (p *policy) refresh(conf []float64, offset int) bool {
	if p.samples < 8 || offset == 0 {
		return false
	}
	rate := p.best(conf, false, offset).rate
	return rate*p.seconds < p.tokens-2*math.Sqrt(max(0, p.variance)/float64(min(24, p.samples)))
}
func (p *policy) choose(path []int32, conf []float64, suffix bool, off int, fresh bool, anchor int) []int32 {
	e := p.best(conf, suffix, off)
	n := e.depth
	p.shortened = false
	if p.shortPromptGreedy && !suffix && off == 0 && n > 0 {
		n = p.greedyDepth(anchor, e.survival[:len(path)])
		p.shortened = n < len(path)
	}
	p.previous, p.previousPath = e.keys[:n], path[:n]
	p.fresh, p.bonus = fresh, nil
	if n < len(path) {
		p.bonus = &e.keys[n]
		p.bonusID = path[n]
	}
	return path[:n]
}

// Prefer the longest repeated suffix with a 75% consensus continuation.
func continuation(history []int32, limit int) ([]int32, []float64) {
	n := len(history)
	if n < 8 {
		return nil, nil
	}
	var ends []int
	longest := 3
	for end := 3; end < n-1; end++ {
		if history[end] != history[n-1] {
			continue
		}
		l := 1
		for l < min(32, end+1, n-1) && history[end-l] == history[n-1-l] {
			l++
		}
		if l < 4 || l < longest {
			continue
		}
		if l > longest {
			longest = l
			ends = ends[:0]
		}
		ends = append(ends, end)
	}
	if longest < 6 && len(ends) < 2 {
		return nil, nil
	}
	var path []int32
	var conf []float64
	for step := 1; step <= min(limit, longest); step++ {
		counts := map[int32]int{}
		total, votes := 0, 0
		var best int32
		for _, end := range ends {
			if end+step >= n {
				continue
			}
			id := history[end+step]
			counts[id]++
			total++
			if counts[id] > votes {
				best, votes = id, counts[id]
			}
		}
		if votes == 0 || 4*votes < 3*total {
			break
		}
		support := float64(longest - step + votes)
		path = append(path, best)
		conf = append(conf, support/(support+2)*float64(votes)/float64(total))
		dst := ends[:0]
		for _, end := range ends {
			if end+step < n && history[end+step] == best {
				dst = append(dst, end)
			}
		}
		ends = dst
	}
	return path, conf
}

type table [7][16]uint32

func (t *table) path(off, rank, limit int) ([]int32, []float64) {
	var ids []int32
	var prob []float64
	for i := off; i < min(7, off+limit); i++ {
		edge := t[i][rank]
		prob = append(prob, float64(edge>>22)/255)
		rank = int(edge & 15)
		ids = append(ids, int32(t[i][rank]>>4&0x3ffff))
	}
	return ids, prob
}
