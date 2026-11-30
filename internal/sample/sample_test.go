package sample

import (
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"
)

func TestArgmaxKeepsFirstMaximum(t *testing.T) {
	if got := Argmax([]float32{1, 3, 3, 2}); got != 1 {
		t.Errorf("got %d", got)
	}
}

func TestRepetitionPenaltySigns(t *testing.T) {
	lg := []float32{2, -2, 2, -2}
	p := &Params{RepetitionPenalty: 2}
	Penalize(lg, p, NewState(4, []int32{0, 1}))
	want := []float32{1, -4, 2, -2}
	for i := range want {
		if lg[i] != want[i] {
			t.Errorf("logit %d = %v, want %v", i, lg[i], want[i])
		}
	}
}

func TestOutputPenalties(t *testing.T) {
	st := NewState(3, nil)
	st.Observe(1)
	st.Observe(1)
	lg := []float32{5, 5, 5}
	Penalize(lg, &Params{RepetitionPenalty: 1, FrequencyPenalty: 0.5, PresencePenalty: 1}, st)
	if lg[0] != 5 || lg[1] != 3 {
		t.Errorf("got %v", lg)
	}
}

func TestLogitBiasAndAllowList(t *testing.T) {
	lg := []float32{0, 1, 2}
	Penalize(lg, &Params{RepetitionPenalty: 1, LogitBias: map[int32]float32{0: 10}}, NewState(3, nil))
	if Argmax(lg) != 0 {
		t.Errorf("bias ignored: %v", lg)
	}
	lg = []float32{0, 1, 2}
	Penalize(lg, &Params{RepetitionPenalty: 1, AllowedTokens: map[int32]bool{0: true}}, NewState(3, nil))
	if !math.IsInf(float64(lg[2]), -1) || Argmax(lg) != 0 {
		t.Errorf("allow list ignored: %v", lg)
	}
}

func rng() *rand.Rand { return rand.New(rand.NewPCG(1, 2)) }

func TestDrawGreedy(t *testing.T) {
	if got := Draw([]float32{0, 9, 1}, &Params{Temperature: 0, TopP: 1}, rng()); got != 1 {
		t.Errorf("got %d", got)
	}
}

func histogram(lg []float32, p *Params, n int) []int {
	r := rng()
	h := make([]int, len(lg))
	for i := 0; i < n; i++ {
		h[Draw(lg, p, r)]++
	}
	return h
}

func TestDrawFollowsSoftmax(t *testing.T) {
	lg := []float32{float32(math.Log(0.2)), float32(math.Log(0.3)), float32(math.Log(0.5))}
	h := histogram(lg, &Params{Temperature: 1, TopP: 1}, 200000)
	for i, want := range []float64{0.2, 0.3, 0.5} {
		if got := float64(h[i]) / 200000; math.Abs(got-want) > 0.01 {
			t.Errorf("token %d frequency %.3f, want %.3f", i, got, want)
		}
	}
}

func TestTemperatureSharpens(t *testing.T) {
	lg := []float32{0, 1}
	h := histogram(lg, &Params{Temperature: 0.1, TopP: 1}, 20000)
	if h[1] < 19900 {
		t.Errorf("low temperature should almost always pick the best: %v", h)
	}
}

func TestTopK(t *testing.T) {
	h := histogram([]float32{5, 4, 3, 2, 1, 0}, &Params{Temperature: 1, TopK: 2, TopP: 1}, 5000)
	if h[2]+h[3]+h[4]+h[5] != 0 || h[0] == 0 || h[1] == 0 {
		t.Errorf("top-k kept the wrong tokens: %v", h)
	}
}

func TestTopKKeepsTies(t *testing.T) {
	h := histogram([]float32{3, 2, 2, 1}, &Params{Temperature: 1, TopK: 2, TopP: 1}, 5000)
	if h[1] == 0 || h[2] == 0 || h[3] != 0 {
		t.Errorf("tied k-th logits must all stay: %v", h)
	}
}

func TestTopP(t *testing.T) {
	// Probabilities 0.5, 0.3, 0.15, 0.05 with p = 0.75: the tail with mass <= 0.25 goes.
	lg := []float32{float32(math.Log(0.5)), float32(math.Log(0.3)), float32(math.Log(0.15)), float32(math.Log(0.05))}
	h := histogram(lg, &Params{Temperature: 1, TopP: 0.75}, 20000)
	if h[2] != 0 || h[3] != 0 || h[0] == 0 || h[1] == 0 {
		t.Errorf("top-p kept the wrong tokens: %v", h)
	}
}

func TestTopPKeepsBestAlways(t *testing.T) {
	h := histogram([]float32{0, 10}, &Params{Temperature: 1, TopP: 0.0001}, 1000)
	if h[1] != 1000 {
		t.Errorf("got %v", h)
	}
}

func TestMinP(t *testing.T) {
	lg := []float32{float32(math.Log(1)), float32(math.Log(0.5)), float32(math.Log(0.01))}
	h := histogram(lg, &Params{Temperature: 1, TopP: 1, MinP: 0.1}, 20000)
	if h[2] != 0 || h[1] == 0 {
		t.Errorf("min-p kept the wrong tokens: %v", h)
	}
}

func TestLargeVocabularyTopK(t *testing.T) {
	lg := make([]float32, 128000)
	for i := range lg {
		lg[i] = float32(i%1000) / 1000
	}
	lg[777] = 50
	lg[12345] = 49
	got := topCandidates(lg, 2)
	if len(got) != 2 || got[0].i != 777 || got[1].i != 12345 {
		t.Errorf("got %+v", got)
	}
}

func TestLogSoftmaxTop(t *testing.T) {
	lg := []float32{float32(math.Log(0.25)), float32(math.Log(0.75))}
	v, top := LogSoftmaxTop(lg, 0, 1)
	if math.Abs(float64(v)-math.Log(0.25)) > 1e-5 {
		t.Errorf("logprob %v", v)
	}
	if len(top) != 1 || top[0].Token != 1 || math.Abs(float64(top[0].Value)-math.Log(0.75)) > 1e-5 {
		t.Errorf("top %+v", top)
	}
}

func TestFullVocabularyOrder(t *testing.T) {
	// Include ties across radix buckets, both zero encodings, subnormals and
	// masked logits. The sampler uses this order for the seeded cumulative draw.
	values := []uint32{0, 1 << 31, 1, 1<<31 | 1, 0x7f800000, 0xff800000}
	lg := make([]float32, 17000)
	r := rng()
	var want []cand
	for i := range lg {
		lg[i] = float32(r.NormFloat64())
		if i%2 == 0 {
			lg[i] = math.Float32frombits(values[(i/2)%len(values)])
		}
		if !math.IsInf(float64(lg[i]), -1) {
			want = append(want, cand{lg[i], int32(i)})
		}
	}
	sort.Slice(want, func(i, j int) bool {
		if want[i].v == want[j].v {
			return want[i].i < want[j].i
		}
		return want[i].v > want[j].v
	})
	if got := topCandidates(lg, 0); !slices.Equal(got, want) {
		t.Fatal("full-vocabulary order differs from score and token-ID order")
	}
}

func TestUnfilteredCDFBoundaries(t *testing.T) {
	lg := make([]float32, 8192)
	for i := range lg {
		lg[i] = -35
	}
	// A tied maximum, distinct leaders, a selectable tail and masked logits.
	for i := 0; i < 32; i++ {
		lg[len(lg)-1-i] = -float32(i/2) / 8
	}
	lg[0] = float32(math.Inf(-1))
	p := Params{Temperature: 1, TopP: 1}
	ranked := topCandidates(lg, 0)
	leading := topCandidates(lg, 16)
	var sum float64
	for _, c := range ranked {
		sum += math.Exp(float64(c.v))
	}
	if id, ok := drawLeading(lg, leading, &p, 0); !ok || id != ranked[0].i {
		t.Fatal("a zero draw must select the first tied maximum")
	}
	if _, ok := drawLeading(lg, leading, &p, 1/sum); ok {
		t.Fatal("an ambiguous interval at the first CDF boundary must use the ranked path")
	}
	if _, ok := drawLeading(lg, leading, &p, 0.99); ok {
		t.Fatal("a tail draw must use the ranked path")
	}
	a, b := rng(), rng()
	for i := 0; i < 48; i++ {
		if got, want := Draw(lg, &p, a), drawRanked(ranked, &p, b.Float64()); got != want {
			t.Fatalf("draw %d: got %d, want %d", i, got, want)
		}
	}
	if a.Uint64() != b.Uint64() {
		t.Fatal("seed streams diverged")
	}
}

func TestLargeVocabularyNucleus(t *testing.T) {
	lg := make([]float32, 8192)
	for i := range lg {
		lg[i] = -80
	}
	for i := 0; i < 40; i++ {
		lg[i*137] = -float32(i/2) / 3
	}
	lg[1] = float32(math.Inf(-1))
	leading, ranked := topCandidates(lg, 16), topCandidates(lg, 0)
	for _, tc := range []struct {
		p, minP   float32
		certified bool
	}{
		{0.75, 0, true}, {0.9999, 0, false},
		{0.85, 0.25, true}, {1, 0.001, false},
	} {
		p := Params{Temperature: 1, TopP: tc.p, MinP: tc.minP}
		a, b := rng(), rng()
		for i := 0; i < 24; i++ {
			u := b.Float64()
			id, ok := drawLeading(lg, leading, &p, u)
			want := drawRanked(ranked, &p, u)
			if ok != tc.certified || ok && id != want || Draw(lg, &p, a) != want {
				t.Fatalf("p=%g min-p=%g draw=%d: got (%d,%t), want token %d, certification %t", tc.p, tc.minP, i, id, ok, want, tc.certified)
			}
		}
		if a.Uint64() != b.Uint64() {
			t.Fatal("seed streams diverged")
		}
	}
	// At p=1/2 two equal leaders alone put the first rank exactly on
	// the cutoff. Leave the inclusivity decision to the ranked sampler.
	for i := range lg {
		lg[i] = -1000
	}
	lg[3], lg[9] = 0, 0
	p := Params{Temperature: 1, TopP: 0.5}
	if _, ok := drawLeading(lg, topCandidates(lg, 16), &p, 0.3); ok {
		t.Fatal("certified an ambiguous nucleus cutoff")
	}
}

func TestVerifierWinnerDraw(t *testing.T) {
	lg := make([]float32, 8192)
	for i := range lg {
		lg[i] = -80
	}
	p := Params{Temperature: 1, TopP: 1}
	// The highest 40 scores tie. A high draw selects beyond the usual 16 leaders.
	for i := 0; i < 40; i++ {
		lg[3*i+2] = 0
	}
	if id, ok := drawSparse(lg, &p, 2, .913); !ok || id != 3*36+2 {
		t.Fatalf("sparse tail draw got %d (certified %t)", id, ok)
	}
	// CDF equality cannot be decided from the bounds.
	if _, ok := drawSparse(lg, &p, 2, .5); ok {
		t.Fatal("certified a draw on a tied CDF boundary")
	}
	for _, dense := range []bool{false, true} {
		if dense {
			for i := 0; i < 65; i++ {
				lg[500+i] = -.5
			}
			if _, ok := drawSparse(lg, &p, 2, .1); ok {
				t.Fatal("a dense shortlist must fall back")
			}
		}
		ranked := topCandidates(lg, 0)
		for _, cutoff := range []float32{1, .91, .5} {
			p.TopP = cutoff
			a, b := rng(), rng()
			for i := 0; i < 12; i++ {
				got := DrawWithWinner(lg, &p, a, 2)
				if want := drawRanked(ranked, &p, b.Float64()); got != want {
					t.Fatalf("dense=%v top-p=%g got %d, want %d", dense, cutoff, got, want)
				}
			}
			if a.Uint64() != b.Uint64() {
				t.Fatal("fallback consumed an extra draw")
			}
		}
	}
}
