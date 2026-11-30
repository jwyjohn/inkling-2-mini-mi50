package inkling

import "fmt"

// Check the data layout before any model-supplied address reaches a GPU queue.
func (p *plan) validate() error {
	if p.Version != 1 || p.Chunk < 32 || p.Context < p.Chunk || p.Context > 131328 || p.PrefillGrid != 120 || p.HistoryCount < 1 || p.HistoryCount > p.Programs["main"] || (p.DraftGrid != 60 && p.DraftGrid != 120) || p.ContextGrid < 60 || p.ContextGrid > 360 || p.ContextGrid%60 != 0 {
		return fmt.Errorf("unsupported Inkling W8A8/DFlash2 plan geometry")
	}
	sizes := map[string]uint64{
		"weights": 1, "live": 1, "saved": 1, "features": featureRows * 4 * hidden * 2, "saved_features": featureRows * 4 * hidden * 2, "winner": 32, "prefill_counter": 8, "prefill_winners": uint64(16 * p.PrefillGrid), "decode_flags": 480, "barrier": 240,
		"draft.workspace": 1, "draft.block_output": 7 * hidden * 2, "draft.block_barrier": uint64(p.DraftGrid * 4), "draft.kv": draftPlanes * draftWindow * draftRowBytes, "draft.context_scratch": 1, "draft.context_counter": 8, "draft.unary": 7 * 16 * 4, "draft.candidate_ids": 7 * 16 * 8, "draft.projected": 7 * 256 * 2, "draft.edge_probabilities": 1, "draft.selector_counter": 4,
		"draft.block_weights": 5 * 12 * 8, "draft.embed": 1, "draft.embed_norm": 1, "draft.norm.weight": 1, "draft.freq": 1, "draft.candidate_selector.hidden_projection.weight": 1, "draft.candidate_selector.predecessor_codebook": 1, "draft.candidate_selector.successor_codebook": 1,
	}
	for i := 0; i < 5; i++ {
		sizes[fmt.Sprintf("draft.context.%d", i)] = 1
	}
	for i := 0; i < 3; i++ {
		sizes[fmt.Sprintf("draft.vocab.%d", i)] = 1
	}
	for _, name := range []string{"main", "greedy", "decode", "verify", "lm", "block_verify"} {
		count := p.Programs[name]
		if count <= 0 || count > 10000 {
			return fmt.Errorf("invalid instruction count for %s", name)
		}
		sizes[name] = uint64(count) * 96
	}
	for name, size := range sizes {
		r, ok := p.Slots[name]
		if !ok || r[0] >= uint64(len(p.Buffers)) || r[1] > p.Buffers[r[0]].Size || size > p.Buffers[r[0]].Size-r[1] {
			return fmt.Errorf("missing or undersized Inkling slot %q", name)
		}
	}
	if p.Slots["winner"][1] != 0 {
		return fmt.Errorf("mapped winner must start at the buffer base")
	}
	for _, pair := range [][2]string{{"live", "saved"}, {"features", "saved_features"}} {
		a, b := p.Slots[pair[0]], p.Slots[pair[1]]
		if a == b || p.Buffers[a[0]].Size-a[1] != p.Buffers[b[0]].Size-b[1] {
			return fmt.Errorf("incompatible checkpoint buffers for %s", pair[0])
		}
	}
	return nil
}
