package inkling

import (
	"fmt"
	"unsafe"
)

const (
	draftWindow    = 2048
	draftPlanes    = 5 * 2       // five layers, keys and values
	draftRowBytes  = 8 * 128 * 2 // eight FP16 heads
	savedDraftRows = 256
)

type draftCache struct {
	// written fixes the oldest physical ring position even after a rewind.
	// shared is the prefix still proven by all intervening target admissions.
	written, shared      int
	savedStart, savedEnd int
}

// Each K/V plane is a contiguous ring. Keep the oldest part of the first
// complete window until the next request's prefix match is known.
func (e *Engine) copyDraftRows(first, start, end int, restore bool) {
	for start < end {
		row := start % draftWindow
		count := min(end-start, draftWindow-row)
		for plane := 0; plane < draftPlanes; plane++ {
			live := e.slots["draft.kv"] + uint64((plane*draftWindow+row)*draftRowBytes)
			saved := e.savedDraft.VA + uint64((plane*savedDraftRows+start-first)*draftRowBytes)
			src, dst := live, saved
			if restore {
				src, dst = dst, src
			}
			e.copy(src, dst, uint64(count*draftRowBytes))
		}
		start += count
	}
}

// Kernarg order matches the gfx906 code objects in kernels/inkling.
func draftSymbols() map[string]string {
	m := map[string]string{"contextGemm": "draft12context_gemm", "contextNorm": "draft18context_norm_phase", "contextKV": "draft17packed_context_kv", "contextInstall": "draft15install_context", "block": "draft14resident_blockILb0", "pack": "draft_vocab4pack", "project": "draft_vocab7project", "select": "draft_vocab6select", "edges": "selector_edgesILb0ELb0ELb1ELb1"}
	for n := 1; n <= 8; n++ {
		m[fmt.Sprintf("context%d", n)] = fmt.Sprintf("update_contextILi%dE", n)
	}
	return m
}
func (e *Engine) projectContext(start, end int) {
	s := e.slots
	for start < end {
		row := start % featureRows
		n := min(end-start, featureRows-row, 256)
		if n <= 8 {
			if end-start <= 8 {
				n = end - start
			}
			a := struct {
				P            [8]uint64
				Start, Pitch int32
				Counter      uint64
			}{[8]uint64{s["features"], s["draft.context.0"], s["draft.context.1"], s["draft.context.2"], s["draft.context.3"], s["draft.context.4"], s["draft.workspace"], s["draft.kv"]}, int32(start), featureRows, s["draft.context_counter"]}
			e.dispatch(fmt.Sprintf("context%d", n), e.p.ContextGrid, 1, 256, unsafe.Pointer(&a), unsafe.Sizeof(a))
		} else {
			scratch := s["draft.context_scratch"]
			kv := scratch + uint64(n*hidden*2)
			phase := kv + uint64(n*10240*2)
			a := struct {
				P       [3]uint64
				N, H, K int32
			}{[3]uint64{s["features"] + uint64(row*4*hidden*2), s["draft.context.0"], scratch}, int32(n), hidden, 4 * hidden}
			e.dispatch("contextGemm", hidden/128, (n+63)/64, 256, unsafe.Pointer(&a), 36)
			b := struct {
				P        [4]uint64
				Start, N int32
			}{[4]uint64{scratch, s["draft.context.1"], s["draft.context.4"], phase}, int32(start), int32(n)}
			e.dispatch("contextNorm", n, 1, 256, unsafe.Pointer(&b), unsafe.Sizeof(b))
			c := struct {
				P [3]uint64
				N int32
			}{[3]uint64{scratch, s["draft.context.2"], kv}, int32(n)}
			e.dispatch("contextKV", 80, (n+63)/64, 256, unsafe.Pointer(&c), 28)
			d := struct {
				P        [5]uint64
				Start, N int32
			}{[5]uint64{kv, s["draft.context.3"], phase, phase + uint64(n*64*4), s["draft.kv"]}, int32(start), int32(n)}
			e.dispatch("contextInstall", n*10, 1, 256, unsafe.Pointer(&d), unsafe.Sizeof(d))
		}
		start += n
	}
}

func (e *Engine) lattice(anchor int, id int32, limit int) ([7][16]uint32, error) {
	var table [7][16]uint32
	s := e.slots

	clear(e.stage.Bytes()[:e.p.DraftGrid*4])
	e.copy(e.stage.VA, s["draft.block_barrier"], uint64(e.p.DraftGrid*4))
	a := struct {
		P               [8]uint64
		ID, Mask, Start int32
		Barrier         uint64
	}{[8]uint64{s["draft.block_weights"], s["draft.workspace"], s["draft.block_output"], s["draft.embed"], s["draft.embed_norm"], s["draft.norm.weight"], s["draft.freq"], s["draft.kv"]}, id, int32(e.p.Mask), int32(anchor), s["draft.block_barrier"]}
	e.dispatch("block", e.p.DraftGrid, 1, 256, unsafe.Pointer(&a), unsafe.Sizeof(a))
	b := [2]uint64{s["draft.block_output"], s["draft.vocab.2"]}
	e.dispatch("pack", 36, 1, 256, unsafe.Pointer(&b), 16)
	c := [3]uint64{s["draft.vocab.0"], s["draft.vocab.1"], s["draft.vocab.2"]}
	e.dispatch("project", (vocab+127)/128, 1, 192, unsafe.Pointer(&c), 24)
	d := [6]uint64{s["draft.vocab.2"], s["draft.unary"], s["draft.candidate_ids"], s["draft.block_output"], s["draft.candidate_selector.hidden_projection.weight"], s["draft.projected"]}
	e.dispatch("select", 39, 1, 256, unsafe.Pointer(&d), 48)
	f := struct {
		P                      [5]uint64
		ID                     int32
		Cap                    float32
		Table, Prob, Completed uint64
	}{[5]uint64{s["draft.candidate_ids"], s["draft.unary"], s["draft.candidate_selector.predecessor_codebook"], s["draft.candidate_selector.successor_codebook"], s["draft.projected"]}, id, e.p.Softcap, e.edges.VA, s["draft.edge_probabilities"], s["draft.selector_counter"]}
	e.dispatch("edges", 16, limit, 256, unsafe.Pointer(&f), unsafe.Sizeof(f))
	if err := e.wait(); err != nil {
		return table, err
	}
	copy(table[:limit], unsafe.Slice((*[16]uint32)(e.edges.Ptr()), limit))
	return table, nil
}
