// Package inkling launches the Inkling-2-Mini release code objects on one MI50 AQL queue.
package inkling

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"time"
	"unsafe"

	"inkling-2-mini/internal/kfd"
	"inkling-2-mini/kernels"
)

const hidden = 2304
const vocab = 200058
const featureRows = 2056

type allocation struct {
	Name string
	Size uint64
	File *int64
}
type plan struct {
	Version, Context, Chunk, Mask int
	Buffers                       []allocation
	Slots                         map[string][2]uint64
	Fixups                        [][4]uint64
	Programs                      map[string]int
	PrefillGrid                   int `json:"prefill_grid"`
	HistoryCount                  int `json:"history_count"`
	DraftGrid                     int `json:"draft_grid"`
	ContextGrid                   int `json:"context_grid"`
	Softcap                       float32
}

type snapshotBuffers struct{ state, features, output uint64 }

type Engine struct {
	currentSnapshot, parentSnapshot                     snapshotBuffers
	savedDraft                                          *kfd.Buffer
	p                                                   plan
	q                                                   *kfd.Queue
	kernels                                             map[string]*kfd.Kernel
	slots                                               map[string]uint64
	buffers                                             []*kfd.Buffer
	signal, prefillSignal                               *kfd.Signal
	metadata, deviceMetadata, out, stage, edges, winner *kfd.Buffer
	bank                                                int
	scores                                              bool
	cache                                               session
}

func Open(dir string) (*Engine, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "plan.json"))
	if err != nil {
		return nil, err
	}
	e := &Engine{slots: make(map[string]uint64), kernels: make(map[string]*kfd.Kernel)}
	if err = json.Unmarshal(raw, &e.p); err != nil {
		return nil, err
	}
	p := &e.p
	if err := p.validate(); err != nil {
		return nil, err
	}
	d, err := kfd.Open()
	if err != nil {
		return nil, err
	}
	if d.Props["simd_per_cu"] == 0 || d.Props["simd_count"]/d.Props["simd_per_cu"] != 60 {
		return nil, fmt.Errorf("resident kernels require 60 gfx906 CUs")
	}
	target, err := d.LoadCodeObject(kernels.Inkling)
	if err != nil {
		return nil, err
	}
	pre, err := d.LoadCodeObject(kernels.InklingPrefill)
	if err != nil {
		return nil, err
	}
	blit, err := d.LoadCodeObject(kernels.Blit)
	if err != nil {
		return nil, err
	}
	symbols := map[string]string{"decode": "engineILb1ELi0ELb1ELb0ELb1ELb1", "prefill": "engineILb0ELi0ELb0ELb1", "blit": "blit"}
	for n := 1; n <= 8; n++ {
		if n == 1 {
			symbols["short1"] = "engineILb1ELi0ELb1ELb0ELb0ELb0"
		} else {
			symbols[fmt.Sprintf("short%d", n)] = fmt.Sprintf("engineILb0ELi%dELb1ELb0ELb0ELb0", n)
		}
	}
	for k, v := range draftSymbols() {
		symbols[k] = v
	}
	var scratch uint32
	for name, sym := range symbols {
		prog := target
		if name == "prefill" {
			prog = pre
		}
		if name == "blit" {
			prog = blit
		}
		k, err := prog.KernelWithScratch(sym)
		if err != nil {
			return nil, err
		}
		e.kernels[name] = k
		scratch = max(scratch, k.PrivateSize)
	}
	e.q, err = d.NewQueueWithScratch(scratch)
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			e.Close()
		}
	}()
	e.signal = e.q.NewSignal()
	alloc := func(dst **kfd.Buffer, n uint64, kind kfd.Kind) error {
		b, err := d.Alloc(n, kind)
		*dst = b
		return err
	}
	for _, a := range []struct {
		b **kfd.Buffer
		n uint64
		k kfd.Kind
	}{{&e.stage, 16 << 20, kfd.GTT}, {&e.metadata, uint64(p.Chunk)*12 + 32, kfd.GTT}, {&e.deviceMetadata, uint64(p.Chunk)*12 + 32, kfd.VRAM}, {&e.out, max(uint64(p.Chunk*hidden), uint64(8*(vocab+hidden+1))) * 4, kfd.VRAM}, {&e.edges, 7 * 16 * 4, kfd.GTT}, {&e.savedDraft, draftPlanes * savedDraftRows * draftRowBytes, kfd.VRAM}} {
		if err := alloc(a.b, a.n, a.k); err != nil {
			return nil, err
		}
	}
	for i, a := range p.Buffers {
		if a.Size == 0 {
			return nil, fmt.Errorf("empty buffer %d", i)
		}
		kind := kfd.VRAM
		if i == int(p.Slots["winner"][0]) {
			kind = kfd.GTT
		}
		b, err := d.Alloc(a.Size, kind)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", a.Name, err)
		}
		e.buffers = append(e.buffers, b)
		if kind == kfd.GTT {
			e.winner = b
		}
	}
	for name, r := range p.Slots {
		if r[0] >= uint64(len(p.Buffers)) || r[1] >= p.Buffers[r[0]].Size {
			return nil, fmt.Errorf("invalid slot %s", name)
		}
		e.slots[name] = e.buffers[r[0]].VA + r[1]
	}
	e.currentSnapshot = snapshotBuffers{state: e.slots["saved"], features: e.slots["saved_features"]}
	for _, bank := range []*snapshotBuffers{&e.currentSnapshot, &e.parentSnapshot} {
		row, err := d.Alloc((hidden+vocab+1)*4, kfd.VRAM)
		if err != nil {
			return nil, fmt.Errorf("prompt output row: %w", err)
		}
		bank.output = row.VA
	}
	for _, part := range []struct {
		name string
		dst  *uint64
	}{
		{"saved", &e.parentSnapshot.state}, {"saved_features", &e.parentSnapshot.features},
	} {
		slot := p.Slots[part.name]
		extra, err := d.Alloc(p.Buffers[slot[0]].Size-slot[1], kfd.VRAM)
		if err != nil {
			return nil, fmt.Errorf("parent checkpoint %s: %w", part.name, err)
		}
		*part.dst = extra.VA
	}
	patches := map[uint64][][2]uint64{}
	for _, r := range p.Fixups {
		if r[0] >= uint64(len(p.Buffers)) || r[2] >= uint64(len(p.Buffers)) || p.Buffers[r[0]].Size < 8 || r[1] > p.Buffers[r[0]].Size-8 || r[1]%8 != 0 || r[3] >= p.Buffers[r[2]].Size {
			return nil, fmt.Errorf("bad program relocation")
		}
		patches[r[0]] = append(patches[r[0]], [2]uint64{r[1], e.buffers[r[2]].VA + r[3]})
	}
	f, err := os.Open(filepath.Join(dir, "tensors.bin"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	for i, a := range p.Buffers {
		if a.File == nil {
			continue
		}
		if *a.File < 0 {
			return nil, fmt.Errorf("invalid offset for %s", a.Name)
		}
		for at := uint64(0); at < a.Size; {
			n := min(e.stage.Size, a.Size-at)
			b := e.stage.Bytes()[:n]
			if _, err = io.ReadFull(io.NewSectionReader(f, *a.File+int64(at), int64(n)), b); err != nil {
				return nil, fmt.Errorf("%s: %w", a.Name, err)
			}
			for _, fix := range patches[uint64(i)] {
				if fix[0] >= at && fix[0] < at+n {
					binary.LittleEndian.PutUint64(b[fix[0]-at:], fix[1])
				}
			}
			e.copy(e.stage.VA, e.buffers[i].VA+at, n)
			if err = e.wait(); err != nil {
				return nil, err
			}
			at += n
		}
	}
	// Only dispatch barriers require initialization. Model tensors are produced by
	// the first prompt before use. Never depend on the initial contents of VRAM.
	clear(e.stage.Bytes()[:4096])
	for name, size := range map[string]uint64{"decode_flags": 480, "prefill_counter": 8, "draft.context_counter": 8, "draft.selector_counter": 4} {
		e.copy(e.stage.VA, e.slots[name], size)
	}
	if err = e.wait(); err != nil {
		return nil, err
	}
	// Use interruptible waits for bulk prompts. Short speculative rounds
	// keep the latency of the polling signal on the token delivery path.
	e.prefillSignal, err = e.q.EventSignal()
	if err != nil {
		log.Printf("KFD prefill completion event unavailable, using polling: %v", err)
		e.prefillSignal = e.signal
	}
	ok = true
	return e, nil
}

func (e *Engine) Close() error { return e.q.Destroy() }
func (e *Engine) Context() int { return e.p.Context }
func (e *Engine) wait() error {
	return e.waitOn(e.signal)
}

func (e *Engine) waitOn(s *kfd.Signal) error {
	s.Reset()
	e.q.SubmitBarrier(s, kfd.ScopeAgent)
	// The release verifier takes 22–55 ms across its supported contexts.
	// Sleeping after 20 ms can delay every verified block by a scheduler tick.
	return e.q.WaitWithSpin(s, 2*time.Minute, 60*time.Millisecond)
}
func (e *Engine) dispatch(name string, x, y, block int, args unsafe.Pointer, size uintptr) {
	e.q.Submit(&kfd.Dispatch{Kernel: e.kernels[name], Grid: [3]uint32{uint32(x * block), uint32(y), 1}, Block: [3]uint16{uint16(block), 1, 1}, Args: args, ArgSize: size, Acquire: kfd.ScopeAgent, Release: kfd.ScopeAgent})
}
func (e *Engine) copy(src, dst, n uint64) {
	if n == 0 {
		return
	}
	a := [3]uint64{src, dst, n}
	e.dispatch("blit", int((n+4095)/4096), 1, 256, unsafe.Pointer(&a), 24)
}

type targetArgs struct {
	Program                                                               uint64
	Count, Rows                                                           int32
	IDs, Positions, Output, Barrier, Trace, Next, Head, Winners, Selected uint64
}

func (e *Engine) dispatchShort(name string, a targetArgs) {
	a.Barrier = e.slots["decode_flags"] + uint64(e.bank*240)
	e.bank ^= 1
	a.Next = e.slots["decode_flags"] + uint64(e.bank*240)
	e.dispatch(name, 60, 1, 256, unsafe.Pointer(&a), unsafe.Sizeof(a))
}

// Mirror this range of the packed logits and winners in host staging. The
// blit uses 16-byte lanes, while one vocabulary row ends on an 8-byte offset.
func (e *Engine) copyVerifyBytes(rows int, first, end uint64) {
	offset := first &^ 15
	scores := e.out.VA + uint64(rows*hidden*4)
	e.copy(scores+offset, e.stage.VA+offset, end-offset)
}

// A scored verifier writes all FP32 logits in VRAM, followed by greedy
// winners through the first correction. Only the first row is always needed.
func (e *Engine) stageVerifyWindow(winners []int32, first int) (int, error) {
	end := len(winners)
	if first == 0 {
		if rejectedTail := slices.Index(winners[1:], int32(-1)); rejectedTail >= 0 {
			end = 1 + rejectedTail
		}
		first = 1 // target already transferred the first row and the winners
	}
	if first < end {
		e.copyVerifyBytes(len(winners), uint64(first*vocab*4), uint64(end*vocab*4))
		return end, e.wait()
	}
	return end, nil
}

func (e *Engine) target(prog string, ids []int32, start int, history bool, promptOutput uint64) (int32, error) {
	n := len(ids)
	// Keep the IDs and positions read throughout the resident grid in local VRAM.
	posOffset := uint64((n*4 + 15) &^ 15)
	copy(unsafe.Slice((*int32)(e.metadata.Ptr()), n), ids)
	positions := unsafe.Slice((*int64)(unsafe.Add(e.metadata.Ptr(), posOffset)), n)
	for i := range positions {
		positions[i] = int64(start + i)
	}
	e.copy(e.metadata.VA, e.deviceMetadata.VA, posOffset+uint64(n*8))
	a := targetArgs{Rows: int32(n), IDs: e.deviceMetadata.VA, Positions: e.deviceMetadata.VA + posOffset, Output: e.out.VA}
	bulk := prog == "main" && n >= 32
	if prog == "main" && !bulk {
		// The compact grid requires 32 real rows. Submit shorter prompts
		// through the verifier backbone on the same ordered queue. Each
		// group shares the KV and feature rings with the one that follows.
		a.Program, a.Count = e.slots["verify"], int32(e.p.Programs["verify"])
		for n > 8 {
			a.Rows = 8
			e.dispatchShort("short8", a)
			a.IDs += 8 * 4
			a.Positions += 8 * 8
			n -= 8
		}
		a.Rows = int32(n)
		prog = "verify"
		if n == 1 {
			prog = "decode"
		}
	}
	a.Program, a.Count = e.slots[prog], int32(e.p.Programs[prog])
	fusedHead := bulk || prog == "decode" || prog == "greedy"
	if promptOutput != 0 && fusedHead {
		a.Output = promptOutput
	}
	signal := e.signal
	if bulk {
		a.Barrier = e.slots["prefill_counter"]
		if history {
			a.Count = int32(e.p.HistoryCount)
			a.Output = 0
		} else {
			a.Head = e.slots["decode"] + uint64(e.p.Programs["decode"]-1)*96
			a.Winners = e.slots["prefill_winners"]
		}
		e.dispatch("prefill", e.p.PrefillGrid, 1, 256, unsafe.Pointer(&a), unsafe.Sizeof(a))
		signal = e.prefillSignal
	} else {
		name := fmt.Sprintf("short%d", n)
		if prog == "greedy" || prog == "decode" {
			name = "decode"
		}
		if prog == "block_verify" && !e.scores {
			a.Selected = e.winner.VA
		}
		e.dispatchShort(name, a)
	}
	if prog == "block_verify" && e.scores {
		// The full verifier writes contiguous hidden rows, then FP32 logits,
		// then the accepted greedy prefix and its correction or bonus token.
		winners := uint64(n * vocab * 4)
		e.copyVerifyBytes(n, winners, winners+uint64(n*4))
		e.copyVerifyBytes(n, 0, vocab*4)
	}
	if history || prog == "block_verify" {
		return 0, e.waitOn(signal)
	}
	if fusedHead {
		if e.scores {
			e.copy(a.Output+hidden*4, e.stage.VA, vocab*4)
		}
		if err := e.waitOn(signal); err != nil {
			return 0, err
		}
		return *(*int32)(e.winner.Ptr()), nil
	}
	// The small prefill returns hidden rows. Apply the release language-model
	// head only to its last row, then transfer the logits for greedy selection.
	h := e.out.VA + uint64((n-1)*hidden*4)
	b := targetArgs{Program: e.slots["lm"], Count: int32(e.p.Programs["lm"]), Rows: 1, IDs: h, Output: e.stage.VA}
	e.dispatchShort("short1", b)
	if promptOutput != 0 {
		e.copy(e.stage.VA, promptOutput+hidden*4, vocab*4)
	}
	if err := e.wait(); err != nil {
		return 0, err
	}
	scores := unsafe.Slice((*float32)(e.stage.Ptr()), vocab)
	best := 0
	for i, s := range scores {
		if s > scores[best] {
			best = i
		}
	}
	return int32(best), nil
}
