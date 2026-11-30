// Package model defines the generation protocol.
package model

import (
	"inkling-2-mini/internal/sample"
	"time"
)

// Request is one generation.
type Request struct {
	Prompt     []int32
	Params     sample.Params
	Salt       string
	MaxTokens  int
	MinTokens  int
	IgnoreEOS  bool
	StopTokens map[int32]bool
	Seed       *uint64
	Logprobs   int // -1 none; n >= 0 also reports the top n
}

// Step is one generated token handed to the caller.
type Step struct {
	Token   int32
	LogProb float32
	Top     []sample.LogProb
}

// Result summarizes a generation.
type Result struct {
	PromptTokens int
	CachedTokens int
	Output       int
	Stopped      bool // an EOS or stop token ended the output
	StopToken    int32
	PrefillTime  time.Duration
	DecodeTime   time.Duration

	// Speculative rounds of this request: drafts accepted and tokens verified over them.
	Rounds, Accepted, Verified            int
	DraftWindowReused, DraftWindowRows    int // first DFlash2 context window installed in this request
	DraftLatticeHits, DraftLatticeBuilds  int // exact history lookups and new proposer runs
	VerifyScoreRows, VerifyScoreTailReads int // transferred logit rows and reads beyond a greedy correction
}
