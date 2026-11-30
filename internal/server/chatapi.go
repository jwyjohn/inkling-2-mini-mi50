package server

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"inkling-2-mini/internal/model"
)

func (s *Server) tokenize(w http.ResponseWriter, r *http.Request) {
	o, err := readBody(w, r)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	var ids []int32
	if _, hasMsgs := o.Get("messages"); hasMsgs {
		ids, err = s.chatPrompt(o)
	} else {
		ids, err = s.promptTokens(o)
	}
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	if ids == nil {
		ids = []int32{}
	}
	writeJSON(w, 200, map[string]any{"count": len(ids), "max_model_len": s.MaxContext, "tokens": ids, "token_strs": nil})
}

func (s *Server) detokenize(w http.ResponseWriter, r *http.Request) {
	o, err := readBody(w, r)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	v, _ := o.Get("tokens")
	ids, ok := tokensOf(v)
	if !ok {
		writeError(w, 400, "tokens must be a list of token ids")
		return
	}
	writeJSON(w, 200, map[string]any{"prompt": s.Tok.Decode(ids, false)})
}

type chatTokenLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int   `json:"bytes"`
}

type chatContentLogprob struct {
	Token       string             `json:"token"`
	Logprob     float64            `json:"logprob"`
	Bytes       []int              `json:"bytes"`
	TopLogprobs []chatTokenLogprob `json:"top_logprobs"`
}

func (s *Server) chatLogprob(st model.Step, g *genOptions) chatContentLogprob {
	bytesOf := func(id int32) []int {
		raw := s.Tok.TokenBytes(id)
		out := make([]int, len(raw))
		for i, b := range raw {
			out[i] = int(b)
		}
		return out
	}
	e := chatContentLogprob{Token: s.tokenName(st.Token, g), Logprob: safeFloat(st.LogProb), Bytes: bytesOf(st.Token), TopLogprobs: []chatTokenLogprob{}}
	for _, t := range st.Top {
		e.TopLogprobs = append(e.TopLogprobs, chatTokenLogprob{s.tokenName(t.Token, g), safeFloat(t.Value), bytesOf(t.Token)})
	}
	return e
}

func (s *Server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	o, err := readBody(w, r)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	prompt, err := s.chatPrompt(o)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	g, err := s.parseOptions(o, len(prompt))
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	if boolOf(o, "logprobs", false) {
		g.logprobs, _ = intOf(o, "top_logprobs")
	}
	id := newID("chatcmpl-")
	created := time.Now().Unix()
	j := s.submit(r, g.request(prompt))
	track := newTextTracker(s.Tok, g)

	inklingThought := false
	push := func(id int32) string {
		if s.Tok.IsSpecial(id) {
			switch string(s.Tok.TokenBytes(id)) {
			case "<|content_thinking|>":
				inklingThought = true
				return ""
			case "<|end_message|>":
				if inklingThought {
					inklingThought = false
					return ""
				}
			}
			return ""
		}
		return track.push(id)
	}
	if !g.stream {
		var reasoning, content strings.Builder
		var ids []int32
		var lps []chatContentLogprob
		write := func(text string) {
			if inklingThought {
				reasoning.WriteString(text)
			} else {
				content.WriteString(text)
			}
		}
		for st := range j.steps {
			ids = append(ids, st.Token)
			if g.logprobs >= 0 {
				lps = append(lps, s.chatLogprob(st, g))
			}
			write(push(st.Token))
			if track.hit != "" {
				j.cancel.Store(true)
			}
		}
		write(track.flush())
		result := <-j.done
		if result.err != nil {
			writeError(w, 500, result.err.Error())
			return
		}
		reason, stopReason := s.finishReason(result.res, track.hit != "")
		if track.hit != "" {
			stopReason = track.hit
		}
		msg := map[string]any{"role": "assistant", "content": nil, "reasoning": nil}
		if content.Len() > 0 {
			msg["content"] = content.String()
		}
		if reasoning.Len() > 0 {
			msg["reasoning"] = reasoning.String()
		}
		choice := map[string]any{"index": 0, "message": msg, "logprobs": nil, "finish_reason": reason, "stop_reason": stopReason}
		if g.logprobs >= 0 {
			choice["logprobs"] = map[string]any{"content": lps}
		}
		if g.tokenIDs {
			choice["token_ids"] = ids
		}
		resp := map[string]any{"id": id, "object": "chat.completion", "created": created, "model": s.modelID,
			"choices": []any{choice}, "usage": usageOf(len(prompt), len(ids), result.res.CachedTokens)}
		if g.tokenIDs {
			resp["prompt_token_ids"] = prompt
		}
		writeJSON(w, 200, resp)
		return
	}

	f := sseHeaders(w)
	chunkOf := func(choice map[string]any) map[string]any {
		return map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.modelID,
			"choices": []any{choice}}
	}
	send := func(delta map[string]any, finish, stop any, lp any, ids []int32, n int) {
		choice := map[string]any{"index": 0, "delta": delta, "logprobs": lp, "finish_reason": finish, "stop_reason": stop}
		if g.tokenIDs && ids != nil {
			choice["token_ids"] = ids
		}
		chunk := chunkOf(choice)
		if g.continuous {
			chunk["usage"] = usageOf(len(prompt), n, 0)
		}
		if err := sendSSE(w, f, chunk); err != nil {
			j.cancel.Store(true)
		}
	}
	send(map[string]any{"role": "assistant", "content": ""}, nil, nil, nil, nil, 0)
	n := 0
	emit := func(text string, ids []int32, lp any) {
		if text == "" && (ids == nil || (!g.tokenIDs && lp == nil)) {
			return
		}
		field := "content"
		if inklingThought && text != "" {
			field = "reasoning"
		}
		send(map[string]any{field: text}, nil, nil, lp, ids, n)
	}
	for st := range j.steps {
		n++
		text := push(st.Token)
		if track.hit != "" {
			j.cancel.Store(true)
		}
		var lp any
		if g.logprobs >= 0 {
			lp = map[string]any{"content": []chatContentLogprob{s.chatLogprob(st, g)}}
		}
		ids := []int32{st.Token}

		emit(text, ids, lp)
	}
	emit(track.flush(), nil, nil)
	result := <-j.done
	if result.err != nil {
		sendSSE(w, f, map[string]any{"error": map[string]any{"message": result.err.Error(), "code": 500}})
		fmt.Fprint(w, "data: [DONE]\n\n")
		return
	}
	reason, stopReason := s.finishReason(result.res, track.hit != "")
	if track.hit != "" {
		stopReason = track.hit
	}
	send(map[string]any{}, reason, stopReason, nil, nil, n)
	if g.includeUsage {
		sendSSE(w, f, map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.modelID,
			"choices": []any{}, "usage": usageOf(len(prompt), n, result.res.CachedTokens)})
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if f != nil {
		f.Flush()
	}
}
