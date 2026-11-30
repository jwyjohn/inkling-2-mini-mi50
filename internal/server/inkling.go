package server

import (
	"fmt"
	"lfm3-1.7b-mi50/internal/ojson"
	"lfm3-1.7b-mi50/internal/tokenizer"
	"strconv"
	"strings"
)

func NewInkling(e Backend, tok *tokenizer.Tokenizer, context int) *Server {
	tok.UseInklingSplit()
	s := New(e, tok, context)
	s.modelID = "thinkingmachines/Inkling-2-Mini"
	s.eos = 200006
	s.inkling = true
	return s
}

func (s *Server) inklingPrompt(o *ojson.Object) ([]int32, []ojson.Value, bool, error) {
	messages := o.Arr("messages")
	if len(messages) == 0 {
		return nil, nil, false, fmt.Errorf("messages is required")
	}
	if len(o.Arr("tools")) > 0 {
		return nil, nil, false, fmt.Errorf("Inkling chat supports text messages")
	}
	effort := "0.9"
	v, _ := o.Get("reasoning_effort")
	if v == nil || v == "auto" {
		if kw := o.Obj("chat_template_kwargs"); kw != nil {
			v, _ = kw.Get("reasoning_effort")
		} else {
			v = nil
		}
	}
	if v != nil {
		switch x := v.(type) {
		case string:
			levels := map[string]string{"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7", "high": "0.9", "xhigh": "0.99", "max": "0.99"}
			var valid bool
			effort, valid = levels[strings.TrimSpace(x)]
			if !valid {
				return nil, nil, false, fmt.Errorf("unknown reasoning effort %q", x)
			}
		case ojson.Number:
			f, err := strconv.ParseFloat(string(x), 64)
			if err != nil || f < 0 || f > .99 {
				return nil, nil, false, fmt.Errorf("invalid reasoning effort")
			}
			effort = strconv.FormatFloat(f, 'f', -1, 64)
		default:
			return nil, nil, false, fmt.Errorf("invalid reasoning effort")
		}
	}
	var buf strings.Builder
	emitted := false
	writeEffort := func() {
		buf.WriteString("<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>")
		emitted = true
	}
	roles := map[string]string{"system": "<|message_system|>", "user": "<|message_user|>", "assistant": "<|message_model|>"}
	for _, v := range messages {
		m, ok := v.(*ojson.Object)
		if !ok {
			return nil, nil, false, fmt.Errorf("invalid message")
		}
		role := m.Str("role")
		prefix, valid := roles[role]
		if !valid || len(m.Arr("tool_calls")) != 0 {
			return nil, nil, false, fmt.Errorf("Inkling chat supports system, user and assistant text messages")
		}
		if role != "system" && !emitted {
			writeEffort()
		}
		if role == "assistant" {
			prefix += m.Str("name")
		}
		write := func(kind, text string) {
			buf.WriteString(prefix)
			buf.WriteString(kind)
			buf.WriteString(text)
			buf.WriteString("<|end_message|>")
		}
		reasoning := m.Str("reasoning_content")
		if reasoning == "" {
			reasoning = m.Str("reasoning")
		}
		if role == "assistant" && reasoning != "" {
			write("<|content_thinking|>", reasoning)
		}
		c, _ := m.Get("content")
		switch x := c.(type) {
		case string:
			if x != "" || reasoning == "" {
				write("<|content_text|>", x)
			}
		case []ojson.Value:
			for _, part := range x {
				switch v := part.(type) {
				case string:
					write("<|content_text|>", v)
				case *ojson.Object:
					if kind := v.Str("type"); kind != "" && kind != "text" && kind != "input_text" {
						return nil, nil, false, fmt.Errorf("unsupported content part %s", kind)
					}
					write("<|content_text|>", v.Str("text"))
				default:
					return nil, nil, false, fmt.Errorf("invalid content")
				}
			}
		case nil:
		default:
			return nil, nil, false, fmt.Errorf("invalid content")
		}
		if role == "assistant" {
			buf.WriteString("<|content_model_end_sampling|>")
		}
	}
	if !emitted {
		writeEffort()
	}
	return s.Tok.Encode(buf.String()), nil, false, nil
}
