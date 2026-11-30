package server

import (
	"encoding/json"
	"fmt"
	"strings"

	"inkling-2-mini/internal/tokenizer"
)

type functionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
}

type chatPart struct {
	field string
	text  string
	call  *toolCall
}

type chatOutput struct {
	tok   *tokenizer.Tokenizer
	track *textTracker
	tools chatTools
	field string
	body  strings.Builder
	calls []toolCall
	err   error
}

func newChatOutput(tok *tokenizer.Tokenizer, opts *genOptions, tools chatTools) *chatOutput {
	p := &chatOutput{tok: tok, track: newTextTracker(tok, opts), tools: tools, field: "content"}
	if tools.required {
		p.field = "tool_calls"
		p.body.WriteString(tools.callPrefix())
	}
	return p
}

// Complete and validate the invocation before making it available to the client.
// Streaming and non-streaming clients receive the same call, including its arguments.
func (p *chatOutput) endCall() chatPart {
	defer p.body.Reset()
	if len(p.tools.names) == 0 || !p.tools.parallel && len(p.calls) > 0 {
		return chatPart{}
	}
	var envelope struct {
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	}
	if err := json.Unmarshal([]byte(p.body.String()), &envelope); err != nil || len(envelope.Args) == 0 || envelope.Args[0] != '{' {
		p.err = fmt.Errorf("model returned invalid tool call JSON")
		return chatPart{}
	}
	if !p.tools.names[envelope.Name] || p.tools.forcedName != "" && envelope.Name != p.tools.forcedName {
		p.err = fmt.Errorf("model returned an unexpected tool name %q", envelope.Name)
		return chatPart{}
	}
	call := toolCall{ID: newID("call_"), Type: "function", Function: functionCall{Name: envelope.Name, Arguments: string(envelope.Args)}}
	p.calls = append(p.calls, call)
	return chatPart{call: &call}
}

func (p *chatOutput) push(id int32) chatPart {
	if p.err != nil || p.track.hit != "" {
		return chatPart{}
	}
	if !p.tok.IsSpecial(id) {
		switch p.field {
		case "header":
			return chatPart{}
		case "tool_calls":
			p.body.WriteString(p.track.push(id))
			return chatPart{}
		default:
			return chatPart{field: p.field, text: p.track.push(id)}
		}
	}
	marker := string(p.tok.TokenBytes(id))
	next := "content"
	switch marker {
	case "<|message_model|>":
		next = "header"
	case "<|content_thinking|>":
		next = "reasoning"
	case "<|content_invoke_tool_json|>":
		next = "tool_calls"
	case "<|end_message|>", "<|content_model_end_sampling|>", "<|content_text|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>":
	default:
		return chatPart{}
	}
	var part chatPart
	if p.field == "tool_calls" {
		if marker == "<|end_message|>" || marker == "<|content_model_end_sampling|>" {
			p.body.WriteString(p.track.flush())
			part = p.endCall()
		} else {
			p.err = fmt.Errorf("model interrupted a tool call before its end")
		}
	} else {
		part = p.flush()
	}
	p.field = next
	return part
}

func (p *chatOutput) flush() chatPart {
	if p.field == "content" || p.field == "reasoning" {
		return chatPart{field: p.field, text: p.track.flush()}
	}
	return chatPart{}
}
