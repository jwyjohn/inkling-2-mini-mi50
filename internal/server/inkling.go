package server

import (
	"fmt"
	"strconv"
	"strings"

	"inkling-2-mini/internal/ojson"
)

func renderChat(o *ojson.Object, tools chatTools) (string, error) {
	messages := o.Arr("messages")
	if len(messages) == 0 {
		return "", fmt.Errorf("messages is required")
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
				return "", fmt.Errorf("unknown reasoning effort %q", x)
			}
		case ojson.Number:
			f, err := strconv.ParseFloat(string(x), 64)
			if err != nil || f < 0 || f > .99 {
				return "", fmt.Errorf("invalid reasoning effort")
			}
			effort = strconv.FormatFloat(f, 'f', -1, 64)
		default:
			return "", fmt.Errorf("invalid reasoning effort")
		}
	}
	var buf strings.Builder
	if len(tools.specs) > 0 {
		buf.WriteString("<|message_system|>tool_declare<|content_xml|>")
		buf.WriteString(ojson.Compact(tools.specs, true))
		buf.WriteString("<|end_message|>")
	}
	callNames := make(map[string]string)
	emitted := false
	writeEffort := func() {
		buf.WriteString("<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>")
		emitted = true
	}
	roles := map[string]string{"system": "<|message_system|>", "user": "<|message_user|>", "assistant": "<|message_model|>", "tool": "<|message_tool|>"}
	for _, v := range messages {
		m, ok := v.(*ojson.Object)
		if !ok {
			return "", fmt.Errorf("invalid message")
		}
		role := m.Str("role")
		prefix, valid := roles[role]
		if !valid {
			return "", fmt.Errorf("unknown message role %q", role)
		}
		if role != "system" && !emitted {
			writeEffort()
		}
		calls := m.Arr("tool_calls")
		if raw, _ := m.Get("tool_calls"); raw != nil && (calls == nil || role != "assistant") {
			return "", fmt.Errorf("tool_calls must be an array on an assistant message")
		}
		if role == "tool" {
			name := m.Str("name")
			if name == "" {
				if id := m.Str("tool_call_id"); id != "" {
					name = callNames[id]
					if name == "" {
						return "", fmt.Errorf("unknown tool_call_id %q", id)
					}
				}
			}
			prefix += name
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
			if x != "" || role != "assistant" || (reasoning == "" && len(calls) == 0) {
				write("<|content_text|>", x)
			}
		case []ojson.Value:
			for _, part := range x {
				switch v := part.(type) {
				case string:
					write("<|content_text|>", v)
				case *ojson.Object:
					if kind := v.Str("type"); kind != "" && kind != "text" && kind != "input_text" {
						return "", fmt.Errorf("unsupported content part %s", kind)
					}
					write("<|content_text|>", v.Str("text"))
				default:
					return "", fmt.Errorf("invalid content")
				}
			}
		case nil:
		default:
			return "", fmt.Errorf("invalid content")
		}
		if role == "assistant" {
			for _, call := range calls {
				if err := appendPastCall(&buf, call, m.Str("name"), callNames); err != nil {
					return "", err
				}
			}
			buf.WriteString("<|content_model_end_sampling|>")
		}
	}
	if !emitted {
		writeEffort()
	}
	if tools.required {
		buf.WriteString("<|message_model|>" + tools.forcedName + "<|content_invoke_tool_json|>" + tools.callPrefix())
	}
	return buf.String(), nil
}
