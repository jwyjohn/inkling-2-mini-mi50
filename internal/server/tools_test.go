package server

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/ojson"
	"inkling-2-mini/internal/tokenizer"
)

func TestToolHistoryTemplate(t *testing.T) {
	req, err := ojson.Parse([]byte(`{
  "reasoning_effort":"none",
  "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"z":{},"a":{}}}}}],
  "messages":[
   {"role":"user","content":"查订单"},
   {"role":"assistant","content":"","tool_calls":[{"id":"one","type":"function","function":{"name":"lookup","arguments":"{\"z\":2,\"a\":{\"y\":1,\"b\":0}}"}}]},
   {"role":"tool","tool_call_id":"one","content":"完成"}]
 }`))
	if err != nil {
		t.Fatal(err)
	}
	o := req.(*ojson.Object)
	tools, err := requestTools(o)
	if err != nil {
		t.Fatal(err)
	}
	got, err := renderChat(o, tools)
	if err != nil {
		t.Fatal(err)
	}
	want := `<|message_system|>tool_declare<|content_xml|>[{"description":"","name":"lookup","parameters":{"properties":{"a":{},"z":{}},"type":"object"},"type":"function"}]<|end_message|>` +
		"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>查订单<|end_message|>" +
		`<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"a":{"y":1,"b":0},"z":2}}<|end_message|><|content_model_end_sampling|>` +
		"<|message_tool|>lookup<|content_text|>完成<|end_message|>"
	if got != want {
		t.Fatalf("rendered tool history:\n%s\nwant:\n%s", got, want)
	}
}

func TestToolChoice(t *testing.T) {
	for _, tc := range []struct {
		choice, prefix   string
		enabled, invalid bool
	}{
		{`"auto"`, "", true, false}, {`"none"`, "", false, false},
		{`"required"`, `{"name":`, true, false},
		{`{"type":"function","function":{"name":"one"}}`, `{"name":"one","args":`, true, false},
		{`{"type":"function","function":{"name":"missing"}}`, "", false, true},
	} {
		req, err := ojson.Parse([]byte(`{"tools":[{"function":{"name":"one"}},{"function":{"name":"two"}}],"tool_choice":` + tc.choice + `}`))
		if err != nil {
			t.Fatal(err)
		}
		tools, err := requestTools(req.(*ojson.Object))
		if (err != nil) != tc.invalid {
			t.Fatalf("%s: %v", tc.choice, err)
		}
		if err == nil && (tools.callPrefix() != tc.prefix || (len(tools.specs) > 0) != tc.enabled) {
			t.Errorf("choice %s: %+v", tc.choice, tools)
		}
	}
}

func frameTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	vocab := map[string]int{"Ġ": 32}
	for ch := '!'; ch <= '~'; ch++ {
		vocab[string(ch)] = int(ch)
	}
	var added []map[string]any
	for i, mark := range []string{"message_model", "content_invoke_tool_json", "end_message", "content_thinking", "content_text", "content_model_end_sampling"} {
		added = append(added, map[string]any{"id": 128 + i, "content": "<|" + mark + "|>", "special": true})
	}
	raw, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab}, "added_tokens": added})
	if err != nil {
		t.Fatal(err)
	}
	b, err := tokenizer.Compile(raw)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(b)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestToolOutputFrames(t *testing.T) {
	tok := frameTokenizer(t)
	const head = "<|message_model|>lookup<|content_invoke_tool_json|>"
	const args = `{"k":"}"}`
	const call = head + `{"name":"lookup","args":` + args + `}<|end_message|>`
	for _, tc := range []struct {
		name, output, text, reasoning string
		parallel                      bool
		count                         int
		invalid                       bool
	}{
		{"multiple", "<|message_model|><|content_thinking|>plan<|end_message|>" + call + call + "<|message_model|><|content_text|>done<|end_message|>", "done", "plan", true, 2, false},
		{"single", call + call, "", "", false, 1, false},
		{"truncated", head + `{"name":"lookup","args":`, "", "", true, 0, false},
		{"invalid", head + `{"name":"lookup","args":[]}<|end_message|>`, "", "", true, 0, true},
		{"unknown", head + `{"name":"other","args":{}}<|end_message|>`, "", "", true, 0, true},
		{"plain", `{"name":"lookup","args":{}}`, `{"name":"lookup","args":{}}`, "", true, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newChatOutput(tok, &genOptions{}, chatTools{names: map[string]bool{"lookup": true}, parallel: tc.parallel})
			var text, reasoning strings.Builder
			seen := map[string]bool{}
			for _, id := range tok.Encode(tc.output) {
				part := p.push(id)
				if part.field == "reasoning" {
					reasoning.WriteString(part.text)
				} else {
					text.WriteString(part.text)
				}
				if c := part.call; c != nil {
					if c.ID == "" || seen[c.ID] || c.Function.Name != "lookup" || c.Function.Arguments != args {
						t.Fatalf("bad call %+v", c)
					}
					seen[c.ID] = true
				}
			}
			if (p.err != nil) != tc.invalid || len(seen) != tc.count || len(p.calls) != tc.count || text.String() != tc.text || reasoning.String() != tc.reasoning {
				t.Fatalf("calls=%v err=%v text=%q reasoning=%q", p.calls, p.err, text.String(), reasoning.String())
			}
		})
	}
}

type toolReply []int32

func (toolReply) ResetCache() {}
func (reply toolReply) Generate(req *model.Request, emit func(model.Step) bool) (*model.Result, error) {
	for _, id := range reply {
		if !emit(model.Step{Token: id}) {
			break
		}
	}
	return &model.Result{Stopped: true, StopToken: 200006, Output: len(reply), PromptTokens: len(req.Prompt)}, nil
}

func TestNamedToolHTTP(t *testing.T) {
	tok := frameTokenizer(t)
	// The request pre-fills the tool name and the opening of the JSON envelope.
	s := NewInkling(toolReply(tok.Encode(`{"id":2}}<|end_message|><|content_model_end_sampling|>`)), tok, 4096)
	defer close(s.jobs)
	body := `"messages":[{"role":"user","content":"lookup"}],"tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":{"type":"function","function":{"name":"lookup"}}`
	for _, stream := range []string{"true", "false"} {
		w := httptest.NewRecorder()
		r := httptest.NewRequestWithContext(t.Context(), "POST", "/v1/chat/completions", strings.NewReader(`{"stream":`+stream+","+body+"}"))
		s.Handler().ServeHTTP(w, r)
		if w.Code != 200 {
			t.Fatalf("HTTP %d: %s", w.Code, w.Body.String())
		}
		output := w.Body.String()
		if stream == "true" && (!strings.Contains(output, `"index":0`) || !strings.HasSuffix(output, "data: [DONE]\n\n")) {
			t.Fatal(output)
		}
		parts := strings.Split(output, "\n")
		var calls []toolCall
		var finish string
		for _, line := range parts {
			if stream == "true" {
				if !strings.HasPrefix(line, "data: {") {
					continue
				}
				line = strings.TrimPrefix(line, "data: ")
			}
			if line == "" {
				continue
			}
			var response struct {
				Choices []struct {
					Finish  string `json:"finish_reason"`
					Message struct {
						Calls []toolCall `json:"tool_calls"`
					}
					Delta struct {
						Calls []struct {
							Index *int
							toolCall
						} `json:"tool_calls"`
					}
				}
			}
			if err := json.Unmarshal([]byte(line), &response); err != nil {
				t.Fatal(err)
			}
			for _, c := range response.Choices {
				if c.Finish != "" {
					finish = c.Finish
				}
				calls = append(calls, c.Message.Calls...)
				for _, d := range c.Delta.Calls {
					if d.Index == nil || *d.Index != len(calls) {
						t.Fatalf("bad tool index in %s", line)
					}
					calls = append(calls, d.toolCall)
				}
			}
		}
		if finish != "tool_calls" || len(calls) != 1 || calls[0].Type != "function" || calls[0].ID == "" || calls[0].Function.Name != "lookup" || calls[0].Function.Arguments != `{"id":2}` {
			t.Fatalf("stream=%s, result=%s", stream, output)
		}
	}
}
