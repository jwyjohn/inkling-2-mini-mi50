package server

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"inkling-2-mini/internal/ojson"
)

var functionName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

type chatTools struct {
	specs      []ojson.Value
	names      map[string]bool
	required   bool
	forcedName string
	parallel   bool
}

// requestTools reads OpenAI tool definitions and constructs the specs used by the Inkling template.
func requestTools(o *ojson.Object) (chatTools, error) {
	t := chatTools{parallel: boolOf(o, "parallel_tool_calls", true)}
	raw, _ := o.Get("tools")
	if raw != nil {
		list, ok := raw.([]ojson.Value)
		if !ok {
			return t, fmt.Errorf("tools must be an array")
		}
		t.names = make(map[string]bool, len(list))
		for i, v := range list {
			obj, ok := v.(*ojson.Object)
			if !ok {
				return t, fmt.Errorf("tools[%d] must be an object", i)
			}
			if kind, ok := obj.Get("type"); ok && kind != "function" {
				return t, fmt.Errorf("tools[%d] must have type function", i)
			}
			fn := obj
			if _, ok := obj.Get("function"); ok {
				fn = obj.Obj("function")
			}
			name := fn.Str("name")
			if !functionName.MatchString(name) || t.names[name] {
				return t, fmt.Errorf("invalid or duplicate tool name %q", name)
			}
			params := fn.Obj("parameters")
			if p, _ := fn.Get("parameters"); p != nil && params == nil {
				return t, fmt.Errorf("tool %q parameters must be an object", name)
			}
			if params == nil {
				params = ojson.NewObject()
			}
			if desc, _ := fn.Get("description"); desc != nil {
				if _, ok := desc.(string); !ok {
					return t, fmt.Errorf("tool %q description must be a string", name)
				}
			}
			spec := ojson.NewObject()
			spec.Set("name", name)
			spec.Set("description", fn.Str("description"))
			spec.Set("parameters", params)
			spec.Set("type", "function")
			t.specs = append(t.specs, spec)
			t.names[name] = true
		}
	}
	choice, _ := o.Get("tool_choice")
	switch x := choice.(type) {
	case nil:
	case string:
		switch x {
		case "auto":
		case "none":
			t.specs = nil
			t.names = nil
		case "required":
			t.required = true
		default:
			return t, fmt.Errorf("unsupported tool_choice %q", x)
		}
	case *ojson.Object:
		name := x.Obj("function").Str("name")
		if x.Str("type") != "function" || !t.names[name] {
			return t, fmt.Errorf("tool_choice must name a declared function")
		}
		t.required = true
		t.forcedName = name
	default:
		return t, fmt.Errorf("invalid tool_choice")
	}
	if t.required && len(t.specs) == 0 {
		return t, fmt.Errorf("tool_choice requires at least one tool")
	}
	if t.required && len(t.specs) == 1 {
		t.forcedName = t.specs[0].(*ojson.Object).Str("name")
	}
	return t, nil
}

// A required call starts inside the model's invocation frame. The parser receives
// the same JSON prefix so that generated tokens can complete the envelope.
func (t chatTools) callPrefix() string {
	if !t.required {
		return ""
	}
	if t.forcedName == "" {
		return `{"name":`
	}
	return `{"name":` + ojson.Compact(t.forcedName, false) + `,"args":`
}

func appendPastCall(buf *strings.Builder, value ojson.Value, assistant string, ids map[string]string) error {
	call, ok := value.(*ojson.Object)
	if !ok {
		return fmt.Errorf("tool_calls entries must be objects")
	}
	fn := call.Obj("function")
	name := fn.Str("name")
	if !functionName.MatchString(name) || assistant != "" && assistant != name {
		return fmt.Errorf("invalid tool call function name %q", name)
	}
	args, _ := fn.Get("arguments")
	if args == nil || args == "" {
		args = ojson.NewObject()
	} else if raw, ok := args.(string); ok {
		if !json.Valid([]byte(raw)) {
			return fmt.Errorf("invalid JSON arguments for %q", name)
		}
		var err error
		args, err = ojson.Parse([]byte(raw))
		if err != nil {
			return fmt.Errorf("arguments for %q: %w", name, err)
		}
	}
	obj, ok := args.(*ojson.Object)
	if !ok {
		return fmt.Errorf("arguments for %q must be an object", name)
	}
	// The template sorts the outer argument keys, preserving key order within each value.
	ordered := ojson.NewObject()
	for _, k := range slices.Sorted(slices.Values(obj.Keys)) {
		ordered.Set(k, obj.Vals[k])
	}
	buf.WriteString("<|message_model|>" + name + "<|content_invoke_tool_json|>")
	buf.WriteString(`{"name":` + ojson.Compact(name, false) + `,"args":` + ojson.Compact(ordered, false) + "}<|end_message|>")
	if id := call.Str("id"); id != "" {
		ids[id] = name
	}
	return nil
}
