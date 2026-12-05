package prepare

import (
	"testing"

	"gpt-load/internal/execution"
	"gpt-load/internal/parameteroverride"
	"gpt-load/internal/protocol"
)

func compileRules(t *testing.T, value any) parameteroverride.Rules {
	t.Helper()
	rules, err := parameteroverride.Compile(value)
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	return rules
}

func TestRequestUsesOptionsAndAppliesRules(t *testing.T) {
	t.Parallel()
	body, configured, overridden, applied, err := Request(RequestOptions{
		Rules: compileRules(t, []map[string]any{{
			"match": map[string]any{"protocol": "openai-completions"},
			"set":   map[string]any{"temperature": 0.25},
		}}),
		Client:      protocol.OpenAICompletions,
		Operation:   execution.OperationChatCompletion,
		Model:       "gpt-test",
		Body:        []byte(`{"temperature":0.7}`),
		EntryEffort: "",
	})
	if err != nil {
		t.Fatalf("Request() error = %v", err)
	}
	if !applied {
		t.Fatal("Request() applied = false, want true")
	}
	if overridden {
		t.Fatal("Request() overridden = true, want false")
	}
	if len(configured) != 1 || configured[0] != "temperature" {
		t.Fatalf("Request() configured = %v, want [temperature]", configured)
	}
	if string(body) != `{"temperature":0.25}` {
		t.Fatalf("Request() body = %s, want temperature override", body)
	}
}
