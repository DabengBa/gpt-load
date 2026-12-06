package bifrost

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/maximhq/bifrost/core/providers/gemini"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestGeminiThinkingPresenceConverted(t *testing.T) {
	for _, tc := range []struct {
		name, field string
		present     bool
		value       int64
	}{
		{"omitted", "", false, 0},
		{"null", `,"thoughtsTokenCount":null`, false, 0},
		{"zero", `,"thoughtsTokenCount":0`, true, 0},
		{"positive", `,"thoughtsTokenCount":3`, true, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var metadata gemini.GenerateContentResponseUsageMetadata
			if err := json.Unmarshal([]byte(`{"promptTokenCount":10,"candidatesTokenCount":5`+tc.field+`}`), &metadata); err != nil {
				t.Fatal(err)
			}
			var missing gemini.GenerateContentResponseUsageMetadata
			if err := json.Unmarshal([]byte(`{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}`), &missing); err != nil {
				t.Fatal(err)
			}
			for _, source := range []*schemas.BifrostLLMUsage{
				gemini.ConvertGeminiUsageMetadataToResponsesUsage(&metadata).ToBifrostLLMUsage(),
				gemini.ConvertGeminiUsageMetadataToChatUsage(&metadata),
			} {
				merged := schemas.MergeBifrostLLMUsage(gemini.ConvertGeminiUsageMetadataToChatUsage(&missing), source)
				evidence, err := billedUsageEvidence(merged)
				if err != nil {
					t.Fatal(err)
				}
				assertThinking(t, evidence, tc.present, tc.value, 7+tc.value)
			}
		})
	}
}

func TestRealSDKGeminiThinkingPresence(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tc := range []struct {
			name, field string
			present     bool
			value       int64
		}{
			{"omitted", "", false, 0},
			{"zero", `,"thoughtsTokenCount":0`, true, 0},
			{"positive", `,"thoughtsTokenCount":3`, true, 3},
		} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, tc.name), func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body := fmt.Sprintf(`{"responseId":"response","modelVersion":"gemini-test","candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":%d%s}}`, 15+tc.value, tc.field)
					if stream {
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = fmt.Fprintf(w, "data: %s\n\n", body)
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, body)
				}))
				t.Cleanup(server.Close)
				runtime := newProtocolTestRuntime(t, testRuntimeOptions{allowPrivateNetwork: true, geminiBaseURL: server.URL + "/v1beta"})
				spec := convertedSpec(t, channel.Gemini, protocol.OpenAIResponses, execution.OperationResponsesCreate, "/v1/responses", []byte(fmt.Sprintf(`{"model":"client-model","input":"hello","stream":%t}`, stream)))
				if stream {
					result := runtime.ExecuteStream(t.Context(), spec, func(execution.StreamEvent) error { return nil })
					if result.Error != nil {
						t.Fatalf("stream error: %+v", result.Error)
					}
					assertThinking(t, result.Usage, tc.present, tc.value, 5+tc.value)
					return
				}
				result := runtime.Execute(t.Context(), spec)
				if result.Error != nil {
					t.Fatalf("request error: %+v", result.Error)
				}
				assertThinking(t, result.Usage, tc.present, tc.value, 5+tc.value)
			})
		}
	}
}

func assertThinking(t *testing.T, evidence *execution.UsageEvidence, present bool, thinking, output int64) {
	t.Helper()
	if evidence == nil || evidence.Normalized.Tokens.ThinkingPresent != present || evidence.Normalized.Tokens.Thinking != thinking || evidence.Normalized.Tokens.Output != output {
		t.Fatalf("usage = %+v, want thinking=%d (present=%t), output=%d", evidence, thinking, present, output)
	}
}

func TestBilledUsageEvidencePreservesReasoningTokens(t *testing.T) {
	t.Parallel()

	reasoning := 12
	source := &schemas.BifrostLLMUsage{
		PromptTokens:     100,
		CompletionTokens: 30,
		TotalTokens:      130,
		CompletionTokensDetails: &schemas.ChatCompletionTokensDetails{
			ReasoningTokens: reasoning,
		},
	}
	evidence, err := billedUsageEvidence(source)
	if err != nil {
		t.Fatal(err)
	}
	if evidence == nil || !evidence.Normalized.Tokens.ThinkingPresent || evidence.Normalized.Tokens.Thinking != int64(reasoning) {
		t.Fatalf("billed evidence thinking = %+v, want %d", evidence, reasoning)
	}
	if evidence.Normalized.Tokens.Output != 30 {
		t.Fatalf("billed evidence output = %d, want 30", evidence.Normalized.Tokens.Output)
	}
}
