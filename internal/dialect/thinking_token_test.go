package dialect

import (
	"testing"

	"gpt-load/internal/usage"
)

func assertThinking(t *testing.T, result usage.Result, want *int64) {
	t.Helper()
	if want == nil {
		if result.Tokens.ThinkingPresent || result.Tokens.Thinking != 0 {
			t.Fatalf("Thinking = %d present=%t, want unknown", result.Tokens.Thinking, result.Tokens.ThinkingPresent)
		}
		return
	}
	if !result.Tokens.ThinkingPresent || result.Tokens.Thinking != *want {
		t.Fatalf("Thinking = %d present=%t, want %d", result.Tokens.Thinking, result.Tokens.ThinkingPresent, *want)
	}
}

func TestThinkingTokenFromUpstreamProviders(t *testing.T) {
	t.Parallel()

	twelve := int64(12)
	five := int64(5)
	for _, tt := range []struct {
		name      string
		extractor UsageExtractor
		body      string
		want      usage.Tokens
		thinking  *int64
	}{
		{
			name:      "openai chat",
			extractor: NewOpenAI(),
			body:      `{"usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"completion_tokens_details":{"reasoning_tokens":12}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  &twelve,
		},
		{
			name:      "openai responses",
			extractor: NewOpenAIResponses(),
			body:      `{"usage":{"input_tokens":100,"output_tokens":30,"total_tokens":130,"output_tokens_details":{"reasoning_tokens":12}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  &twelve,
		},
		{
			name:      "openai chat missing reasoning",
			extractor: NewOpenAI(),
			body:      `{"usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
		},
		{
			name:      "openai zero",
			extractor: NewOpenAI(),
			body:      `{"usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"completion_tokens_details":{"reasoning_tokens":0}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  func() *int64 { v := int64(0); return &v }(),
		},
		{
			name:      "responses zero",
			extractor: NewOpenAIResponses(),
			body:      `{"usage":{"input_tokens":100,"output_tokens":30,"total_tokens":130,"output_tokens_details":{"reasoning_tokens":0}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  func() *int64 { v := int64(0); return &v }(),
		},
		{
			name:      "gemini zero",
			extractor: NewGemini(),
			body:      `{"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":30,"totalTokenCount":130,"thoughtsTokenCount":0}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  func() *int64 { v := int64(0); return &v }(),
		},
		{
			name:      "anthropic zero",
			extractor: NewAnthropic(),
			body:      `{"usage":{"input_tokens":100,"output_tokens":30,"output_tokens_details":{"thinking_tokens":0}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  func() *int64 { v := int64(0); return &v }(),
		},
		{
			name:      "gemini thoughts",
			extractor: NewGemini(),
			body:      `{"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":25,"thoughtsTokenCount":5,"totalTokenCount":130}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  &five,
		},
		{
			name:      "anthropic thinking",
			extractor: NewAnthropic(),
			body:      `{"usage":{"input_tokens":100,"output_tokens":30,"output_tokens_details":{"thinking_tokens":12}}}`,
			want:      usage.Tokens{UncachedInput: 100, Output: 30},
			thinking:  &twelve,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := tt.extractor.ExtractUsage([]byte(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			if result.Tokens.UncachedInput != tt.want.UncachedInput || result.Tokens.Output != tt.want.Output {
				t.Fatalf("tokens = %+v, want %+v", result.Tokens, tt.want)
			}
			assertThinking(t, result, tt.thinking)
		})
	}
}

func TestThinkingTokenInvalidValuesAreNotTrusted(t *testing.T) {
	t.Parallel()

	for _, tt := range []struct {
		name      string
		extractor UsageExtractor
		body      string
	}{
		{name: "negative openai", extractor: NewOpenAI(), body: `{"usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"completion_tokens_details":{"reasoning_tokens":-1}}}`},
		{name: "negative anthropic", extractor: NewAnthropic(), body: `{"usage":{"input_tokens":100,"output_tokens":30,"output_tokens_details":{"thinking_tokens":-1}}}`},
		{name: "thinking above output", extractor: NewOpenAI(), body: `{"usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"completion_tokens_details":{"reasoning_tokens":31}}}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := tt.extractor.ExtractUsage([]byte(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			assertThinking(t, result, nil)
			if result.Tokens.Output != 30 {
				t.Fatalf("Output = %d, want 30", result.Tokens.Output)
			}
		})
	}
}
