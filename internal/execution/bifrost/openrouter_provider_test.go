package bifrost

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

const openRouterProviderObject = `{"only":["modal/fp4"],"order":["modal/fp4"],"allow_fallbacks":false}`

var openRouterControlKeys = []string{
	"Provider", "fallback", "fallbacks", "api_key", "Authorization",
	"proxy-authorization", "x-api-key", "x-goog-api-key",
}

func assertOpenRouterWireProvider(t *testing.T, body map[string]any, providerRaw string, preserve bool) {
	t.Helper()
	if preserve {
		var want any
		if err := json.Unmarshal([]byte(providerRaw), &want); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(body["provider"], want) {
			t.Fatalf("provider preferences = %#v, want %#v; body=%#v", body["provider"], want, body)
		}
	} else if _, exists := body["provider"]; exists {
		t.Fatalf("provider control reached upstream: %#v", body["provider"])
	}
	for _, key := range openRouterControlKeys {
		if _, exists := body[key]; exists {
			t.Errorf("control %q reached upstream: %#v", key, body)
		}
	}
}

func receiveWireBody(t *testing.T, wire <-chan []byte) map[string]any {
	t.Helper()
	select {
	case raw := <-wire:
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Fatalf("decode upstream body %s: %v", raw, err)
		}
		return body
	case <-time.After(10 * time.Second):
		t.Fatal("upstream was not called")
		return nil
	}
}

const openRouterChatStreamFixture = "data: {\"id\":\"chat_native\",\"object\":\"chat.completion.chunk\",\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" +
	"data: {\"id\":\"chat_native\",\"object\":\"chat.completion.chunk\",\"model\":\"upstream-model\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1000,\"prompt_tokens_details\":{\"cached_tokens\":900},\"completion_tokens\":3,\"total_tokens\":1003}}\n\n" +
	"data: [DONE]\n\n"

// TestOpenRouterProviderPreferencesNativeWire exercises the real native
// passthrough execution against a simulated provider.
func TestOpenRouterProviderPreferencesNativeWire(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name      string
		channelID channel.ID
		responses bool
		stream    bool
		provider  string
		preserve  bool
	}{
		{"openrouter chat object", channel.OpenRouter, false, false, openRouterProviderObject, true},
		{"openrouter chat object stream", channel.OpenRouter, false, true, openRouterProviderObject, true},
		{"openrouter responses object", channel.OpenRouter, true, false, openRouterProviderObject, true},
		{"openrouter responses object stream", channel.OpenRouter, true, true, openRouterProviderObject, true},
		{"openrouter empty object", channel.OpenRouter, false, false, `{}`, true},
		{"openrouter scalar", channel.OpenRouter, false, false, `"anthropic"`, false},
		{"openrouter null", channel.OpenRouter, true, false, `null`, false},
		{"openrouter array", channel.OpenRouter, false, true, `["modal/fp4"]`, false},
		{"other channel object", channel.DeepSeek, false, false, openRouterProviderObject, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			wire := make(chan []byte, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
					return
				}
				wire <- body
				if test.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					if test.responses {
						_, _ = io.WriteString(w, openAIResponsesStreamFixture)
					} else {
						_, _ = io.WriteString(w, openRouterChatStreamFixture)
					}
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if test.responses {
					_, _ = io.WriteString(w, openAIResponsesConvertedFixture)
				} else {
					writeSuccess(w, "ok")
				}
			}))
			defer server.Close()

			runtime := newTestRuntime(t)
			controls := `"Provider":{"only":["other"]},"fallback":"other","fallbacks":["other"],"api_key":"client-key","Authorization":"client-key"`
			var spec execution.AttemptSpec
			if test.responses {
				spec = openAIResponsesAttempt(t, test.channelID, server.URL+"/api")
				spec.Body = []byte(fmt.Sprintf(
					`{"model":"upstream-model","input":"hello","stream":%t,"provider":%s,%s}`,
					test.stream, test.provider, controls,
				))
			} else {
				spec = openAIChatAttempt(t, test.channelID, server.URL+"/api", "native-key")
				spec.Body = []byte(fmt.Sprintf(
					`{"model":"client-model","messages":[{"role":"user","content":"hello"}],"stream":%t,"provider":%s,%s}`,
					test.stream, test.provider, controls,
				))
			}
			if test.stream {
				result := runtime.ExecuteStream(t.Context(), spec, func(event execution.StreamEvent) error {
					return event.Validate()
				})
				if err := result.Validate(); err != nil || result.Error != nil {
					t.Fatalf("stream result = %+v; validation=%v", result, err)
				}
			} else {
				result := runtime.Execute(t.Context(), spec)
				if err := result.Validate(); err != nil || result.Error != nil {
					t.Fatalf("result = %+v; validation=%v", result, err)
				}
			}
			body := receiveWireBody(t, wire)
			if body["model"] != "upstream-model" || body["stream"] != test.stream {
				t.Fatalf("model/stream changed: %#v", body)
			}
			assertOpenRouterWireProvider(t, body, test.provider, test.preserve)
		})
	}
}

// TestOpenRouterProviderPreferencesConvertedWire exercises Anthropic/Gemini
// clients converted to the OpenRouter Responses wire through real execution.
func TestOpenRouterProviderPreferencesConvertedWire(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name       string
		channelID  channel.ID
		client     protocol.Protocol
		stream     bool
		configured bool
		provider   string
		preserve   bool
	}{
		{"openrouter anthropic object", channel.OpenRouter, protocol.Anthropic, false, false, openRouterProviderObject, true},
		{"openrouter anthropic object stream", channel.OpenRouter, protocol.Anthropic, true, false, openRouterProviderObject, true},
		{"openrouter anthropic configured object", channel.OpenRouter, protocol.Anthropic, false, true, openRouterProviderObject, true},
		{"openrouter gemini object", channel.OpenRouter, protocol.Gemini, false, false, openRouterProviderObject, true},
		{"openrouter anthropic scalar configured", channel.OpenRouter, protocol.Anthropic, false, true, `"anthropic"`, false},
		{"openrouter anthropic null", channel.OpenRouter, protocol.Anthropic, false, false, `null`, false},
		{"other channel anthropic object", channel.OpenAI, protocol.Anthropic, false, false, openRouterProviderObject, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			wire := make(chan []byte, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/responses" {
					t.Errorf("upstream target = %s %s", r.Method, r.URL.Path)
				}
				if r.Header.Get("Authorization") != "Bearer "+testAPIKey {
					t.Errorf("upstream authorization = %q", r.Header.Get("Authorization"))
				}
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
					return
				}
				wire <- body
				if test.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, openAIResponsesStreamFixture)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, openAIResponsesConvertedFixture)
			}))
			defer server.Close()

			runtime := newProtocolTestRuntime(t, testRuntimeOptions{allowPrivateNetwork: true})
			runtime.baseURLs[test.channelID] = server.URL
			controls := `"Provider":{"only":["other"]},"fallback":"other","fallbacks":["other"],"api_key":"client-key","custom_option":true,"top_k":7`
			var spec execution.AttemptSpec
			switch test.client {
			case protocol.Anthropic:
				body := fmt.Sprintf(
					`{"model":"client-model","max_tokens":16,"messages":[{"role":"user","content":"hello"}],"stream":%t,"provider":%s,%s}`,
					test.stream, test.provider, controls,
				)
				spec = convertedSpec(t, test.channelID, protocol.Anthropic, execution.OperationChatCompletion, "/v1/messages", []byte(body))
			default:
				body := fmt.Sprintf(
					`{"contents":[{"role":"user","parts":[{"text":"hello"}]}],"provider":%s,%s}`,
					test.provider, controls,
				)
				spec = convertedSpec(t, test.channelID, protocol.Gemini, execution.OperationChatCompletion, "/v1beta/models/client-model:generateContent", []byte(body))
			}
			spec.UpstreamModel = "anthropic/claude-sonnet-4.6"
			if test.configured {
				spec.ConfiguredParameters = []string{"provider", "custom_option", "top_k"}
			}
			if test.stream {
				result := runtime.ExecuteStream(t.Context(), spec, func(event execution.StreamEvent) error {
					return event.Validate()
				})
				if err := result.Validate(); err != nil || result.Error != nil {
					t.Fatalf("stream result = %+v; validation=%v", result, err)
				}
			} else {
				result := runtime.Execute(t.Context(), spec)
				if err := result.Validate(); err != nil || result.Error != nil {
					t.Fatalf("result = %+v; validation=%v", result, err)
				}
			}
			body := receiveWireBody(t, wire)
			if body["model"] != "anthropic/claude-sonnet-4.6" || (test.stream && body["stream"] != true) {
				t.Fatalf("model/stream changed: %#v", body)
			}
			if test.client == protocol.Anthropic && body["max_output_tokens"] != float64(16) {
				t.Fatalf("converted output limit = %#v", body["max_output_tokens"])
			}
			assertOpenRouterWireProvider(t, body, test.provider, test.preserve)
			for _, key := range []string{"custom_option", "top_k"} {
				if _, exists := body[key]; exists {
					t.Errorf("converted extra %q reached upstream: %#v", key, body)
				}
			}
		})
	}
}

func TestSanitizeNativeOpenRouterProviderObject(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name      string
		channelID string
		protocol  protocol.Protocol
		operation execution.Operation
		provider  string
		preserve  bool
	}{
		{"chat object", string(channel.OpenRouter), protocol.OpenAICompletions, execution.OperationChatCompletion, openRouterProviderObject, true},
		{"responses object", string(channel.OpenRouter), protocol.OpenAIResponses, execution.OperationResponsesCreate, openRouterProviderObject, true},
		{"responses compact object", string(channel.OpenRouter), protocol.OpenAIResponses, execution.OperationResponsesCompact, openRouterProviderObject, false},
		{"chat scalar", string(channel.OpenRouter), protocol.OpenAICompletions, execution.OperationChatCompletion, `"anthropic"`, false},
		{"chat case variant", string(channel.OpenRouter), protocol.OpenAICompletions, execution.OperationChatCompletion, openRouterProviderObject, false},
		{"other channel object", string(channel.Groq), protocol.OpenAICompletions, execution.OperationChatCompletion, openRouterProviderObject, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			providerField := `"provider":` + test.provider
			if test.name == "chat case variant" {
				providerField = `"Provider":` + test.provider
			}
			spec := execution.AttemptSpec{
				ChannelID:      test.channelID,
				ClientProtocol: test.protocol,
				Operation:      test.operation,
				UpstreamModel:  "upstream-model",
				Body: []byte(fmt.Sprintf(
					`{"model":"client-model","input":"hello","messages":[],"stream":false,%s,"Provider":{"only":["other"]},"api_key":"k"}`,
					providerField,
				)),
			}
			body, err := sanitizeNativeRequestBody(spec, false)
			if err != nil {
				t.Fatal(err)
			}
			var object map[string]json.RawMessage
			if err := json.Unmarshal(body, &object); err != nil {
				t.Fatal(err)
			}
			if jsonStringEquals(object["model"], "client-model") {
				t.Fatalf("model was not mapped upstream: %s", body)
			}
			if _, exists := object["Provider"]; exists {
				t.Fatalf("case-variant control reached upstream: %s", body)
			}
			if test.preserve {
				if string(object["provider"]) != test.provider {
					t.Fatalf("provider = %s, want %s", object["provider"], test.provider)
				}
			} else if _, exists := object["provider"]; exists {
				t.Fatalf("provider control reached upstream: %s", body)
			}
			if _, exists := object["api_key"]; exists {
				t.Fatalf("api_key control reached upstream: %s", body)
			}
		})
	}
}

func TestConvertedOpenRouterProviderOverrides(t *testing.T) {
	t.Parallel()

	base := func(channelID channel.ID, provider string, configured []string) execution.AttemptSpec {
		return execution.AttemptSpec{
			ChannelID:            string(channelID),
			RouteMode:            execution.RouteConverted,
			ClientProtocol:       protocol.Anthropic,
			Operation:            execution.OperationChatCompletion,
			UpstreamModel:        "anthropic/claude-sonnet-4.6",
			ConfiguredParameters: configured,
			Body: []byte(fmt.Sprintf(
				`{"model":"client-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"provider":%s,"custom_option":true}`,
				provider,
			)),
		}
	}
	var wantProvider any
	if err := json.Unmarshal([]byte(openRouterProviderObject), &wantProvider); err != nil {
		t.Fatal(err)
	}

	got, err := convertedParameterOverrides(base(channel.OpenRouter, openRouterProviderObject, nil))
	if err != nil || !reflect.DeepEqual(got, map[string]any{"provider": wantProvider}) {
		t.Fatalf("unconfigured OpenRouter provider extras = %#v, error=%v", got, err)
	}
	if got, err := convertedParameterOverrides(base(channel.OpenRouter, `"anthropic"`, nil)); err != nil || len(got) != 0 {
		t.Fatalf("scalar OpenRouter provider extras = %#v, error=%v", got, err)
	}
	if got, err := convertedParameterOverrides(base(channel.OpenAI, openRouterProviderObject, nil)); err != nil || len(got) != 0 {
		t.Fatalf("other-channel provider extras = %#v, error=%v", got, err)
	}

	request, err := buildConvertedResponsesRequest(
		base(channel.OpenRouter, openRouterProviderObject, []string{"custom_option"}),
		schemas.OpenRouter,
	)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(request.Params.ExtraParams, map[string]any{"provider": wantProvider}) {
		t.Fatalf("converted extras = %#v, want provider only", request.Params.ExtraParams)
	}
}

func TestConvertedOpenRouterSDKContextPassthrough(t *testing.T) {
	t.Parallel()

	runtime := &Runtime{}
	for _, test := range []struct {
		name      string
		channelID string
		routeMode execution.RouteMode
		want      bool
	}{
		{"converted openrouter", string(channel.OpenRouter), execution.RouteConverted, true},
		{"native openrouter", string(channel.OpenRouter), execution.RouteNative, false},
		{"converted other", string(channel.OpenAI), execution.RouteConverted, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx := runtime.newSDKContext(context.Background(), execution.AttemptSpec{
				ChannelID: test.channelID, RouteMode: test.routeMode,
			}, schemas.Key{})
			defer ctx.Cancel()
			got, _ := ctx.Value(schemas.BifrostContextKeyPassthroughExtraParams).(bool)
			if got != test.want {
				t.Fatalf("passthrough extra params = %t, want %t", got, test.want)
			}
		})
	}
}
