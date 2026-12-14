package bifrost

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"runtime"
	"runtime/metrics"
	"testing"
	"time"

	providerutils "github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/valyala/fasthttp"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestNativeLargeUnchangedAllocation(t *testing.T) {
	body := append([]byte(`{"model":"m","input":"`), bytes.Repeat([]byte("x"), 1<<20)...)
	body = append(body, []byte(`"}`)...)
	spec := execution.AttemptSpec{Body: body, ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "m"}
	result := testing.AllocsPerRun(5, func() {
		if _, err := sanitizeNativeRequestBody(spec, false); err != nil {
			panic(err)
		}
	})
	if result > 8 {
		t.Fatalf("unchanged allocations = %v, want <= 8", result)
	}
}

func TestNativeDuplicateAndEscapedKeys(t *testing.T) {
	cases := []struct {
		body   string
		stream bool
		want   string
	}{
		{`{"model":"bad","model":"m"}`, false, `"model":"m"`},
		{`{"model":"m","model":"bad"}`, false, `"model":"m"`},
		{`{"\u006dodel":"bad","provider":"x"}`, false, `"model":"m"`},
		{`{"model":"m","stream":true,"stream":false}`, false, `"stream":false`},
	}
	for _, tc := range cases {
		body, err := sanitizeNativeRequestBody(execution.AttemptSpec{Body: []byte(tc.body), ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "m"}, tc.stream)
		if err != nil || !bytes.Contains(body, []byte(tc.want)) {
			t.Fatalf("body %s: got %s, err %v", tc.body, body, err)
		}
		if bytes.Contains(body, []byte(`"provider"`)) {
			t.Fatalf("control retained: %s", body)
		}
	}
}

func TestNativeUnchangedBodyIsShared(t *testing.T) {
	for _, client := range []protocol.Protocol{protocol.OpenAICompletions, protocol.OpenAIResponses, protocol.Gemini} {
		t.Run(string(client), func(t *testing.T) {
			body := []byte(`{"model":"m","input":"hello"}`)
			operation := execution.OperationChatCompletion
			if client == protocol.OpenAIResponses {
				operation = execution.OperationResponsesCreate
			}
			got, err := sanitizeNativeRequestBody(execution.AttemptSpec{Body: body, ClientProtocol: client, Operation: operation, UpstreamModel: "m"}, false)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, body) || &got[0] != &body[0] {
				t.Fatal("unchanged body must be shared read-only")
			}
		})
	}
}

func TestNativeUsageMatchesSequentialRewrite(t *testing.T) {
	for _, input := range []string{
		`{"model":"old","stream_options":{"include_usage":false,"x":1}}`,
		`{"model":"m","stream_options":null,"stream_options":{"x":2}}`,
		`{"model":"m","stream_options":3}`,
		`{"model":"m","stream_options":{"include_usage":false},"provider":"secret"}`,
	} {
		spec := execution.AttemptSpec{Body: []byte(input), ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "m", IncludeUsage: true}
		old, oldErr := sanitizeNativeChatBody(spec, true)
		if oldErr == nil {
			old, oldErr = includeOpenAIStreamUsage(old)
		}
		got, err := sanitizeNativeRequestBody(spec, true)
		if (err == nil) != (oldErr == nil) || !bytes.Equal(old, got) {
			t.Fatalf("input %s: got %s (%v), want %s (%v)", input, got, err, old, oldErr)
		}
	}
}

func TestNativeBodySizeAndProviderCopy(t *testing.T) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		for _, client := range []protocol.Protocol{protocol.OpenAICompletions, protocol.OpenAIResponses, protocol.Gemini} {
			t.Run(fmt.Sprintf("%s/%d", client, size), func(t *testing.T) {
				prefix, suffix := []byte(`{"model":"m","input":"`), []byte(`"}`)
				body := append(bytes.Clone(prefix), bytes.Repeat([]byte("x"), size-len(prefix)-len(suffix))...)
				body = append(body, suffix...)
				original := bytes.Clone(body)
				op := execution.OperationChatCompletion
				if client == protocol.OpenAIResponses {
					op = execution.OperationResponsesCreate
				}
				spec := execution.AttemptSpec{Body: body, ClientProtocol: client, Operation: op, UpstreamModel: "m"}
				got, err := sanitizeNativeRequestBody(spec, false)
				if err != nil || !bytes.Equal(got, original) {
					t.Fatalf("unchanged: %v", err)
				}
				// The OpenAI SDK helper and Anthropic/Gemini SetBody both copy
				// into fasthttp's request before asynchronous transport reads it.
				req := fasthttp.AcquireRequest()
				defer fasthttp.ReleaseRequest(req)
				if client == protocol.OpenAICompletions || client == protocol.OpenAIResponses {
					err = providerutils.SetPassthroughRequestBody(req, &schemas.BifrostPassthroughRequest{Body: got})
				} else {
					req.SetBody(got)
				}
				if err != nil {
					t.Fatal(err)
				}
				body[len(prefix)] = 'y'
				if !bytes.Equal(req.Body(), original) {
					t.Fatal("provider request does not own transport copy")
				}
				body[len(prefix)] = 'x'
				if client != protocol.Gemini {
					spec.UpstreamModel = "new"
					changed, err := sanitizeNativeRequestBody(spec, false)
					if err != nil || !bytes.Contains(changed, []byte(`"model":"new"`)) || !bytes.Equal(body, original) {
						t.Fatalf("model rewrite: %v", err)
					}
					if client == protocol.OpenAICompletions {
						spec.IncludeUsage = true
						changed, err = sanitizeNativeRequestBody(spec, true)
						if err != nil || !bytes.Contains(changed, []byte(`"include_usage":true`)) || !bytes.Equal(body, original) {
							t.Fatalf("usage rewrite: %v", err)
						}
					}
				}
			})
		}
	}
}

func TestNativeStreamCancelPreservesRequest(t *testing.T) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			prefix, suffix := []byte(`{"model":"m","input":"`), []byte(`"}`)
			body := append(bytes.Clone(prefix), bytes.Repeat([]byte("x"), size-len(prefix)-len(suffix))...)
			body = append(body, suffix...)
			original := bytes.Clone(body)
			parent, cancel := context.WithCancel(context.Background())
			defer cancel()
			ctx := schemas.NewBifrostContext(parent, time.Time{})
			ctx.SetValue(schemas.BifrostContextKeyCaptureRawRequest, true)
			reader, writer := io.Pipe()
			defer func() {
				if err := writer.Close(); err != nil {
					t.Error(err)
				}
			}()
			observed := make(chan []byte, 1)
			runner := func(_ *schemas.BifrostContext, response *schemas.BifrostResponse, err *schemas.BifrostError) (*schemas.BifrostResponse, *schemas.BifrostError) {
				if err != nil {
					if raw, ok := err.ExtraFields.RawRequest.(json.RawMessage); ok {
						observed <- bytes.Clone(raw)
					}
				}
				return response, err
			}
			stream := providerutils.StreamPassthroughHTTP(ctx, runner, nil, reader, providerutils.PassthroughStreamParams{StatusCode: 200, StartTime: time.Now(), CancellationBody: body})
			cancel()
			done := make(chan struct{})
			go func() {
				for range stream {
				}
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(5 * time.Second):
				t.Fatal("cancelled stream did not close")
			}
			select {
			case raw := <-observed:
				if !bytes.Equal(raw, original) {
					t.Fatal("cancel snapshot changed")
				}
			default:
				t.Fatal("missing cancellation snapshot")
			}
			if !bytes.Equal(body, original) {
				t.Fatal("source changed")
			}
		})
	}
}

func TestNativePassthroughCancellationOwnsBody(t *testing.T) {
	for _, tc := range []struct {
		name      string
		client    protocol.Protocol
		operation execution.Operation
		input     string
	}{
		{"chat", protocol.OpenAICompletions, execution.OperationChatCompletion, `{"model":"m","input":"hello"}`},
		{"responses", protocol.OpenAIResponses, execution.OperationResponsesCreate, `{"model":"m","input":"hello"}`},
		{"gemini", protocol.Gemini, execution.OperationChatCompletion, `{"contents":[{"text":"hello"}]}`},
		{"gemini-opaque", protocol.Gemini, execution.OperationChatCompletion, `not-json`},
		{"model-rewrite", protocol.OpenAICompletions, execution.OperationChatCompletion, `{"model":"other","input":"hello"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := []byte(tc.input)
			spec := execution.AttemptSpec{Body: source, ClientProtocol: tc.client, Operation: tc.operation, UpstreamModel: "m"}
			body, _, err := sanitizeNativePassthroughRequest(spec, false)
			if err != nil {
				t.Fatal(err)
			}
			want := bytes.Clone(body)
			parent, cancel := context.WithCancel(context.Background())
			ctx := schemas.NewBifrostContext(parent, time.Time{})
			ctx.SetValue(schemas.BifrostContextKeyCaptureRawRequest, true)
			reader, writer := io.Pipe()
			defer func() {
				if err := writer.Close(); err != nil {
					t.Error(err)
				}
			}()
			observed := make(chan []byte, 1)
			runner := func(_ *schemas.BifrostContext, response *schemas.BifrostResponse, err *schemas.BifrostError) (*schemas.BifrostResponse, *schemas.BifrostError) {
				if err != nil {
					if raw, ok := err.ExtraFields.RawRequest.(json.RawMessage); ok {
						observed <- bytes.Clone(raw)
					}
				}
				return response, err
			}
			// Delay SDK's async read until cancellation and immediate caller reuse.
			cancel()
			for i := range source {
				source[i] = 'x'
			}
			stream := providerutils.StreamPassthroughHTTP(ctx, runner, nil, reader, providerutils.PassthroughStreamParams{StatusCode: 200, StartTime: time.Now(), CancellationBody: body})
			done := make(chan struct{})
			go func() {
				for range stream {
				}
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(5 * time.Second):
				t.Fatal("stream did not close")
			}
			select {
			case raw := <-observed:
				if !bytes.Equal(raw, want) {
					t.Fatalf("late read = %q, want %q", raw, want)
				}
			default:
				t.Fatal("missing cancellation snapshot")
			}
		})
	}
}

func TestNativeMemoryMetrics(t *testing.T) {
	samples := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}, {Name: "/cpu/classes/gc/total:cpu-seconds"}}
	body := append([]byte(`{"model":"m","input":"`), bytes.Repeat([]byte("x"), 8<<20)...)
	body = append(body, []byte(`"}`)...)
	spec := execution.AttemptSpec{Body: body, ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "new", IncludeUsage: true}
	runtime.GC()
	metrics.Read(samples)
	beforeHeap, beforeCPU := samples[0].Value.Uint64(), samples[1].Value.Float64()
	for i := 0; i < 12; i++ {
		if _, err := sanitizeNativeRequestBody(spec, true); err != nil {
			t.Fatal(err)
		}
	}
	metrics.Read(samples)
	t.Logf("8MiB model+usage, 12 iterations: heap_objects_before=%d heap_objects_after=%d gc_cpu_before=%.6f gc_cpu_after=%.6f gc_cpu_delta=%.6f", beforeHeap, samples[0].Value.Uint64(), beforeCPU, samples[1].Value.Float64(), samples[1].Value.Float64()-beforeCPU)
	runtime.KeepAlive(body)
}

func BenchmarkNativePassthroughHandoff(b *testing.B) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			body := append([]byte(`{"model":"m","input":"`), bytes.Repeat([]byte("x"), size)...)
			body = append(body, []byte(`"}`)...)
			spec := execution.AttemptSpec{Body: body, ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "m"}
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, _, err := sanitizeNativePassthroughRequest(spec, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkNativeRewrite(b *testing.B) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		for _, mode := range []string{"decode", "model", "usage", "model-usage"} {
			b.Run(fmt.Sprintf("%s/%d", mode, size), func(b *testing.B) {
				body := append([]byte(`{"model":"m","stream":true,"input":"`), bytes.Repeat([]byte("x"), size)...)
				body = append(body, []byte(`"}`)...)
				spec := execution.AttemptSpec{Body: body, ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, UpstreamModel: "m", IncludeUsage: mode == "usage" || mode == "model-usage"}
				if mode == "model" || mode == "model-usage" {
					spec.UpstreamModel = "new"
				}
				b.ReportAllocs()
				b.SetBytes(int64(len(body)))
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if mode == "decode" {
						if _, err := decodeNativeJSONObject(body); err != nil {
							b.Fatal(err)
						}
					} else if _, err := sanitizeNativeRequestBody(spec, true); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func BenchmarkNativeUnchanged(b *testing.B) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		for _, client := range []protocol.Protocol{protocol.OpenAICompletions, protocol.OpenAIResponses, protocol.Gemini} {
			b.Run(fmt.Sprintf("%s/%d", client, size), func(b *testing.B) {
				body := append([]byte(`{"model":"m","input":"`), bytes.Repeat([]byte("x"), size)...)
				body = append(body, []byte(`"}`)...)
				operation := execution.OperationChatCompletion
				if client == protocol.OpenAIResponses {
					operation = execution.OperationResponsesCreate
				}
				spec := execution.AttemptSpec{Body: body, ClientProtocol: client, Operation: operation, UpstreamModel: "m"}
				b.ReportAllocs()
				b.SetBytes(int64(len(body)))
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := sanitizeNativeRequestBody(spec, false); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
