package bifrost

import (
	"context"
	"net/http"
	"testing"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestMarkProbeRouteEvidenceUsesActualPathAndExcludesV1Beta(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		request  string
		base     string
		path     string
		wantPath bool
	}{
		{name: "native typed duplicate", request: "https://gateway.example/v1/v1/chat/completions", wantPath: true},
		{name: "gateway base v1 plus chat v1", base: "https://gateway.example/v1", path: "/v1/chat/completions", wantPath: true},
		{name: "gateway base v1 plus gemini v1beta", base: "https://gateway.example/v1", path: "/v1beta/models/gemini:generateContent", wantPath: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			prepared := preparedAttempt{typedURL: test.request}
			if test.base != "" {
				prepared.passthrough = &schemas.BifrostPassthroughRequest{UpstreamURL: test.base, Path: test.path}
			}
			result := execution.AttemptResult{
				StatusCode: http.StatusNotFound,
				Error:      &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP},
			}
			spec := execution.AttemptSpec{Operation: execution.OperationProbe}
			markProbeRouteEvidence(spec, prepared, &result)
			if result.Error.ProbeDuplicateVersionPath != test.wantPath {
				t.Fatalf("duplicate path evidence = %v, want %v", result.Error.ProbeDuplicateVersionPath, test.wantPath)
			}
		})
	}
}

func TestMarkBifrostRawResponseEvidenceCoversNativeSDK(t *testing.T) {
	t.Parallel()
	status := http.StatusNotFound
	bifrostError := &schemas.BifrostError{
		StatusCode: &status,
		ExtraFields: schemas.BifrostErrorExtraFields{
			RawResponse: "<html><body>404 Not Found</body></html>",
		},
	}
	result := execution.AttemptResult{
		StatusCode: http.StatusNotFound,
		Error:      &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP},
	}
	spec := execution.AttemptSpec{Operation: execution.OperationModelTrace}
	markBifrostRawResponseEvidence(spec, &result, bifrostError)
	if !result.Error.ProbeRawNonJSON404 {
		t.Fatal("native SDK raw non-JSON 404 evidence was not marked")
	}
}

func TestMarkProbeRouteEvidenceIgnoresNonProbeOperations(t *testing.T) {
	t.Parallel()
	result := execution.AttemptResult{
		StatusCode: http.StatusNotFound,
		Error:      &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP},
	}
	prepared := preparedAttempt{typedURL: "https://gateway.example/v1/v1/chat/completions"}
	markProbeRouteEvidence(execution.AttemptSpec{
		Operation:      execution.OperationChatCompletion,
		ClientProtocol: protocol.OpenAICompletions,
		RouteMode:      channel.RouteNative,
	}, prepared, &result)
	if result.Error.ProbeDuplicateVersionPath {
		t.Fatal("non-probe operation must not set probe route evidence")
	}
	_ = context.Background()
}

func TestMarkBifrostRawResponseEvidenceStreamCoversNativeSDK(t *testing.T) {
	t.Parallel()
	status := http.StatusNotFound
	bifrostError := &schemas.BifrostError{
		StatusCode: &status,
		ExtraFields: schemas.BifrostErrorExtraFields{
			RawResponse: "404 page not found",
		},
	}
	result := execution.StreamResult{
		StatusCode: http.StatusNotFound,
		Error:      &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP},
	}
	spec := execution.AttemptSpec{Operation: execution.OperationProbe}
	markBifrostRawResponseEvidenceStream(spec, &result, bifrostError)
	if !result.Error.ProbeRawNonJSON404 {
		t.Fatal("native SDK stream raw non-JSON 404 evidence was not marked")
	}
}
