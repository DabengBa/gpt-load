package bifrost

import (
	"testing"
)

func TestProbePathHasDuplicateVersion(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		path string
		want bool
	}{
		{name: "duplicate v1 path", path: "https://gateway.example/v1/v1/chat/completions", want: true},
		{name: "duplicate v1 path only", path: "/v1/v1/chat/completions", want: true},
		{name: "gateway v1 plus gemini v1beta is not duplicate", path: "https://gateway.example/v1/v1beta/models/gemini:generateContent", want: false},
		{name: "gemini v1beta is not v1", path: "/v1beta/models/gemini:generateContent", want: false},
		{name: "normal v1 path", path: "/v1/chat/completions", want: false},
		{name: "empty path", path: "", want: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := probePathHasDuplicateVersion(test.path); got != test.want {
				t.Fatalf("probePathHasDuplicateVersion(%q) = %v, want %v", test.path, got, test.want)
			}
		})
	}
}

func TestRawNonJSON404Evidence(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		status int
		body   string
		want   bool
	}{
		{name: "gateway html 404", status: 404, body: "<html><body>404 Not Found</body></html>", want: true},
		{name: "gateway plain text 404", status: 404, body: "404 page not found", want: true},
		{name: "json provider 404", status: 404, body: `{"error":{"type":"invalid_request_error","message":"no such endpoint"}}`, want: false},
		{name: "json model not found 404", status: 404, body: `{"error":{"message":"model_not_found"}}`, want: false},
		{name: "plain model not found 404", status: 404, body: "model_not_found", want: false},
		{name: "html 404", status: 404, body: "<html><body>404 Not Found</body></html>", want: true},
		{name: "html 503", status: 503, body: "<html><body>503 Service Unavailable</body></html>", want: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := rawNonJSON404Evidence(test.status, []byte(test.body)); got != test.want {
				t.Fatalf("rawNonJSON404Evidence(%d, %q) = %v, want %v", test.status, test.body, got, test.want)
			}
		})
	}
}

func TestPassthroughHTTPErrorMarksRawNonJSON404(t *testing.T) {
	t.Parallel()
	plain := passthroughHTTPError(404, nil, []byte("404 page not found"), nil)
	if plain == nil || !plain.ProbeRawNonJSON404 {
		t.Fatalf("plain 404 evidence = %#v, want raw non-JSON marker", plain)
	}
	jsonProvider := passthroughHTTPError(404, nil, []byte(`{"error":{"message":"no such endpoint"}}`), nil)
	if jsonProvider == nil || jsonProvider.ProbeRawNonJSON404 {
		t.Fatalf("json 404 evidence = %#v, want no raw non-JSON marker", jsonProvider)
	}
}
