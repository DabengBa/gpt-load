//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"strings"
	"testing"

	"gpt-load/internal/state"
)

func TestCaptureTemplateHeaders(t *testing.T) {
	raw := []byte("X-Custom: prefix-secret-suffix\r\nX-Normal: ordinary\r\n")
	names := state.CaptureCredentialHeaders(state.HeaderRules{Set: map[string]string{"X-Custom": "prefix-${API_KEY}-suffix", "X-Normal": "ordinary"}})
	got := state.RedactCaptureHeaders(raw, names)
	if strings.Contains(string(got), "secret") || !strings.Contains(string(got), "X-Normal: ordinary") {
		t.Fatalf("headers = %q", got)
	}
}
