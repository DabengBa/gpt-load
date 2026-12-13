package gateway

import (
	"strings"
	"testing"

	"gpt-load/internal/platform/redact"
	"gpt-load/internal/state"
)

func TestResolvedErrorSummarySecretValuesIncludesHeaderDefaults(t *testing.T) {
	secrets := resolvedErrorSummarySecretValues("api-key", state.HeaderRules{
		Set:     map[string]string{"X-Set": "set-secret"},
		Default: map[string]string{"X-Default": "Bearer ${API_KEY}", "X-Other": "default-secret"},
	}, "known-secret")
	joined := strings.Join(secrets, "\x00")
	for _, want := range []string{
		"api-key", "known-secret", "set-secret", "default-secret",
		"Bearer ${API_KEY}", "Bearer api-key",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("secrets %q missing %q", secrets, want)
		}
	}
}

func TestRequestSummaryRedactsHeaderDefaultLiteral(t *testing.T) {
	const defaultSecret = "upstream-echoed-default-42"
	rules := state.HeaderRules{Default: map[string]string{"X-Tenant": defaultSecret}}
	secrets := resolvedErrorSummarySecretValues("other-key", rules)
	redactor := redact.New()
	if got := sanitizeErrorSummary(redactor, "upstream rejected "+defaultSecret, secrets...); strings.Contains(got, defaultSecret) {
		t.Fatalf("default literal leaked into summary: %q", got)
	}
}
