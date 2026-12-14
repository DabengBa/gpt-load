package bifrost

import (
	"net/http"
	"testing"
	"time"
)

func TestResilienceRetryAfterUsesSharedBoundsAndResetFamilies(t *testing.T) {
	if got := retryAfter(http.Header{"Retry-After": {"999999"}, "Anthropic-Ratelimit-Requests-Reset": {"30s"}}); got != 30*time.Second {
		t.Fatalf("retryAfter = %v, want 30s", got)
	}
}
