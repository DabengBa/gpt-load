package channeltest

import (
	"testing"

	"gpt-load/internal/channel"
)

// NewRegistry compiles the built-in channel registry for tests.
func NewRegistry(tb testing.TB) *channel.Registry {
	tb.Helper()
	registry, err := channel.CompileRegistry()
	if err != nil {
		tb.Fatalf("compile channel registry: %v", err)
	}
	return registry
}
