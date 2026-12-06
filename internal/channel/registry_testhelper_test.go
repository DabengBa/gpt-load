package channel

import "testing"

func newRegistryForTest(tb testing.TB) *Registry {
	tb.Helper()
	registry, err := CompileRegistry()
	if err != nil {
		tb.Fatalf("compile channel registry: %v", err)
	}
	return registry
}
