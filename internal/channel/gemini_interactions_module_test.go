package channel

import (
	"testing"

	"gpt-load/internal/channel/spec"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestGeminiInteractionsRegistration(t *testing.T) {
	id := ID("gemini-interactions")
	p := protocol.Protocol("gemini-interactions")
	if !p.Valid() || !p.DataPlaneEnabled() {
		t.Fatal("Interactions protocol not registered")
	}
	registry := newRegistryForTest(t)
	target, err := registry.Resolve(id, nil)
	if err != nil {
		t.Fatal(err)
	}
	if target.ProviderKind != ProviderGemini || target.CatalogProviderID != "google" {
		t.Fatalf("target = %#v", target)
	}
	routes := []struct {
		p    protocol.Protocol
		op   execution.Operation
		mode RouteMode
	}{
		{protocol.OpenAICompletions, execution.OperationChatCompletion, RouteConverted},
		{protocol.OpenAIResponses, execution.OperationResponsesCreate, RouteConverted},
		{protocol.OpenAIResponses, execution.OperationResponsesRetrieve, RouteConverted},
		{protocol.OpenAIResponses, execution.OperationResponsesCancel, RouteConverted},
		{protocol.OpenAIResponses, execution.OperationResponsesDelete, RouteConverted},
		{p, "interactions_create", RouteNative}, {p, "interactions_get", RouteNative},
		{p, "interactions_cancel", RouteNative}, {p, "interactions_delete", RouteNative},
	}
	for _, r := range routes {
		if !r.op.Valid() {
			t.Errorf("operation %q invalid", r.op)
		}
		if mode, ok := target.Mode(r.p, r.op); !ok || mode != r.mode {
			t.Errorf("route %s/%s = %s, %t", r.p, r.op, mode, ok)
		}
	}
	if got := target.ResponsesStoreHandling(protocol.OpenAIResponses, execution.OperationResponsesCreate); got != ResponsesStoreHandlingUpstreamManaged {
		t.Errorf("store = %q", got)
	}
	if _, _, _, _, err := compileRoutes("other", []spec.Route{spec.NewRoute(protocol.OpenAIResponses, execution.OperationResponsesRetrieve, execution.RouteConverted)}, compiledExtensions{}); err == nil {
		t.Error("other channel accepts converted lifecycle")
	}
}
