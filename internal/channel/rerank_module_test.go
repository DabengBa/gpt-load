package channel

import (
	"testing"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestRerankNativeCapabilitiesAreExplicit(t *testing.T) {
	registry := newRegistryForTest(t)
	for _, descriptor := range registry.List() {
		definition, ok := registry.lookup(descriptor.ID)
		if !ok {
			t.Fatal("missing definition")
		}
		want := descriptor.ID == OpenAICompatible || descriptor.ID == NewAPI || descriptor.ID == MultiProtocol || descriptor.ID == GPTLoad || descriptor.ID == Cohere
		for _, operation := range []execution.Operation{execution.OperationRerank} {
			mode, present := definition.modes[protocol.Rerank][operation]
			if present != want || present && mode != RouteNative {
				t.Errorf("%s/%s: mode=%s present=%t want=%t", descriptor.ID, operation, mode, present, want)
			}
		}
		// Rerank must never be probed; the probe boundary is generative-only.
		if _, ok := definition.modes[protocol.Rerank][execution.OperationProbe]; ok && descriptor.ID != Cohere {
			t.Errorf("%s unexpectedly advertises a rerank probe route", descriptor.ID)
		}
	}
	for _, operation := range []execution.Operation{execution.OperationChatCompletion, execution.OperationEmbeddingsCreate, execution.OperationListModels} {
		if validProtocolOperation(protocol.Rerank, operation) {
			t.Errorf("invalid rerank operation %s", operation)
		}
	}
}
