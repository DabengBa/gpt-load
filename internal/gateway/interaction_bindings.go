package gateway

import (
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

// interactionRouteBindings is the gateway-side contract for native Gemini
// Interactions ownership. The extra route method keeps this seam injectable
// in tests without changing the concrete state store used in production.
type interactionRouteBindings interface {
	Lookup(accessKeyID uint, responseID string) (state.ResponseBinding, bool)
	Record(accessKeyID uint, responseID string, ref state.CredentialRef) bool
	RecordWithContext(accessKeyID uint, responseID string, ref state.CredentialRef, clientProtocol protocol.Protocol, model string) bool
	RecordWithRoute(accessKeyID uint, responseID string, ref state.CredentialRef, model, entryID, upstreamModelID string) bool
	Invalidate(accessKeyID uint, responseID string)
}
