package gateway

import (
	"net/http"
	"strconv"

	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

type websocketAttemptInputOptions struct {
	selection           scheduler.Selection
	ref                 state.CredentialRef
	credential          normalizedCredential
	proxy               outboundproxy.Effective
	fingerprint         string
	payload             []byte
	model               string
	original, effective websocketRequest
	id                  string
	sequence            int
}

func (s *websocketConnection) buildWebsocketAttemptInput(options websocketAttemptInputOptions) ForwardInput {
	selection, ref, credential := options.selection, options.ref, options.credential
	proxy, fingerprint, payload := options.proxy, options.fingerprint, options.payload
	model, original, effective := options.model, options.original, options.effective
	id, sequence := options.id, options.sequence
	parsed := &dialect.ParsedRequest{Method: http.MethodPost, Path: "/v1/responses", RawQuery: s.request.URL.RawQuery, Header: s.request.Header.Clone(), Body: payload}
	// 来源校验属于客户端连接；显式上游 HeaderRules 随后照常应用。
	parsed.Header.Del("Origin")
	input := ForwardInput{
		attemptTarget: attemptTarget{
			Group:             selection.Group,
			APIKey:            credential.apiKey,
			CredentialSecrets: credential.secrets,
			ChannelID:         string(selection.ChannelID),
			UpstreamModelID:   optionalModelValue(selection.UpstreamModelID),
			TargetConfig:      selection.ResolvedTarget.TargetConfig,
			Credential:        execution.NewCredentialSnapshot(ref.ID, ref.Version, ref.IdentityGeneration, credential.payload),
			Proxy:             proxy,
			ProxyFingerprint:  fingerprint,
		},
		attemptIdentity: attemptIdentity{
			RequestID:       id,
			AttemptID:       id + ":" + strconv.Itoa(sequence),
			AttemptSequence: uint32(sequence),
		},
		preparedRoute: preparedRoute{
			Request:                  parsed,
			ExternalModel:            model,
			Operation:                execution.OperationResponsesCreate,
			RouteRequirement:         execution.RouteRequirementNative,
			ResponsesStorePreference: original.metadata.ResponsesStorePreference,
			RouteMode:                execution.RouteNative,
		},
		attemptEffects: attemptEffects{
			Dialect:        dialect.NewOpenAIResponses(),
			ClientProtocol: protocol.OpenAIResponses,
			ObserveUsage:   effective.metadata.ObserveUsage,
		},
	}
	return input
}
