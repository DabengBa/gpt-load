package gateway

import (
	"bytes"
	"context"
	"encoding/json"

	"net/http"
	"strings"
	"sync/atomic"

	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"

	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

var reasonWebsocketCapability = reason{400, "websocket_capability_unavailable", "The selected upstream does not support this WebSocket capability."}

func websocketFailureReason(result UpstreamResult) reason {
	if result.ExecutionError != nil && result.ExecutionError.Kind == execution.ErrorKindHTTP && result.ExecutionError.StatusCode >= 400 {
		return reason{result.ExecutionError.StatusCode, result.ExecutionError.Code, "Upstream WebSocket request failed."}
	}
	return transportReason(result)
}

type websocketRequest struct {
	fields   map[string]json.RawMessage
	metadata dialect.RequestMetadata
	required execution.WebsocketCapabilities
	previous string
	lane     string
}

func inspectWebsocketRequest(body []byte) (websocketRequest, error) {
	value := websocketRequest{}
	if json.Unmarshal(body, &value.fields) != nil || value.fields == nil {
		return value, ErrUpstreamProtocol
	}
	var kind string
	if json.Unmarshal(value.fields["type"], &kind) != nil || kind != "response.create" {
		return value, ErrUpstreamProtocol
	}
	if raw, exists := value.fields["stream_id"]; exists {
		if json.Unmarshal(raw, &value.lane) != nil || !validWebsocketLane(value.lane) {
			return value, ErrUpstreamProtocol
		}
		value.required.Multiplex = true
	}
	for _, key := range []string{"store", "generate", "background"} {
		raw, exists := value.fields[key]
		if !exists {
			continue
		}
		var flag bool
		if bytes.Equal(raw, []byte("null")) || json.Unmarshal(raw, &flag) != nil {
			return value, ErrUpstreamProtocol
		}
		switch key {
		case "store":
			value.required.StoredResponses = flag
		case "generate":
			value.required.Prewarm = !flag
		case "background":
			if flag {
				return value, ErrUpstreamProtocol
			}
		}
	}
	if raw, exists := value.fields["previous_response_id"]; exists && !bytes.Equal(raw, []byte("null")) {
		if json.Unmarshal(raw, &value.previous) != nil || value.previous == "" || len(value.previous) > 4096 {
			return value, ErrUpstreamProtocol
		}
		value.required.Continuation = true
	}
	metadata, err := dialect.NewOpenAIResponses().InspectRequest(&dialect.ParsedRequest{Method: http.MethodPost, Path: "/v1/responses", Body: body})
	if err != nil || metadata.Model == nil || *metadata.Model == "" || len(*metadata.Model) > maxDataPlaneModelBytes {
		return value, ErrUpstreamProtocol
	}
	metadata.Stream = true
	metadata.RouteRequirement = execution.RouteRequirementNative
	metadata.ResponsesStorePreference = execution.ResponsesStorePreferenceNone
	if value.required.StoredResponses {
		metadata.ResponsesStorePreference = execution.ResponsesStorePreferenceRequireStored
	}
	value.metadata = metadata
	return value, nil
}

func (s *websocketConnection) newTurnRecorder(turn websocketTurn) *requestRecorder {
	h := s.handler
	requestID, err := h.newRequestID()
	if err != nil {
		requestID = ""
	}
	recorder := newRequestRecorder(h.requestLogSink, requestID, turn.started, s.keyID, protocol.OpenAIResponses, h.requestNow)
	recorder.setOperation(execution.OperationResponsesCreate)
	recorder.setStream(true)
	recorder.setClientModel(turn.model)
	return recorder
}

func sameWebsocketIdentity(a, b state.CredentialRef) bool {
	return a.ID == b.ID && a.GroupID == b.GroupID && a.IdentityGeneration == b.IdentityGeneration
}

func prepareWebsocketPayload(body []byte, original websocketRequest, selection scheduler.Selection) ([]byte, websocketRequest, error) {
	effectiveBody, _, err := selection.Group.ParameterOverrides.Apply(protocol.OpenAIResponses, execution.OperationResponsesCreate, *original.metadata.Model, body)
	if err != nil {
		return nil, original, err
	}
	effective, err := inspectWebsocketRequest(effectiveBody)
	if err != nil || effective.previous != original.previous || effective.lane != original.lane {
		return nil, original, ErrUpstreamProtocol
	}
	for _, key := range []string{"store", "generate"} {
		if raw, exists := original.fields[key]; exists {
			var oldValue, newValue bool
			_ = json.Unmarshal(raw, &oldValue)
			if json.Unmarshal(effective.fields[key], &newValue) != nil || oldValue != newValue {
				return nil, original, ErrUpstreamProtocol
			}
		}
	}
	model, _ := json.Marshal(optionalModelValue(selection.UpstreamModelID))
	effective.fields["model"] = model
	delete(effective.fields, "type")   // Session 接收 Create 参数，传输层生成原生事件封套。
	delete(effective.fields, "stream") // WS 固定返回事件流，兼容客户端复用的 HTTP 布尔参数。
	for key := range effective.fields {
		switch strings.ReplaceAll(strings.ToLower(key), "-", "_") {
		case "provider", "fallback", "fallbacks", "authorization", "proxy_authorization", "api_key", "apikey", "x_api_key", "x_goog_api_key":
			delete(effective.fields, key)
		}
	}
	payload, err := json.Marshal(effective.fields)
	if len(payload) > 10<<20 {
		return nil, original, ErrUpstreamProtocol
	}
	return payload, effective, err
}

type websocketCancelCloser struct {
	cancel   context.CancelFunc
	timedOut *atomic.Bool
}

func (c websocketCancelCloser) Close() error { c.timedOut.Store(true); c.cancel(); return nil }
