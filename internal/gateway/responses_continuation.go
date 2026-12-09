package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func (handler *Handler) responseBindingObserver(
	accessKeyID uint,
	selection scheduler.Selection,
	ref state.CredentialRef,
	request *dialect.ParsedRequest,
	originalModel string,
	stream bool,
) func([]byte) error {
	if nativeObserver := handler.geminiInteractionBindingObserver(accessKeyID, selection, ref, request, originalModel, stream); nativeObserver != nil {
		return nativeObserver
	}
	if request != nil && selection.ChannelID == channel.GeminiInteractions && request.Method == http.MethodDelete {
		if id, ok := strings.CutPrefix(request.Path, "/v1/responses/"); ok && id != "" && !strings.Contains(id, "/") {
			return func(payload []byte) error {
				var result struct {
					Deleted bool `json:"deleted"`
				}
				if json.Unmarshal(payload, &result) == nil && result.Deleted {
					handler.responseBindings.Invalidate(accessKeyID, id)
				}
				return nil
			}
		}
	}
	if request == nil || request.Method != http.MethodPost || request.Path != "/v1/responses" ||
		selection.ResponsesStoreDowngraded {
		return nil
	}
	convertedInteractions := selection.RouteMode == execution.RouteConverted &&
		scheduler.AllowsConvertedInteractionsResponses(
			selection.ResolvedTarget, protocol.OpenAIResponses, execution.OperationResponsesCreate,
			execution.ResponsesStorePreferenceRequireStored,
		)
	native := selection.RouteMode == execution.RouteNative &&
		selection.ResolvedTarget.ResponsesStoreHandling(
			protocol.OpenAIResponses, execution.OperationResponsesCreate,
		) == channel.ResponsesStoreHandlingUpstreamManaged
	if !native && !convertedInteractions {
		return nil
	}
	var options struct {
		Store *bool `json:"store"`
	}
	if json.Unmarshal(request.Body, &options) != nil || (options.Store != nil && !*options.Store) {
		return nil
	}
	return func(payload []byte) error {
		var response struct {
			ID     string `json:"id"`
			Object string `json:"object"`
			Store  *bool  `json:"store"`
		}
		if json.Unmarshal(payload, &response) != nil || response.Object != "response" ||
			response.ID == "" || (response.Store != nil && !*response.Store) {
			return nil
		}
		var recorded bool
		if convertedInteractions {
			recorded = handler.responseBindings.RecordInteractionsResponse(
				accessKeyID, response.ID, ref, originalModel, selection.EntryID, optionalModelValue(selection.UpstreamModelID),
			)
		} else {
			recorded = handler.responseBindings.Record(accessKeyID, response.ID, ref)
		}
		if !recorded {
			return fmt.Errorf("%w: response ownership could not be recorded", ErrUpstreamProtocol)
		}
		return nil
	}
}

func (handler *Handler) geminiInteractionBindingObserver(
	accessKeyID uint,
	selection scheduler.Selection,
	ref state.CredentialRef,
	request *dialect.ParsedRequest,
	originalModel string,
	stream bool,
) func([]byte) error {
	if request != nil && request.Method == http.MethodDelete && strings.HasPrefix(request.Path, geminiInteractionsPath+"/") {
		resourceID := strings.TrimPrefix(request.Path, geminiInteractionsPath+"/")
		if resourceID == "" || strings.Contains(resourceID, "/") {
			return nil
		}
		return func(payload []byte) error {
			var deleted struct {
				Deleted *bool `json:"deleted"`
			}
			if len(strings.TrimSpace(string(payload))) != 0 && (json.Unmarshal(payload, &deleted) != nil || (deleted.Deleted != nil && !*deleted.Deleted)) {
				return nil
			}
			handler.interactionBindings.Invalidate(accessKeyID, resourceID)
			return nil
		}
	}
	if request == nil || request.Method != http.MethodPost || request.Path != geminiInteractionsPath ||
		selection.RouteMode != execution.RouteNative || selection.ResponsesStoreDowngraded {
		return nil
	}
	var options struct {
		Store                 *bool   `json:"store"`
		PreviousInteractionID string  `json:"previous_interaction_id"`
		ContinuationToken     *string `json:"continuation_token"`
		Model                 string  `json:"model"`
		Agent                 string  `json:"agent"`
	}
	if json.Unmarshal(request.Body, &options) != nil || options.ContinuationToken != nil ||
		(options.Store != nil && !*options.Store) {
		return nil
	}
	if originalModel == "" {
		originalModel = strings.TrimSpace(options.Model)
		if originalModel == "" {
			originalModel = strings.TrimSpace(options.Agent)
		}
	}
	return func(payload []byte) error {
		var envelope struct {
			ID          string `json:"id"`
			Object      string `json:"object"`
			Store       *bool  `json:"store"`
			EventType   string `json:"event_type"`
			Interaction struct {
				ID    string `json:"id"`
				Store *bool  `json:"store"`
			} `json:"interaction"`
		}
		if json.Unmarshal(payload, &envelope) != nil {
			return nil
		}
		responseID, responseStore := "", (*bool)(nil)
		if stream {
			if envelope.EventType != "interaction.created" {
				return nil
			}
			responseID, responseStore = envelope.Interaction.ID, envelope.Interaction.Store
		} else {
			// Real unary Interactions responses use a top-level id, never an
			// event envelope. SSE created events are accepted only from the
			// named event payload above.
			if envelope.EventType != "" || (envelope.Object != "" && envelope.Object != "interaction") {
				return nil
			}
			responseID, responseStore = envelope.ID, envelope.Store
		}
		if responseID == "" || (responseStore != nil && !*responseStore) {
			return nil
		}
		if !handler.interactionBindings.RecordWithRoute(
			accessKeyID, responseID, ref, originalModel, selection.EntryID, optionalModelValue(selection.UpstreamModelID),
		) {
			return fmt.Errorf("%w: interaction ownership could not be recorded", ErrUpstreamProtocol)
		}
		return nil
	}
}
