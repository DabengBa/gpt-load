package gateway

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"fmt"

	"gpt-load/internal/dialect"
)

// contentFilterStreamSummary is the fixed classification text for a stream the
// upstream blocked with finish_reason "content_filter" without an answer.
const contentFilterStreamSummary = "upstream stream was blocked by content filter and contained no assistant content"

// chatChoiceDelta carries the assistant-visible payload fields a Chat stream
// choice may release. Empty strings, null and empty containers do not carry an
// answer for the client and therefore do not count as released payload.
type chatChoiceDelta struct {
	Content          jsontext.Value `json:"content"`
	Refusal          jsontext.Value `json:"refusal"`
	ToolCalls        jsontext.Value `json:"tool_calls"`
	FunctionCall     jsontext.Value `json:"function_call"`
	ReasoningContent jsontext.Value `json:"reasoning_content"`
}

func releasedChatPayload(fields ...jsontext.Value) bool {
	for _, field := range fields {
		switch string(bytes.TrimSpace(field)) {
		case "", "null", `""`, "[]", "{}":
			continue
		default:
			return true
		}
	}
	return false
}

// observeChatStreamPayload records whether an OpenAI Chat stream released any
// assistant payload and whether a choice finished because of a content filter.
// It runs for every OpenAI stream, not only strict (buffered) ones, so a
// filtered stream is recognized before the observation terminates.
func (observer *streamEventObserver) observeChatStreamPayload(event dialect.StreamEvent) {
	if observer == nil || bytes.Equal(bytes.TrimSpace(event.Payload), []byte("[DONE]")) {
		return
	}
	var envelope struct {
		Choices []struct {
			Delta        chatChoiceDelta `json:"delta"`
			FinishReason jsontext.Value  `json:"finish_reason"`
		} `json:"choices"`
	}
	if jsonv2.Unmarshal(event.Payload, &envelope) != nil {
		return
	}
	for _, choice := range envelope.Choices {
		if releasedChatPayload(
			choice.Delta.Content,
			choice.Delta.Refusal,
			choice.Delta.ToolCalls,
			choice.Delta.FunctionCall,
			choice.Delta.ReasoningContent,
		) {
			observer.chatAssistantPayload = true
		}
		var finishReason string
		if jsonv2.Unmarshal(choice.FinishReason, &finishReason) == nil && finishReason == "content_filter" {
			observer.chatContentFiltered = true
		}
	}
}

func (observer *streamEventObserver) observeChatChoices(event dialect.StreamEvent) error {
	if observer.chatChoices == nil {
		observer.chatChoices = make(map[int]bool)
	}
	if bytes.Equal(bytes.TrimSpace(event.Payload), []byte("[DONE]")) {
		if !observer.chatChoiceSeen {
			return fmt.Errorf("%w: Chat stream ended without a choice", ErrUpstreamProtocol)
		}
		for index, closed := range observer.chatChoices {
			if !closed {
				return fmt.Errorf("%w: Chat choice %d did not finish", ErrUpstreamProtocol, index)
			}
		}
		return nil
	}
	var envelope struct {
		Choices []struct {
			Index        *int            `json:"index"`
			FinishReason json.RawMessage `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(event.Payload, &envelope); err != nil {
		return nil
	}
	for position, choice := range envelope.Choices {
		index := position
		if choice.Index != nil {
			index = *choice.Index
		}
		observer.chatChoiceSeen = true
		closed := len(bytes.TrimSpace(choice.FinishReason)) > 0 && !bytes.Equal(bytes.TrimSpace(choice.FinishReason), []byte("null"))
		if closed {
			var finishReason string
			if err := json.Unmarshal(choice.FinishReason, &finishReason); err != nil || !validChatFinishReason(finishReason) {
				return fmt.Errorf("%w: invalid Chat finish_reason", ErrUpstreamProtocol)
			}
		}
		if previous, exists := observer.chatChoices[index]; exists && previous && !closed {
			return fmt.Errorf("%w: Chat choice %d reopened", ErrUpstreamProtocol, index)
		}
		if closed {
			observer.chatChoices[index] = true
		} else if _, exists := observer.chatChoices[index]; !exists {
			observer.chatChoices[index] = false
		}
	}
	return nil
}

func validChatFinishReason(value string) bool {
	switch value {
	case "stop", "length", "content_filter", "tool_calls", "function_call":
		return true
	default:
		return false
	}
}

func (observer *streamEventObserver) observeAnthropicBlocks(event dialect.StreamEvent) error {
	if observer.anthropicBlocks == nil {
		observer.anthropicBlocks = make(map[int]bool)
	}
	eventType, err := anthropicStreamEventType(event)
	if err != nil {
		return err
	}
	var envelope struct {
		Index *int `json:"index"`
	}
	if err := json.Unmarshal(event.Payload, &envelope); err != nil {
		return fmt.Errorf("%w: decode Anthropic stream event", ErrUpstreamProtocol)
	}
	index := 0
	if envelope.Index != nil {
		index = *envelope.Index
	}
	switch eventType {
	case "content_block_start":
		observer.anthropicBlockSeen = true
		if _, exists := observer.anthropicBlocks[index]; exists {
			return fmt.Errorf("%w: duplicate Anthropic content block start", ErrUpstreamProtocol)
		}
		observer.anthropicBlocks[index] = false
	case "content_block_stop":
		closed, exists := observer.anthropicBlocks[index]
		if !exists || closed {
			return fmt.Errorf("%w: invalid Anthropic content block stop", ErrUpstreamProtocol)
		}
		observer.anthropicBlocks[index] = true
	case "message_stop":
		for index, closed := range observer.anthropicBlocks {
			if !closed {
				return fmt.Errorf("%w: Anthropic content block %d did not stop", ErrUpstreamProtocol, index)
			}
		}
	}
	return nil
}

func anthropicStreamEventType(event dialect.StreamEvent) (string, error) {
	if event.Name != "" {
		var envelope struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(event.Payload, &envelope); err != nil {
			return "", fmt.Errorf("%w: decode Anthropic stream event", ErrUpstreamProtocol)
		}
		if envelope.Type != "" && envelope.Type != event.Name {
			return "", fmt.Errorf("%w: Anthropic event name conflicts with payload type", ErrUpstreamProtocol)
		}
		return event.Name, nil
	}
	var envelope struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(event.Payload, &envelope); err != nil {
		return "", fmt.Errorf("%w: decode Anthropic stream event", ErrUpstreamProtocol)
	}
	return envelope.Type, nil
}
