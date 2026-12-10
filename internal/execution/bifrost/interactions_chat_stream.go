package bifrost

import (
	"fmt"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/protocol"
)

// chatResponsesStreamEncoder renders Core Responses stream chunks as OpenAI
// Chat Completions SSE frames for clients that speak the Chat protocol.
type chatResponsesStreamEncoder struct {
	id    string
	model string
}

func newChatResponsesStreamEncoder(clientProtocol protocol.Protocol) *chatResponsesStreamEncoder {
	if clientProtocol != protocol.OpenAICompletions {
		return nil
	}
	return &chatResponsesStreamEncoder{}
}

func (e *chatResponsesStreamEncoder) encode(response *schemas.BifrostResponsesStreamResponse) ([][]byte, error) {
	if e == nil || response == nil {
		return nil, nil
	}
	if response.Response != nil {
		if response.Response.ID != nil {
			e.id = *response.Response.ID
		}
		if response.Response.Model != "" {
			e.model = response.Response.Model
		}
	}
	chat := response.ToBifrostChatResponse()
	if chat == nil {
		return nil, nil
	}
	if e.id != "" {
		chat.ID = e.id
	}
	if e.model != "" {
		chat.Model = e.model
	}
	if chat.Object == "" {
		chat.Object = "chat.completion.chunk"
	}
	payload, _, err := encodeChatResponse(chat)
	if err != nil {
		return nil, fmt.Errorf("encode Chat stream response: %w", err)
	}
	if response.Type == schemas.ResponsesStreamResponseTypeCompleted {
		return [][]byte{frameSSE(payload), []byte("data: [DONE]\n\n")}, nil
	}
	return [][]byte{frameSSE(payload)}, nil
}
