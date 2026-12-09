package bifrost

import (
	"encoding/json"
	"fmt"

	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/providers/gemini"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/protocol"
)

// Converted stream encoding stays separate from stream consumption so protocol
// dispatch and wire framing can be reasoned about independently.
type convertedResponsesStreamEncoder struct {
	clientProtocol  protocol.Protocol
	anthropicSource bool
	geminiState     *gemini.BifrostToGeminiStreamState
	chatState       *anthropicChatStreamEncoder
	chatResponses   *chatResponsesStreamEncoder
}

func newConvertedResponsesStreamEncoder(clientProtocol protocol.Protocol, chatViaResponses bool) *convertedResponsesStreamEncoder {
	encoder := &convertedResponsesStreamEncoder{clientProtocol: clientProtocol}
	if clientProtocol == protocol.Gemini {
		encoder.geminiState = gemini.NewBifrostToGeminiStreamState()
	}
	if clientProtocol == protocol.OpenAICompletions {
		if chatViaResponses {
			encoder.chatResponses = newChatResponsesStreamEncoder(clientProtocol)
		} else {
			encoder.chatState = &anthropicChatStreamEncoder{state: anthropic.NewAnthropicStreamState()}
		}
	}
	return encoder
}

func (e *convertedResponsesStreamEncoder) encode(
	ctx *schemas.BifrostContext,
	response *schemas.BifrostResponsesStreamResponse,
	raw any,
) ([][]byte, error) {
	switch e.clientProtocol {
	case protocol.OpenAICompletions:
		if e.chatResponses != nil {
			return e.chatResponses.encode(response)
		}
		return e.chatState.encode(ctx, response, raw)
	case protocol.OpenAIResponses:
		wire := response.WithDefaults()
		if wire == nil {
			return nil, nil
		}
		body, err := marshalClientWire(protocol.OpenAIResponses, wire)
		if err != nil {
			return nil, err
		}
		return [][]byte{frameNamedSSE(string(wire.Type), body)}, nil
	case protocol.Anthropic:
		events := anthropic.ToAnthropicResponsesStreamResponse(ctx, response)
		frames := make([][]byte, 0, len(events))
		for _, event := range events {
			if event == nil {
				continue
			}
			body, err := json.Marshal(event)
			if err != nil {
				return nil, fmt.Errorf("marshal Anthropic stream event")
			}
			// 同协议重建只沿用上游的原始用量事件，保留缺失/零及 iterations 的语义。
			// SDK 已完成内容块状态推进；这里不重算或重复叠加用量。
			if e.anthropicSource && raw != nil && (event.Type == anthropic.AnthropicStreamEventTypeMessageStart || event.Type == anthropic.AnthropicStreamEventTypeMessageDelta) {
				original, ok := rawRequestJSON(raw)
				if !ok {
					return nil, fmt.Errorf("decode Anthropic usage event")
				}
				body = original
			}
			frames = append(frames, frameNamedSSE(string(event.Type), body))
		}
		return frames, nil
	case protocol.Gemini:
		wire := gemini.ToGeminiResponsesStreamResponse(response, e.geminiState)
		if wire == nil {
			return nil, nil
		}
		body, err := json.Marshal(wire)
		if err != nil {
			return nil, fmt.Errorf("marshal Gemini stream response")
		}
		return [][]byte{frameSSE(body)}, nil
	default:
		return nil, fmt.Errorf("unsupported converted stream protocol")
	}
}

func frameNamedSSE(eventName string, payload []byte) []byte {
	if eventName == "" {
		return frameSSE(payload)
	}
	framed := make([]byte, 0, len(eventName)+len(payload)+16)
	framed = append(framed, "event: "...)
	framed = append(framed, eventName...)
	framed = append(framed, '\n')
	framed = append(framed, "data: "...)
	framed = append(framed, payload...)
	framed = append(framed, '\n', '\n')
	return framed
}
