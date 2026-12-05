package bifrost

import (
	"bytes"
	"encoding/json"
	"fmt"

	"gpt-load/internal/dialect"
	"gpt-load/internal/protocol"
)

// OpenAI Responses SSE probe normalization keeps the terminal payload intact
// while rejecting incomplete or failed streams.
func normalizeOpenAIResponsesProbeSSE(body []byte) ([]byte, error) {
	classifier := dialect.NewOpenAIResponses()
	var terminal []byte
	for offset := 0; offset < len(body); {
		end, complete := firstCompleteNativeSSEEvent(body, offset)
		if !complete {
			return nil, fmt.Errorf("unterminated SSE frame")
		}
		frame := body[offset:end]
		offset = end

		var eventName string
		var dataLines [][]byte
		for _, line := range splitNativeSSELines(frame) {
			if len(line.content) == 0 || line.content[0] == ':' {
				continue
			}
			separator := bytes.IndexByte(line.content, ':')
			field := line.content
			value := []byte(nil)
			if separator >= 0 {
				field = line.content[:separator]
				value = line.content[separator+1:]
				if len(value) > 0 && value[0] == ' ' {
					value = value[1:]
				}
			}
			switch string(field) {
			case "event":
				eventName = string(value)
			case "data":
				dataLines = append(dataLines, value)
			}
		}
		if len(dataLines) == 0 {
			continue
		}
		if terminal != nil {
			return nil, fmt.Errorf("SSE data followed terminal response")
		}
		payload := bytes.Join(dataLines, []byte("\n"))
		classification, err := classifier.ClassifyStreamEvent(dialect.StreamEvent{
			Name: eventName, Payload: payload,
		})
		if err != nil {
			return nil, fmt.Errorf("classify Responses SSE event")
		}
		switch classification.Disposition {
		case dialect.StreamEventContinue:
		case dialect.StreamEventCompleted:
			var event struct {
				Response json.RawMessage `json:"response"`
				Error    json.RawMessage `json:"error"`
			}
			if json.Unmarshal(payload, &event) != nil ||
				(len(event.Error) > 0 && !bytes.Equal(bytes.TrimSpace(event.Error), []byte("null"))) ||
				!validGatewayProtocolProbeResponse(protocol.OpenAIResponses, event.Response) {
				return nil, fmt.Errorf("decode terminal Responses event")
			}
			var response struct {
				Object string `json:"object"`
				Status string `json:"status"`
			}
			if json.Unmarshal(event.Response, &response) != nil ||
				response.Object != "response" || response.Status != "completed" {
				return nil, fmt.Errorf("invalid terminal Responses object")
			}
			terminal = bytes.Clone(event.Response)
		case dialect.StreamEventIncomplete, dialect.StreamEventFailed:
			return nil, responsesProbeError("Responses stream did not complete")
		default:
			return nil, fmt.Errorf("unknown Responses stream disposition")
		}
	}
	if terminal == nil {
		return nil, responsesProbeError("Responses stream ended before terminal event")
	}
	extraction := probeAnswerPresent(protocol.OpenAIResponses, terminal, true)
	if !extraction.valid {
		return nil, responsesProbeError("terminal Responses object is invalid")
	}
	return terminal, nil
}

type responsesProbeError string

func (err responsesProbeError) Error() string { return string(err) }
