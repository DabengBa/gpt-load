package bifrost

import (
	"encoding/json"
	"fmt"

	"gpt-load/internal/protocol"
)

func marshalClientWire(clientProtocol protocol.Protocol, value any) ([]byte, error) {
	body, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("marshal converted response")
	}
	if clientProtocol != protocol.OpenAIResponses {
		return body, nil
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil {
		return nil, fmt.Errorf("sanitize converted OpenAI response")
	}
	delete(object, "extra_fields")
	delete(object, "provider_extra_fields")
	if rawUsage := object["usage"]; len(rawUsage) > 0 {
		var usageObject map[string]json.RawMessage
		if json.Unmarshal(rawUsage, &usageObject) == nil {
			delete(usageObject, "cost")
			object["usage"], _ = json.Marshal(usageObject)
		}
	}
	body, err = json.Marshal(object)
	if err != nil {
		return nil, fmt.Errorf("marshal sanitized OpenAI response")
	}
	return body, nil
}
