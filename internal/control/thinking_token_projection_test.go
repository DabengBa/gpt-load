package control

import (
	"encoding/json"
	"net/http"
	"testing"

	"gpt-load/internal/requestlog"
)

func TestThinkingTokenControlProjections(t *testing.T) {
	t.Parallel()

	zero := int64(0)
	three := int64(3)
	logReader := &recordingRequestLogReader{pages: []requestlog.Page{{Items: []requestlog.Record{
		{
			RequestID:            "00000000-0000-4000-8000-000000000701",
			ThinkingTokens:       &zero,
			OutputTokens:         10,
			UsageState:           "complete",
			CostState:            "priced",
			PricingCompleteness:  "complete",
			EstimatedCostNanoUSD: 1,
		},
		{
			RequestID:            "00000000-0000-4000-8000-000000000702",
			ThinkingTokens:       nil,
			OutputTokens:         10,
			UsageState:           "complete",
			CostState:            "priced",
			PricingCompleteness:  "complete",
			EstimatedCostNanoUSD: 1,
		},
	}}}}
	recorder := performRequestLogRequest(newRequestLogTestEngine(t, logReader), "test-auth-key", "")
	if recorder.Code != http.StatusOK {
		t.Fatalf("request log response = %d %s", recorder.Code, recorder.Body.String())
	}
	var envelope struct {
		Data struct {
			Items []struct {
				ThinkingTokens *string `json:"thinking_tokens"`
			} `json:"items"`
		} `json:"data"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if len(envelope.Data.Items) != 2 || envelope.Data.Items[0].ThinkingTokens == nil || *envelope.Data.Items[0].ThinkingTokens != "0" || envelope.Data.Items[1].ThinkingTokens != nil {
		t.Fatalf("thinking token projection = %#v", envelope.Data.Items)
	}

	mapped, err := mapUsageAggregate(requestlog.UsageAggregate{OutputTokens: 10, ThinkingTokens: &three})
	if err != nil {
		t.Fatal(err)
	}
	payload, err := json.Marshal(mapped)
	if err != nil {
		t.Fatal(err)
	}
	var usagePayload map[string]json.RawMessage
	if err := json.Unmarshal(payload, &usagePayload); err != nil {
		t.Fatal(err)
	}
	if string(usagePayload["thinking_tokens"]) != "3" {
		t.Fatalf("usage thinking projection = %s", payload)
	}
	mapped, err = mapUsageAggregate(requestlog.UsageAggregate{OutputTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	payload, err = json.Marshal(mapped)
	if err != nil {
		t.Fatal(err)
	}
	unknownPayload := make(map[string]json.RawMessage)
	if err := json.Unmarshal(payload, &unknownPayload); err != nil {
		t.Fatal(err)
	}
	if _, exists := unknownPayload["thinking_tokens"]; exists {
		t.Fatalf("unknown thinking tokens should be omitted: %s", payload)
	}
}
