package requestlog

import (
	"testing"
	"time"

	"gpt-load/internal/platform/redact"
	"gpt-load/internal/storage/models"
	"gpt-load/internal/usage"
)

func TestThinkingTokensPersistAndAggregateReportedOnly(t *testing.T) {
	event := channelScopedEvent(t, "00000000-0000-4000-8000-000000000777")
	event.Usage.Result, event.Usage.Pricing = billedObservation(t, "thinking-model", 20, 1_000_000, usage.StateComplete)
	event.Usage.Result.Tokens.Output = 20
	event.Usage.Result.Tokens.Thinking = 8
	event.Usage.Result.Tokens.ThinkingPresent = true
	event.Usage.AttemptSequence = 1
	event.Attempts[0].Usage = event.Usage.Result
	event.Attempts[0].Pricing = event.Usage.Pricing
	event.UpstreamModel = "thinking-model"
	event.UpstreamReportedModel = "thinking-model"
	event.Attempts[0].UpstreamModel = "thinking-model"
	row, err := mapEvent(redact.New(), event)
	if err != nil {
		t.Fatal(err)
	}
	if row.ThinkingTokens == nil || *row.ThinkingTokens != 8 {
		t.Fatalf("mapped thinking tokens = %+v, want 8", row.ThinkingTokens)
	}

	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	for range 2 {
		if err := service.writer.WriteBatch(t.Context(), []models.RequestLog{row}); err != nil {
			t.Fatal(err)
		}
	}
	detail, err := service.Get(t.Context(), row.ID)
	if err != nil || detail.ThinkingTokens == nil || *detail.ThinkingTokens != 8 {
		t.Fatalf("detail thinking tokens = %+v err=%v", detail, err)
	}
	from := event.CompletedAt.Truncate(time.Hour)
	report, err := service.QueryUsage(t.Context(), UsageQuery{
		FromMS: from.UnixMilli(), ToMS: from.Add(time.Hour).UnixMilli(), Granularity: UsageGranularityHour,
	})
	if err != nil || report.Summary.RequestCount != 1 || report.Summary.ThinkingTokens == nil || *report.Summary.ThinkingTokens != 8 {
		t.Fatalf("aggregate thinking tokens = %+v err=%v", report, err)
	}
}

func TestThinkingTokensAggregateUnknownWhenNoRowReportsThem(t *testing.T) {
	event := channelScopedEvent(t, "00000000-0000-4000-8000-000000000778")
	event.Usage.Result, event.Usage.Pricing = billedObservation(t, "thinking-model", 10, 1_000_000, usage.StateComplete)
	event.Usage.Result.Tokens.Output = 10
	event.UpstreamModel = "thinking-model"
	event.UpstreamReportedModel = "thinking-model"
	event.Attempts[0].UpstreamModel = "thinking-model"
	row, err := mapEvent(redact.New(), event)
	if err != nil {
		t.Fatal(err)
	}
	if row.ThinkingTokens != nil {
		t.Fatalf("unreported thinking tokens = %+v, want nil", row.ThinkingTokens)
	}
	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	if err := service.writer.WriteBatch(t.Context(), []models.RequestLog{row}); err != nil {
		t.Fatal(err)
	}
	detail, err := service.Get(t.Context(), row.ID)
	if err != nil || detail.ThinkingTokens != nil {
		t.Fatalf("unreported detail thinking tokens = %+v err=%v", detail, err)
	}
	from := event.CompletedAt.Truncate(time.Hour)
	report, err := service.QueryUsage(t.Context(), UsageQuery{
		FromMS: from.UnixMilli(), ToMS: from.Add(time.Hour).UnixMilli(), Granularity: UsageGranularityHour,
	})
	if err != nil || report.Summary.ThinkingTokens != nil {
		t.Fatalf("unreported aggregate thinking tokens = %+v err=%v", report, err)
	}
}

func TestThinkingTokensAggregateOnlyReportedValues(t *testing.T) {
	makeRow := func(requestID string, withThinking bool) models.RequestLog {
		t.Helper()
		event := channelScopedEvent(t, requestID)
		event.Usage.Result, event.Usage.Pricing = billedObservation(t, "thinking-model", 20, 1_000_000, usage.StateComplete)
		event.Usage.Result.Tokens.Output = 20
		event.Usage.Result.Tokens.Thinking = 4
		event.Usage.Result.Tokens.ThinkingPresent = withThinking
		event.Usage.AttemptSequence = 1
		event.Attempts[0].Usage = event.Usage.Result
		event.Attempts[0].Pricing = event.Usage.Pricing
		event.UpstreamModel = "thinking-model"
		event.UpstreamReportedModel = "thinking-model"
		event.Attempts[0].UpstreamModel = "thinking-model"
		row, err := mapEvent(redact.New(), event)
		if err != nil {
			t.Fatal(err)
		}
		return row
	}

	known := makeRow("00000000-0000-4000-8000-000000000779", true)
	unknown := makeRow("00000000-0000-4000-8000-000000000780", false)
	if known.ThinkingTokens == nil || *known.ThinkingTokens != 4 || unknown.ThinkingTokens != nil {
		t.Fatalf("mapped thinking tokens = %+v / %+v", known.ThinkingTokens, unknown.ThinkingTokens)
	}

	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	if err := service.writer.WriteBatch(t.Context(), []models.RequestLog{known, unknown}); err != nil {
		t.Fatal(err)
	}
	from := time.UnixMilli(known.CompletedAtMS).Truncate(time.Hour)
	report, err := service.QueryUsage(t.Context(), UsageQuery{
		FromMS: from.UnixMilli(), ToMS: from.Add(time.Hour).UnixMilli(), Granularity: UsageGranularityHour,
	})
	if err != nil || report.Summary.RequestCount != 2 || report.Summary.ThinkingTokens == nil || *report.Summary.ThinkingTokens != 4 {
		t.Fatalf("mixed aggregate thinking tokens = %+v err=%v", report, err)
	}
}
