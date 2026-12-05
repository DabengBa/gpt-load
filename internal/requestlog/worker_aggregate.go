package requestlog

import (
	"fmt"
	"sort"

	"gorm.io/gorm"

	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/pricing"

	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

func buildUsageAggregationJournals(
	rows []models.RequestLog,
) ([]models.UsageAggregationJournal, error) {
	journals := make([]models.UsageAggregationJournal, 0, len(rows))
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		deltas, err := buildUsageStatDeltas([]models.RequestLog{row})
		if err != nil {
			return nil, err
		}
		if len(deltas) != 1 {
			return nil, fmt.Errorf("build usage journal %q: unexpected delta count", row.ID)
		}
		for key, delta := range deltas {
			journals = append(journals, models.UsageAggregationJournal{
				RequestID:                    row.ID,
				BucketStartMS:                key.BucketStartMS,
				AccessKeyID:                  key.AccessKeyID,
				ChannelID:                    key.ChannelID,
				GroupID:                      key.GroupID,
				CredentialID:                 key.CredentialID,
				Model:                        key.Model,
				ClientModel:                  key.ClientModel,
				RequestCount:                 delta.RequestCount,
				SuccessCount:                 delta.SuccessCount,
				FailureCount:                 delta.FailureCount,
				UncachedInputTokens:          delta.UncachedInputTokens,
				OutputTokens:                 delta.OutputTokens,
				ThinkingTokens:               delta.ThinkingTokens,
				SuccessOutputTokens:          delta.SuccessOutputTokens,
				SuccessDurationMsTotal:       delta.SuccessDurationMsTotal,
				SuccessEfficiencySampleCount: delta.SuccessEfficiencySampleCount,
				CacheReadTokens:              delta.CacheReadTokens,
				CacheWrite5MTokens:           delta.CacheWrite5MTokens,
				CacheWrite1HTokens:           delta.CacheWrite1HTokens,
				CacheWriteUnknownTokens:      delta.CacheWriteUnknownTokens,
				EstimatedCostNanoUSD:         delta.EstimatedCostNanoUSD,
				DurationMsTotal:              delta.DurationMsTotal,
				DurationSampleCount:          delta.DurationSampleCount,
				FirstResponseMsTotal:         delta.FirstResponseMsTotal,
				FirstResponseSampleCount:     delta.FirstResponseSampleCount,
				UsageMissingCount:            delta.UsageMissingCount,
				PartialCount:                 delta.PartialCount,
				UnpricedRequestCount:         delta.UnpricedRequestCount,
				PricingPartialCount:          delta.PricingPartialCount,
			})
		}
	}
	return journals, nil
}

func buildUsageAttemptAggregationJournals(
	rows []models.RequestLog,
) ([]models.UsageAttemptAggregationJournal, error) {
	journals := make([]models.UsageAttemptAggregationJournal, 0)
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		bucketStartMS, err := epochms.AlignDown(
			row.CompletedAtMS,
			epochms.MillisecondsPerHour,
		)
		if err != nil {
			return nil, fmt.Errorf("aggregate request attempt %q completion time: %w", row.ID, err)
		}
		for _, attempt := range row.AttemptRows {
			if attempt.DispatchState == string(execution.DispatchLocal) {
				continue
			}
			if attempt.GroupID == 0 || attempt.CredentialID == 0 {
				return nil, fmt.Errorf("aggregate request attempt %q: route identity is incomplete", row.ID)
			}
			failureCount := int64(0)
			if attempt.FailureCategory != string(telemetry.FailureCategoryOK) {
				failureCount = 1
			}
			feedbackCounts := UsageAttemptAggregate{AttemptCount: 1}
			switch health.FeedbackStatus(attempt.FeedbackStatus) {
			case health.FeedbackStatusUnassessed:
			case health.FeedbackStatusNormal:
				feedbackCounts.NormalAttemptCount = 1
			case health.FeedbackStatusSlow:
				feedbackCounts.SlowAttemptCount = 1
			case health.FeedbackStatusFaulty:
				feedbackCounts.FaultyAttemptCount = 1
			default:
				return nil, fmt.Errorf(
					"aggregate request attempt %q sequence %d: invalid feedback status %q",
					row.ID,
					attempt.Sequence,
					attempt.FeedbackStatus,
				)
			}
			journals = append(journals, models.UsageAttemptAggregationJournal{
				RequestID:          row.ID,
				Sequence:           attempt.Sequence,
				BucketStartMS:      bucketStartMS,
				AccessKeyID:        row.AccessKeyID,
				GroupID:            attempt.GroupID,
				ChannelID:          attempt.ChannelID,
				CredentialID:       attempt.CredentialID,
				Model:              attempt.UpstreamModel,
				ClientModel:        row.ClientModel,
				AttemptCount:       1,
				FailureCount:       failureCount,
				NormalAttemptCount: feedbackCounts.NormalAttemptCount,
				SlowAttemptCount:   feedbackCounts.SlowAttemptCount,
				FaultyAttemptCount: feedbackCounts.FaultyAttemptCount,
			})
		}
	}
	return journals, nil
}

func buildUsageJournalDeltas(
	journals []models.UsageAggregationJournal,
) (map[usageStatKey]usageStatDelta, error) {
	deltas := make(map[usageStatKey]usageStatDelta)
	for _, journal := range journals {
		key := usageStatKey{
			BucketStartMS: journal.BucketStartMS,
			AccessKeyID:   journal.AccessKeyID,
			ChannelID:     journal.ChannelID,
			GroupID:       journal.GroupID,
			CredentialID:  journal.CredentialID,
			Model:         journal.Model,
			ClientModel:   journal.ClientModel,
		}
		delta := deltas[key]
		for _, field := range []struct {
			name   string
			target *int64
			value  int64
		}{
			{name: "request_count", target: &delta.RequestCount, value: journal.RequestCount},
			{name: "success_count", target: &delta.SuccessCount, value: journal.SuccessCount},
			{name: "failure_count", target: &delta.FailureCount, value: journal.FailureCount},
			{name: "uncached_input_tokens", target: &delta.UncachedInputTokens, value: journal.UncachedInputTokens},
			{name: "output_tokens", target: &delta.OutputTokens, value: journal.OutputTokens},
			{name: "success_output_tokens", target: &delta.SuccessOutputTokens, value: journal.SuccessOutputTokens},
			{name: "success_duration_ms_total", target: &delta.SuccessDurationMsTotal, value: journal.SuccessDurationMsTotal},
			{name: "success_efficiency_sample_count", target: &delta.SuccessEfficiencySampleCount, value: journal.SuccessEfficiencySampleCount},
			{name: "cache_read_tokens", target: &delta.CacheReadTokens, value: journal.CacheReadTokens},
			{name: "cache_write_5m_tokens", target: &delta.CacheWrite5MTokens, value: journal.CacheWrite5MTokens},
			{name: "cache_write_1h_tokens", target: &delta.CacheWrite1HTokens, value: journal.CacheWrite1HTokens},
			{name: "cache_write_unknown_tokens", target: &delta.CacheWriteUnknownTokens, value: journal.CacheWriteUnknownTokens},
			{name: "usage_missing_count", target: &delta.UsageMissingCount, value: journal.UsageMissingCount},
			{name: "partial_count", target: &delta.PartialCount, value: journal.PartialCount},
			{name: "unpriced_request_count", target: &delta.UnpricedRequestCount, value: journal.UnpricedRequestCount},
			{name: "pricing_partial_count", target: &delta.PricingPartialCount, value: journal.PricingPartialCount},
			{name: "duration_ms_total", target: &delta.DurationMsTotal, value: journal.DurationMsTotal},
			{name: "duration_sample_count", target: &delta.DurationSampleCount, value: journal.DurationSampleCount},
			{name: "first_response_ms_total", target: &delta.FirstResponseMsTotal, value: journal.FirstResponseMsTotal},
			{name: "first_response_sample_count", target: &delta.FirstResponseSampleCount, value: journal.FirstResponseSampleCount},
		} {
			if err := checkedInt64Add(field.target, field.value, field.name); err != nil {
				return nil, err
			}
		}
		if delta.DurationSampleCount > delta.RequestCount || delta.SuccessEfficiencySampleCount > delta.SuccessCount {
			return nil, fmt.Errorf("aggregate usage journal duration_sample_count exceeds request_count")
		}
		if delta.FirstResponseSampleCount > delta.RequestCount {
			return nil, fmt.Errorf("aggregate usage journal first_response_sample_count exceeds request_count")
		}
		cost, ok := pricing.CheckedAddNanoUSD(
			pricing.NanoUSD(delta.EstimatedCostNanoUSD),
			pricing.NanoUSD(journal.EstimatedCostNanoUSD),
		)
		if !ok {
			return nil, fmt.Errorf(
				"aggregate usage journal estimated_cost_nano_usd: checked addition failed",
			)
		}
		delta.EstimatedCostNanoUSD = int64(cost)
		if err := delta.addThinkingTokens(journal.ThinkingTokens); err != nil {
			return nil, err
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func buildUsageStatDeltas(rows []models.RequestLog) (map[usageStatKey]usageStatDelta, error) {
	deltas := make(map[usageStatKey]usageStatDelta)
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		bucketStartMS, err := epochms.AlignDown(
			row.CompletedAtMS,
			epochms.MillisecondsPerHour,
		)
		if err != nil {
			return nil, fmt.Errorf("aggregate request log %q completion time: %w", row.ID, err)
		}
		key := usageStatKey{
			BucketStartMS: bucketStartMS,
			AccessKeyID:   row.AccessKeyID,
			ChannelID:     row.ChannelID,
			GroupID:       row.GroupID,
			CredentialID:  row.CredentialID,
			Model:         row.UpstreamModel,
			ClientModel:   row.ClientModel,
		}
		delta := deltas[key]
		if err := delta.addRow(row); err != nil {
			return nil, err
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func (delta *usageStatDelta) addRow(row models.RequestLog) error {
	if err := checkedInt64Add(&delta.RequestCount, 1, "request_count"); err != nil {
		return err
	}
	switch row.Status {
	case string(telemetry.RequestStatusSuccess):
		if err := checkedInt64Add(&delta.SuccessCount, 1, "success_count"); err != nil {
			return err
		}
	case string(telemetry.RequestStatusError),
		string(telemetry.RequestStatusIncomplete),
		string(telemetry.RequestStatusCanceled):
		if err := checkedInt64Add(&delta.FailureCount, 1, "failure_count"); err != nil {
			return err
		}
	default:
		return fmt.Errorf("aggregate request log %q: invalid status %q", row.ID, row.Status)
	}

	if err := checkedInt64Add(&delta.DurationMsTotal, row.DurationMs, "duration_ms_total"); err != nil {
		return err
	}
	if err := checkedInt64Add(&delta.DurationSampleCount, 1, "duration_sample_count"); err != nil {
		return err
	}
	if row.Status == string(telemetry.RequestStatusSuccess) &&
		row.UsageState == string(usage.StateComplete) && row.OutputTokens > 0 && row.DurationMs > 0 {
		if err := checkedInt64Add(&delta.SuccessOutputTokens, row.OutputTokens, "success_output_tokens"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.SuccessDurationMsTotal, row.DurationMs, "success_duration_ms_total"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.SuccessEfficiencySampleCount, 1, "success_efficiency_sample_count"); err != nil {
			return err
		}
	}
	if row.FirstResponseMs != nil {
		if err := checkedInt64Add(&delta.FirstResponseMsTotal, *row.FirstResponseMs, "first_response_ms_total"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.FirstResponseSampleCount, 1, "first_response_sample_count"); err != nil {
			return err
		}
	}

	return delta.addUsageState(row)
}

func (delta *usageStatDelta) addUsageState(row models.RequestLog) error {
	switch row.UsageState {
	case string(usage.StateMissing):
		if err := checkedInt64Add(&delta.UsageMissingCount, 1, "usage_missing_count"); err != nil {
			return err
		}
	case string(usage.StatePartial):
		if err := checkedInt64Add(&delta.PartialCount, 1, "partial_count"); err != nil {
			return err
		}
	case string(usage.StateComplete), string(usage.StateNotApplicable):
	default:
		return fmt.Errorf("aggregate request log %q: invalid usage state %q", row.ID, row.UsageState)
	}
	if (row.UsageState == string(usage.StateComplete) ||
		row.UsageState == string(usage.StatePartial)) &&
		row.CostState == string(pricing.CostStateUnpriced) {
		if err := checkedInt64Add(&delta.UnpricedRequestCount, 1, "unpriced_request_count"); err != nil {
			return err
		}
	}
	if row.CostState == string(pricing.CostStatePriced) &&
		row.PricingCompleteness == string(pricing.CompletenessPartial) {
		if err := checkedInt64Add(&delta.PricingPartialCount, 1, "pricing_partial_count"); err != nil {
			return err
		}
	}
	if err := validatePersistedPricingState(row); err != nil {
		return fmt.Errorf("aggregate request log %q: %w", row.ID, err)
	}

	if row.UsageState != string(usage.StateComplete) &&
		row.UsageState != string(usage.StatePartial) {
		return nil
	}
	if err := delta.addUsageTokens(row); err != nil {
		return err
	}
	if row.CostState != string(pricing.CostStatePriced) {
		return nil
	}
	cost, ok := pricing.CheckedAddNanoUSD(
		pricing.NanoUSD(delta.EstimatedCostNanoUSD),
		pricing.NanoUSD(row.EstimatedCostNanoUSD),
	)
	if !ok {
		return fmt.Errorf("aggregate usage stat estimated_cost_nano_usd: checked addition failed")
	}
	delta.EstimatedCostNanoUSD = int64(cost)
	return nil
}

func (delta *usageStatDelta) addUsageTokens(row models.RequestLog) error {
	for _, field := range []struct {
		name   string
		target *int64
		value  int64
	}{
		{name: "uncached_input_tokens", target: &delta.UncachedInputTokens, value: row.UncachedInputTokens},
		{name: "output_tokens", target: &delta.OutputTokens, value: row.OutputTokens},
		{name: "cache_read_tokens", target: &delta.CacheReadTokens, value: row.CacheReadTokens},
		{name: "cache_write_5m_tokens", target: &delta.CacheWrite5MTokens, value: row.CacheWrite5MTokens},
		{name: "cache_write_1h_tokens", target: &delta.CacheWrite1HTokens, value: row.CacheWrite1HTokens},
		{name: "cache_write_unknown_tokens", target: &delta.CacheWriteUnknownTokens, value: row.CacheWriteUnknownTokens},
	} {
		if err := checkedInt64Add(field.target, field.value, field.name); err != nil {
			return err
		}
	}
	if err := delta.addThinkingTokens(row.ThinkingTokens); err != nil {
		return err
	}
	return nil
}

func (delta *usageStatDelta) addThinkingTokens(value *int64) error {
	if value == nil {
		return nil
	}
	if delta.ThinkingTokens == nil {
		copied := *value
		delta.ThinkingTokens = &copied
		return nil
	}
	added, ok := usage.CheckedAdd(*delta.ThinkingTokens, *value)
	if !ok {
		return fmt.Errorf("aggregate thinking tokens: checked addition failed")
	}
	delta.ThinkingTokens = &added
	return nil
}

func validatePersistedPricingState(row models.RequestLog) error {
	for _, value := range [...]int64{
		row.UncachedInputTokens,
		row.OutputTokens,
		row.CacheReadTokens,
		row.CacheWrite5MTokens,
		row.CacheWrite1HTokens,
		row.CacheWriteUnknownTokens,
	} {
		if value < 0 {
			return fmt.Errorf("negative token value")
		}
	}
	if _, ok := usage.CheckedTotal(usage.Tokens{
		UncachedInput:     row.UncachedInputTokens,
		Output:            row.OutputTokens,
		CacheRead:         row.CacheReadTokens,
		CacheWrite5M:      row.CacheWrite5MTokens,
		CacheWrite1H:      row.CacheWrite1HTokens,
		CacheWriteUnknown: row.CacheWriteUnknownTokens,
	}); !ok {
		return fmt.Errorf("token total overflows int64")
	}
	return validateFrozenPricingState(
		usage.State(row.UsageState),
		pricing.CostState(row.CostState),
		pricing.Completeness(row.PricingCompleteness),
		row.EstimatedCostNanoUSD,
	)
}

func checkedInt64Add(target *int64, value int64, field string) error {
	total, ok := usage.CheckedAdd(*target, value)
	if !ok {
		return fmt.Errorf("aggregate usage stat %s: checked addition failed", field)
	}
	*target = total
	return nil
}

func sortedUsageStatKeys(deltas map[usageStatKey]usageStatDelta) []usageStatKey {
	keys := make([]usageStatKey, 0, len(deltas))
	for key := range deltas {
		keys = append(keys, key)
	}
	sort.Slice(keys, func(left, right int) bool {
		if keys[left].BucketStartMS != keys[right].BucketStartMS {
			return keys[left].BucketStartMS < keys[right].BucketStartMS
		}
		if keys[left].AccessKeyID != keys[right].AccessKeyID {
			return keys[left].AccessKeyID < keys[right].AccessKeyID
		}
		if keys[left].ChannelID != keys[right].ChannelID {
			return keys[left].ChannelID < keys[right].ChannelID
		}
		if keys[left].GroupID != keys[right].GroupID {
			return keys[left].GroupID < keys[right].GroupID
		}
		if keys[left].CredentialID != keys[right].CredentialID {
			return keys[left].CredentialID < keys[right].CredentialID
		}
		if keys[left].Model != keys[right].Model {
			return keys[left].Model < keys[right].Model
		}
		return keys[left].ClientModel < keys[right].ClientModel
	})
	return keys
}

func queryExistingUsageStats(
	tx *gorm.DB,
	keys []usageStatKey,
) (map[usageStatKey]models.UsageStat, error) {
	query := tx.Model(&models.UsageStat{})
	for index, key := range keys {
		if index == 0 {
			query = query.Where(
				"bucket_start_ms = ? AND access_key_id = ? AND channel_id = ? AND group_id = ? AND credential_id = ? AND model = ? AND client_model = ?",
				key.BucketStartMS,
				key.AccessKeyID,
				key.ChannelID,
				key.GroupID,
				key.CredentialID,
				key.Model,
				key.ClientModel,
			)
			continue
		}
		query = query.Or(
			"bucket_start_ms = ? AND access_key_id = ? AND channel_id = ? AND group_id = ? AND credential_id = ? AND model = ? AND client_model = ?",
			key.BucketStartMS,
			key.AccessKeyID,
			key.ChannelID,
			key.GroupID,
			key.CredentialID,
			key.Model,
			key.ClientModel,
		)
	}
	var rows []models.UsageStat
	if err := query.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query existing usage stats: %w", err)
	}
	existing := make(map[usageStatKey]models.UsageStat, len(rows))
	for _, row := range rows {
		key := usageStatKey{
			BucketStartMS: row.BucketStartMS,
			AccessKeyID:   row.AccessKeyID,
			ChannelID:     row.ChannelID,
			GroupID:       row.GroupID,
			CredentialID:  row.CredentialID,
			Model:         row.Model,
			ClientModel:   row.ClientModel,
		}
		existing[key] = row
	}
	return existing, nil
}

func checkedUsageStatTotal(
	existing models.UsageStat,
	delta usageStatDelta,
) (models.UsageStat, error) {
	if existing.DurationSampleCount > existing.RequestCount ||
		delta.DurationSampleCount > delta.RequestCount ||
		existing.FirstResponseSampleCount > existing.RequestCount ||
		delta.FirstResponseSampleCount > delta.RequestCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat sample count exceeds request_count")
	}
	total := existing
	for _, field := range []struct {
		name  string
		left  int64
		right int64
		set   func(int64)
	}{
		{name: "duration_ms_total", left: existing.DurationMsTotal, right: delta.DurationMsTotal, set: func(value int64) { total.DurationMsTotal = value }},
		{name: "duration_sample_count", left: existing.DurationSampleCount, right: delta.DurationSampleCount, set: func(value int64) { total.DurationSampleCount = value }},
		{name: "first_response_ms_total", left: existing.FirstResponseMsTotal, right: delta.FirstResponseMsTotal, set: func(value int64) { total.FirstResponseMsTotal = value }},
		{name: "first_response_sample_count", left: existing.FirstResponseSampleCount, right: delta.FirstResponseSampleCount, set: func(value int64) { total.FirstResponseSampleCount = value }},
		{name: "request_count", left: existing.RequestCount, right: delta.RequestCount, set: func(value int64) { total.RequestCount = value }},
		{name: "success_count", left: existing.SuccessCount, right: delta.SuccessCount, set: func(value int64) { total.SuccessCount = value }},
		{name: "failure_count", left: existing.FailureCount, right: delta.FailureCount, set: func(value int64) { total.FailureCount = value }},
		{name: "uncached_input_tokens", left: existing.UncachedInputTokens, right: delta.UncachedInputTokens, set: func(value int64) { total.UncachedInputTokens = value }},
		{name: "output_tokens", left: existing.OutputTokens, right: delta.OutputTokens, set: func(value int64) { total.OutputTokens = value }},
		{name: "success_output_tokens", left: existing.SuccessOutputTokens, right: delta.SuccessOutputTokens, set: func(value int64) { total.SuccessOutputTokens = value }},
		{name: "success_duration_ms_total", left: existing.SuccessDurationMsTotal, right: delta.SuccessDurationMsTotal, set: func(value int64) { total.SuccessDurationMsTotal = value }},
		{name: "success_efficiency_sample_count", left: existing.SuccessEfficiencySampleCount, right: delta.SuccessEfficiencySampleCount, set: func(value int64) { total.SuccessEfficiencySampleCount = value }},
		{name: "cache_read_tokens", left: existing.CacheReadTokens, right: delta.CacheReadTokens, set: func(value int64) { total.CacheReadTokens = value }},
		{name: "cache_write_5m_tokens", left: existing.CacheWrite5MTokens, right: delta.CacheWrite5MTokens, set: func(value int64) { total.CacheWrite5MTokens = value }},
		{name: "cache_write_1h_tokens", left: existing.CacheWrite1HTokens, right: delta.CacheWrite1HTokens, set: func(value int64) { total.CacheWrite1HTokens = value }},
		{name: "cache_write_unknown_tokens", left: existing.CacheWriteUnknownTokens, right: delta.CacheWriteUnknownTokens, set: func(value int64) { total.CacheWriteUnknownTokens = value }},
		{name: "usage_missing_count", left: existing.UsageMissingCount, right: delta.UsageMissingCount, set: func(value int64) { total.UsageMissingCount = value }},
		{name: "partial_count", left: existing.PartialCount, right: delta.PartialCount, set: func(value int64) { total.PartialCount = value }},
		{name: "unpriced_request_count", left: existing.UnpricedRequestCount, right: delta.UnpricedRequestCount, set: func(value int64) { total.UnpricedRequestCount = value }},
		{name: "pricing_partial_count", left: existing.PricingPartialCount, right: delta.PricingPartialCount, set: func(value int64) { total.PricingPartialCount = value }},
	} {
		value, ok := usage.CheckedAdd(field.left, field.right)
		if !ok {
			return models.UsageStat{}, fmt.Errorf(
				"calculate absolute usage stat %s: checked addition failed",
				field.name,
			)
		}
		field.set(value)
	}
	cost, ok := pricing.CheckedAddNanoUSD(
		pricing.NanoUSD(existing.EstimatedCostNanoUSD),
		pricing.NanoUSD(delta.EstimatedCostNanoUSD),
	)
	if !ok {
		return models.UsageStat{}, fmt.Errorf(
			"calculate absolute usage stat estimated_cost_nano_usd: checked addition failed",
		)
	}
	total.EstimatedCostNanoUSD = int64(cost)
	if existing.ThinkingTokens == nil && delta.ThinkingTokens == nil {
		total.ThinkingTokens = nil
	} else if existing.ThinkingTokens == nil {
		copied := *delta.ThinkingTokens
		total.ThinkingTokens = &copied
	} else if delta.ThinkingTokens == nil {
		copied := *existing.ThinkingTokens
		total.ThinkingTokens = &copied
	} else {
		added, ok := usage.CheckedAdd(*existing.ThinkingTokens, *delta.ThinkingTokens)
		if !ok {
			return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat thinking tokens: checked addition failed")
		}
		total.ThinkingTokens = &added
	}
	if total.ThinkingTokens != nil && *total.ThinkingTokens > total.OutputTokens {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat thinking tokens exceed output")
	}
	if total.DurationSampleCount > total.RequestCount || total.SuccessEfficiencySampleCount > total.SuccessCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat duration_sample_count exceeds request_count")
	}
	if total.FirstResponseSampleCount > total.RequestCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat first_response_sample_count exceeds request_count")
	}
	return total, nil
}
