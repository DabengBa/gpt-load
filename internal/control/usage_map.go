package control

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/pricing"
	"gpt-load/internal/requestlog"
	"gpt-load/internal/usage"
)

func mapUsageSeries(result *usageResponse, report requestlog.UsageReport) error {
	for _, point := range report.Series {
		if err := validateSafeMilliseconds(point.BucketStartMS); err != nil {
			return fmt.Errorf("map usage bucket_start_ms: %w", err)
		}
		if err := validateSafeMilliseconds(point.BucketEndMS); err != nil {
			return fmt.Errorf("map usage bucket_end_ms: %w", err)
		}
		aggregate, err := mapUsageAggregate(point.UsageAggregate)
		if err != nil {
			return err
		}
		result.Series = append(result.Series, usageSeriesResponse{
			BucketStartMS:          point.BucketStartMS,
			BucketEndMS:            point.BucketEndMS,
			usageAggregateResponse: aggregate,
		})
	}
	return nil
}

func mapUsageDistributionViews(result *usageResponse, report requestlog.UsageReport, accessKeyScoped bool) error {
	if !accessKeyScoped {
		result.Distributions.Group = make(map[requestlog.UsageDistributionMetric]usageDistributionResponse, 3)
		result.Distributions.AccessKey = make(map[requestlog.UsageDistributionMetric]usageDistributionResponse, 3)
	}
	for _, dimension := range []requestlog.UsageDistributionDimension{
		requestlog.UsageDistributionDimensionGroup,
		requestlog.UsageDistributionDimensionModel,
		requestlog.UsageDistributionDimensionAccessKey,
	} {
		if accessKeyScoped && dimension != requestlog.UsageDistributionDimensionModel {
			continue
		}
		for _, metric := range []requestlog.UsageDistributionMetric{
			requestlog.UsageDistributionMetricRequests,
			requestlog.UsageDistributionMetricTokens,
			requestlog.UsageDistributionMetricCost,
		} {
			distribution, ok := report.Distributions.Get(dimension, metric)
			if !ok {
				return fmt.Errorf("map usage response: distribution view unavailable")
			}
			if distribution.Dimension != dimension || distribution.Metric != metric {
				return fmt.Errorf("map usage response: distribution metadata mismatch")
			}
			mapped, err := mapUsageDistribution(distribution)
			if err != nil {
				return err
			}
			if err := validateMappedUsageDistribution(result.Summary, mapped); err != nil {
				return err
			}
			switch dimension {
			case requestlog.UsageDistributionDimensionGroup:
				result.Distributions.Group[metric] = mapped
			case requestlog.UsageDistributionDimensionModel:
				result.Distributions.Model[metric] = mapped
			case requestlog.UsageDistributionDimensionAccessKey:
				result.Distributions.AccessKey[metric] = mapped
			}
		}
	}
	return nil
}

func mapUsageBreakdown(
	source requestlog.UsageBreakdown,
	accessKeyScoped bool,
	includeHistory bool,
	summary usageAggregateResponse,
) (usageBreakdownResponse, error) {
	wantScope := "admin"
	if accessKeyScoped {
		wantScope = "access_key"
	}
	if source.Scope != wantScope {
		return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: scope mismatch")
	}
	total, err := mapUsageAggregate(source.Total)
	if err != nil {
		return usageBreakdownResponse{}, err
	}
	attemptTotal, err := mapUsageAttemptAggregate(source.AttemptTotal)
	if err != nil {
		return usageBreakdownResponse{}, err
	}
	if total != summary {
		return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: total mismatch with summary")
	}
	result := usageBreakdownResponse{
		Scope:        source.Scope,
		Rows:         make([]usageBreakdownRowResponse, 0, len(source.Rows)),
		Total:        total,
		AttemptTotal: attemptTotal,
		Pagination: usagePaginationResponse{
			Page: source.Pagination.Page, PageSize: source.Pagination.PageSize,
			TotalItems: source.Pagination.TotalItems, TotalPages: source.Pagination.TotalPages,
		},
	}
	if err := validateUsageBreakdownPagination(result.Pagination, len(source.Rows)); err != nil {
		return usageBreakdownResponse{}, err
	}
	type identity struct {
		model, clientModel, channel string
		group                       uint
	}
	seen := make(map[identity]struct{}, len(source.Rows))
	for _, row := range source.Rows {
		if !validUsageModel(row.Model) {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: invalid model")
		}
		if row.ClientModel != "" && !validUsageModel(row.ClientModel) {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: invalid client model")
		}
		if row.GroupID != nil && uint64(*row.GroupID) > uint64(maxSafeInteger) {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: unsafe group")
		}
		if accessKeyScoped && (row.GroupID != nil || row.ChannelID != nil) {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: access-key row contains admin identity")
		}
		if !accessKeyScoped && (row.GroupID == nil || row.ChannelID == nil) {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: admin row is missing identity")
		}
		key := identity{model: row.Model, clientModel: row.ClientModel}
		if row.GroupID != nil {
			key.group = *row.GroupID
		}
		if row.ChannelID != nil {
			key.channel = *row.ChannelID
		}
		if _, exists := seen[key]; exists {
			return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: duplicate identity")
		}
		seen[key] = struct{}{}
		aggregate, err := mapUsageAggregate(row.UsageAggregate)
		if err != nil {
			return usageBreakdownResponse{}, err
		}
		attemptAggregate, err := mapUsageAttemptAggregate(row.UsageAttemptAggregate)
		if err != nil {
			return usageBreakdownResponse{}, err
		}
		var history *[]usageHistoryPointResponse
		if includeHistory {
			points := make([]usageHistoryPointResponse, 0, len(row.History))
			for _, point := range row.History {
				if validateSafeMilliseconds(point.BucketStartMS) != nil || validateSafeMilliseconds(point.BucketEndMS) != nil ||
					point.BucketEndMS <= point.BucketStartMS || point.RequestCount < 0 || point.RequestCount > maxSafeInteger ||
					point.SuccessCount < 0 || point.SuccessCount > point.RequestCount {
					return usageBreakdownResponse{}, fmt.Errorf("map usage breakdown: invalid history")
				}
				points = append(points, usageHistoryPointResponse{point.BucketStartMS, point.BucketEndMS, point.RequestCount, point.SuccessCount})
			}
			history = &points
		}
		result.Rows = append(result.Rows, usageBreakdownRowResponse{
			Model: row.Model, ClientModel: nullableRequestLogModel(row.ClientModel), GroupID: row.GroupID, ChannelID: row.ChannelID,
			History:                history,
			usageAggregateResponse: aggregate, usageAttemptAggregateResponse: attemptAggregate,
		})
	}
	return result, nil
}

func validateUsageBreakdownPagination(pagination usagePaginationResponse, rowCount int) error {
	if pagination.Page < 1 ||
		(pagination.PageSize != 20 && pagination.PageSize != 50 && pagination.PageSize != 100) ||
		pagination.TotalItems < 0 || pagination.TotalPages < 0 ||
		uint64(pagination.Page) > uint64(maxSafeInteger) ||
		uint64(pagination.TotalItems) > uint64(maxSafeInteger) ||
		uint64(pagination.TotalPages) > uint64(maxSafeInteger) {
		return fmt.Errorf("map usage breakdown: invalid pagination")
	}
	expectedTotalPages := 0
	if pagination.TotalItems > 0 {
		expectedTotalPages = (pagination.TotalItems-1)/pagination.PageSize + 1
	}
	if pagination.TotalPages != expectedTotalPages {
		return fmt.Errorf("map usage breakdown: invalid pagination")
	}
	expectedRows := 0
	if pagination.TotalItems > 0 && pagination.Page <= pagination.TotalPages {
		remaining := pagination.TotalItems - (pagination.Page-1)*pagination.PageSize
		expectedRows = pagination.PageSize
		if remaining < expectedRows {
			expectedRows = remaining
		}
	}
	if rowCount != expectedRows {
		return fmt.Errorf("map usage breakdown: pagination row count mismatch")
	}
	return nil
}

func mapUsageDistribution(
	distribution requestlog.UsageDistribution,
) (usageDistributionResponse, error) {
	if len(distribution.Items) > usageDistributionLimit {
		return usageDistributionResponse{}, fmt.Errorf("map usage response: distribution exceeds limit")
	}
	result := usageDistributionResponse{
		Dimension: distribution.Dimension,
		Metric:    distribution.Metric,
		Items:     make([]usageDistributionItemResponse, 0, len(distribution.Items)),
	}
	seenDistributionIdentities := make(map[string]struct{}, len(distribution.Items))
	for _, row := range distribution.Items {
		if uint64(row.GroupID) > uint64(maxSafeInteger) {
			return usageDistributionResponse{}, fmt.Errorf("map usage distribution: unsafe group")
		}
		if uint64(row.AccessKeyID) > uint64(maxSafeInteger) {
			return usageDistributionResponse{}, fmt.Errorf("map usage distribution: unsafe access key")
		}
		identity := row.Model
		switch distribution.Dimension {
		case requestlog.UsageDistributionDimensionGroup:
			if row.GroupID == 0 || row.AccessKeyID != 0 || row.Model != "" {
				return usageDistributionResponse{}, fmt.Errorf("map usage distribution: invalid group identity")
			}
			identity = strconv.FormatUint(uint64(row.GroupID), 10)
		case requestlog.UsageDistributionDimensionModel:
			if row.GroupID != 0 || row.AccessKeyID != 0 || !validUsageDistributionModel(row.Model) {
				return usageDistributionResponse{}, fmt.Errorf("map usage distribution: invalid model identity")
			}
		case requestlog.UsageDistributionDimensionAccessKey:
			if row.GroupID != 0 || row.AccessKeyID == 0 || row.Model != "" {
				return usageDistributionResponse{}, fmt.Errorf("map usage distribution: invalid access key identity")
			}
			identity = strconv.FormatUint(uint64(row.AccessKeyID), 10)
		default:
			return usageDistributionResponse{}, fmt.Errorf("map usage distribution: invalid dimension")
		}
		if _, exists := seenDistributionIdentities[identity]; exists {
			return usageDistributionResponse{}, fmt.Errorf("map usage distribution: duplicate identity")
		}
		seenDistributionIdentities[identity] = struct{}{}
		aggregate, err := mapUsageDistributionAggregate(row.UsageDistributionAggregate)
		if err != nil {
			return usageDistributionResponse{}, err
		}
		item := usageDistributionItemResponse{
			RequestCount:         aggregate.RequestCount,
			TotalTokens:          aggregate.TotalTokens,
			EstimatedCostNanoUSD: aggregate.EstimatedCostNanoUSD,
		}
		switch distribution.Dimension {
		case requestlog.UsageDistributionDimensionGroup:
			groupID := row.GroupID
			item.GroupID = &groupID
		case requestlog.UsageDistributionDimensionModel:
			model := row.Model
			item.Model = &model
		case requestlog.UsageDistributionDimensionAccessKey:
			accessKeyID := row.AccessKeyID
			item.AccessKeyID = &accessKeyID
		}
		result.Items = append(result.Items, item)
	}
	if distribution.Other != nil {
		other, err := mapUsageDistributionAggregate(*distribution.Other)
		if err != nil {
			return usageDistributionResponse{}, err
		}
		result.Other = &other
	}
	return result, nil
}

func validateMappedUsageDistribution(
	summary usageAggregateResponse,
	distribution usageDistributionResponse,
) error {
	requestCount := int64(0)
	totalTokens := int64(0)
	cost := int64(0)
	items := make([]usageDistributionAggregateResponse, 0, len(distribution.Items)+1)
	for _, item := range distribution.Items {
		items = append(items, usageDistributionAggregateResponse{
			RequestCount: item.RequestCount, TotalTokens: item.TotalTokens,
			EstimatedCostNanoUSD: item.EstimatedCostNanoUSD,
		})
	}
	if distribution.Other != nil {
		items = append(items, *distribution.Other)
	}
	for _, item := range items {
		var ok bool
		requestCount, ok = usage.CheckedAdd(requestCount, item.RequestCount)
		if !ok {
			return fmt.Errorf("map usage distribution: request count overflow")
		}
		totalTokens, ok = usage.CheckedAdd(totalTokens, item.TotalTokens)
		if !ok {
			return fmt.Errorf("map usage distribution: total tokens overflow")
		}
		itemCost, err := strconv.ParseInt(item.EstimatedCostNanoUSD, 10, 64)
		if err != nil {
			return fmt.Errorf("map usage distribution: invalid cost")
		}
		costValue, ok := pricing.CheckedAddNanoUSD(pricing.NanoUSD(cost), pricing.NanoUSD(itemCost))
		if !ok {
			return fmt.Errorf("map usage distribution: cost overflow")
		}
		cost = int64(costValue)
	}
	if requestCount != summary.RequestCount || totalTokens != summary.TotalTokens ||
		strconv.FormatInt(cost, 10) != summary.EstimatedCostNanoUSD {
		return fmt.Errorf("map usage distribution: total mismatch")
	}
	return nil
}

func mapUsageDistributionAggregate(
	source requestlog.UsageDistributionAggregate,
) (usageDistributionAggregateResponse, error) {
	if source.RequestCount < 0 || source.RequestCount > maxSafeInteger ||
		source.TotalTokens < 0 || source.TotalTokens > maxSafeInteger ||
		source.EstimatedCostNanoUSD < 0 {
		return usageDistributionAggregateResponse{}, fmt.Errorf("map usage distribution: unsafe aggregate")
	}
	return usageDistributionAggregateResponse{
		RequestCount:         source.RequestCount,
		TotalTokens:          source.TotalTokens,
		EstimatedCostNanoUSD: strconv.FormatInt(source.EstimatedCostNanoUSD, 10),
	}, nil
}

func validUsageDistributionModel(value string) bool {
	if !utf8.ValidString(value) || len(value) > 255 || strings.TrimSpace(value) != value {
		return false
	}
	for _, character := range value {
		if unicode.IsControl(character) {
			return false
		}
	}
	return true
}

func usageResponseBucketWidth(query requestlog.UsageQuery) (int64, error) {
	bucketWidthMS := query.BucketWidthMS
	if bucketWidthMS == 0 {
		switch query.Granularity {
		case requestlog.UsageGranularityHour:
			bucketWidthMS = epochms.MillisecondsPerHour
		case requestlog.UsageGranularityDay:
			bucketWidthMS = epochms.MillisecondsPerDay
		default:
			return 0, fmt.Errorf("map usage response: invalid granularity")
		}
	}
	if bucketWidthMS < epochms.MillisecondsPerHour ||
		bucketWidthMS > epochms.MillisecondsPerDay ||
		bucketWidthMS%epochms.MillisecondsPerHour != 0 {
		return 0, fmt.Errorf("map usage response: invalid bucket width")
	}
	if query.Granularity == requestlog.UsageGranularityHour &&
		bucketWidthMS >= epochms.MillisecondsPerDay {
		return 0, fmt.Errorf("map usage response: invalid hourly bucket width")
	}
	if query.Granularity == requestlog.UsageGranularityDay &&
		bucketWidthMS != epochms.MillisecondsPerDay {
		return 0, fmt.Errorf("map usage response: invalid daily bucket width")
	}
	return bucketWidthMS, nil
}

func usageResponseRange(query requestlog.UsageQuery, bucketWidthMS int64) (string, error) {
	duration := query.ToMS - query.FromMS
	if query.Granularity != requestlog.UsageGranularityHour &&
		query.Granularity != requestlog.UsageGranularityDay {
		return "", fmt.Errorf("map usage response: invalid granularity")
	}
	for _, rangeValue := range []string{
		usageRange1Hour,
		usageRange24Hours,
		usageRange3Days,
		usageRange7Days,
		usageRange15Days,
		usageRange30Days,
	} {
		preset, ok := usageRangePreset(rangeValue)
		if ok && query.Granularity == preset.granularity &&
			bucketWidthMS == preset.bucketWidthMS &&
			duration == int64(preset.bucketCount)*preset.bucketWidthMS {
			return rangeValue, nil
		}
	}
	return usageRangeCustom, nil
}

func mapUsageAggregate(source requestlog.UsageAggregate) (usageAggregateResponse, error) {
	values := []int64{
		source.RequestCount, source.SuccessCount, source.FailureCount,
		source.UncachedInputTokens, source.CacheReadTokens, source.CacheWrite5MTokens,
		source.CacheWrite1HTokens, source.OutputTokens, source.UsageMissingCount,
		source.CacheWriteUnknownTokens, source.PartialCount, source.UnpricedRequestCount,
		source.PricingPartialCount, source.DurationMsTotal, source.DurationSampleCount,
		source.FirstResponseMsTotal, source.FirstResponseSampleCount,
		source.SuccessOutputTokens, source.SuccessDurationMsTotal, source.SuccessEfficiencySampleCount,
	}
	for _, value := range values {
		if value < 0 || value > maxSafeInteger {
			return usageAggregateResponse{}, fmt.Errorf("map usage aggregate: unsafe integer")
		}
	}
	totalTokens, err := checkedUsageTokenTotal(
		source.UncachedInputTokens,
		source.CacheReadTokens,
		source.CacheWrite5MTokens,
		source.CacheWrite1HTokens,
		source.CacheWriteUnknownTokens,
		source.OutputTokens,
	)
	if err != nil {
		return usageAggregateResponse{}, err
	}
	if source.ThinkingTokens != nil {
		if *source.ThinkingTokens < 0 || *source.ThinkingTokens > maxSafeInteger || *source.ThinkingTokens > source.OutputTokens {
			return usageAggregateResponse{}, fmt.Errorf("map usage aggregate: unsafe thinking tokens")
		}
	}
	if source.EstimatedCostNanoUSD < 0 {
		return usageAggregateResponse{}, fmt.Errorf("map usage cost: negative value")
	}
	if source.DurationSampleCount > source.RequestCount {
		return usageAggregateResponse{}, fmt.Errorf("map usage duration: sample count exceeds requests")
	}
	if source.FirstResponseSampleCount > source.RequestCount {
		return usageAggregateResponse{}, fmt.Errorf("map usage first response: sample count exceeds requests")
	}
	if source.SuccessEfficiencySampleCount > source.SuccessCount {
		return usageAggregateResponse{}, fmt.Errorf("map usage success efficiency: sample count exceeds successes")
	}
	return usageAggregateResponse{
		RequestCount: source.RequestCount, SuccessCount: source.SuccessCount, FailureCount: source.FailureCount,
		UncachedInputTokens: source.UncachedInputTokens, CacheReadTokens: source.CacheReadTokens,
		CacheWrite5MTokens: source.CacheWrite5MTokens, CacheWrite1HTokens: source.CacheWrite1HTokens,
		CacheWriteUnknownTokens: source.CacheWriteUnknownTokens,
		OutputTokens:            source.OutputTokens, TotalTokens: totalTokens,
		ThinkingTokens:               source.ThinkingTokens,
		SuccessOutputTokens:          source.SuccessOutputTokens,
		SuccessDurationMsTotal:       source.SuccessDurationMsTotal,
		SuccessEfficiencySampleCount: source.SuccessEfficiencySampleCount,
		DurationMsTotal:              source.DurationMsTotal,
		DurationSampleCount:          source.DurationSampleCount,
		FirstResponseMsTotal:         source.FirstResponseMsTotal,
		FirstResponseSampleCount:     source.FirstResponseSampleCount,
		EstimatedCostNanoUSD:         strconv.FormatInt(source.EstimatedCostNanoUSD, 10),
		UsageMissingCount:            source.UsageMissingCount, PartialCount: source.PartialCount,
		UnpricedRequestCount: source.UnpricedRequestCount,
		PricingPartialCount:  source.PricingPartialCount,
	}, nil
}

func mapUsageAttemptAggregate(source requestlog.UsageAttemptAggregate) (usageAttemptAggregateResponse, error) {
	if source.AttemptCount < 0 || source.AttemptFailureCount < 0 ||
		source.NormalAttemptCount < 0 || source.SlowAttemptCount < 0 || source.FaultyAttemptCount < 0 ||
		source.AttemptCount > maxSafeInteger || source.AttemptFailureCount > maxSafeInteger ||
		source.NormalAttemptCount > maxSafeInteger || source.SlowAttemptCount > maxSafeInteger ||
		source.FaultyAttemptCount > maxSafeInteger ||
		source.AttemptFailureCount > source.AttemptCount {
		return usageAttemptAggregateResponse{}, fmt.Errorf("map usage attempt aggregate: unsafe integer")
	}
	feedbackCount, ok := usage.CheckedAdd(source.NormalAttemptCount, source.SlowAttemptCount)
	if !ok {
		return usageAttemptAggregateResponse{}, fmt.Errorf("map usage attempt aggregate: feedback count overflow")
	}
	feedbackCount, ok = usage.CheckedAdd(feedbackCount, source.FaultyAttemptCount)
	if !ok || feedbackCount > source.AttemptCount {
		return usageAttemptAggregateResponse{}, fmt.Errorf("map usage attempt aggregate: invalid feedback counts")
	}
	return usageAttemptAggregateResponse{
		AttemptCount:        source.AttemptCount,
		AttemptFailureCount: source.AttemptFailureCount,
		NormalAttemptCount:  source.NormalAttemptCount,
		SlowAttemptCount:    source.SlowAttemptCount,
		FaultyAttemptCount:  source.FaultyAttemptCount,
	}, nil
}
