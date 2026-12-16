package control

import (
	"errors"
	"net/url"
	"strings"
	"unicode"
	"unicode/utf8"

	"gpt-load/internal/platform/epochms"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/requestlog"
)

func parseUsageQuery(rawQuery string, observedAtMS int64) (requestlog.UsageQuery, *app_errors.APIError) {
	values, apiErr := parseCollectionQueryValues(
		rawQuery,
		false,
		"range",
		"from_ms",
		"to_ms",
		"group_id",
		"channel_id",
		"credential_id",
		"upstream_model",
		"client_model",
		"breakdown_page",
		"breakdown_page_size",
		"breakdown_sort",
		"breakdown_sort_direction",
	)
	if apiErr != nil {
		return requestlog.UsageQuery{}, apiErr
	}

	if err := validateSafeMilliseconds(observedAtMS); err != nil {
		return requestlog.UsageQuery{}, app_errors.ErrInternalServer
	}
	query := requestlog.UsageQuery{BreakdownByClientModel: true}
	if apiErr := parseUsageWindow(values, &query, observedAtMS); apiErr != nil {
		return requestlog.UsageQuery{}, apiErr
	}
	if apiErr := parseUsageFilters(values, &query); apiErr != nil {
		return requestlog.UsageQuery{}, apiErr
	}
	if apiErr := parseUsageBreakdownOptions(values, &query); apiErr != nil {
		return requestlog.UsageQuery{}, apiErr
	}
	return query, nil
}

func parseUsageWindow(values url.Values, query *requestlog.UsageQuery, observedAtMS int64) *app_errors.APIError {
	rangeValue := usageRange24Hours
	if value, ok := singleQueryValue(values, "range"); ok {
		rangeValue = value
	}
	fromValue, hasFrom := singleQueryValue(values, "from_ms")
	toValue, hasTo := singleQueryValue(values, "to_ms")
	if hasFrom != hasTo {
		return app_errors.ErrValidation
	}
	if hasFrom {
		if _, hasRange := singleQueryValue(values, "range"); hasRange {
			return app_errors.ErrValidation
		}
		fromMS, err := parseCanonicalSafeMilliseconds(fromValue)
		if err != nil {
			return app_errors.ErrBadRequest
		}
		toMS, err := parseCanonicalSafeMilliseconds(toValue)
		if err != nil {
			return app_errors.ErrBadRequest
		}
		if fromMS >= toMS {
			return app_errors.ErrValidation
		}
		spanMS := toMS - fromMS
		if spanMS > usageCustomMaxMS {
			return app_errors.ErrValidation
		}
		query.FromMS = fromMS
		query.ToMS = toMS
		bucketWidth := epochms.MillisecondsPerDay
		if spanMS <= epochms.MillisecondsPerDay {
			query.Granularity = requestlog.UsageGranularityHour
			bucketWidth = epochms.MillisecondsPerHour
		} else {
			query.Granularity = requestlog.UsageGranularityDay
		}
		query.BucketWidthMS = bucketWidth
		if fromMS%bucketWidth != 0 || toMS%bucketWidth != 0 {
			return app_errors.ErrValidation
		}
		rangeValue = ""
	}
	if !hasFrom {
		preset, ok := usageRangePreset(rangeValue)
		if !ok {
			return app_errors.ErrValidation
		}
		fromMS, toMS, err := epochms.WindowEndingAt(
			observedAtMS,
			preset.bucketWidthMS,
			preset.bucketCount,
		)
		if err != nil {
			return app_errors.ErrInternalServer
		}
		query.FromMS = fromMS
		query.ToMS = toMS
		query.Granularity = preset.granularity
		query.BucketWidthMS = preset.bucketWidthMS
	}
	return nil
}

func parseUsageFilters(values url.Values, query *requestlog.UsageQuery) *app_errors.APIError {
	if value, ok := singleQueryValue(values, "group_id"); ok {
		groupID, apiErr := parseUsageGroupID(value)
		if apiErr != nil {
			return apiErr
		}
		query.GroupID = &groupID
	}
	if value, ok := singleQueryValue(values, "channel_id"); ok {
		channelID, apiErr := parseRequestLogChannelID(value)
		if apiErr != nil {
			return apiErr
		}
		query.ChannelID = channelID
	}
	if value, ok := singleQueryValue(values, "credential_id"); ok {
		credentialID, apiErr := parseUsageGroupID(value)
		if apiErr != nil {
			return apiErr
		}
		query.CredentialID = &credentialID
	}
	if value, ok := singleQueryValue(values, "upstream_model"); ok {
		if !validUsageModel(value) {
			return app_errors.ErrValidation
		}
		query.UpstreamModel = value
	}
	if value, ok := singleQueryValue(values, "client_model"); ok {
		if !validUsageModel(value) {
			return app_errors.ErrValidation
		}
		query.ClientModel = value
	}
	return nil
}

func parseUsageBreakdownOptions(values url.Values, query *requestlog.UsageQuery) *app_errors.APIError {
	if value, ok := singleQueryValue(values, "breakdown_page"); ok {
		page, err := parseCanonicalSafeUint(value)
		if err != nil || page == 0 || page > uint64(maxSafeInteger) || page > uint64(^uint(0)>>1) {
			return app_errors.ErrBadRequest
		}
		query.BreakdownPage = int(page)
	}
	if value, ok := singleQueryValue(values, "breakdown_page_size"); ok {
		pageSize, err := parseCanonicalSafeUint(value)
		if err != nil || (pageSize != 20 && pageSize != 50 && pageSize != 100) {
			return app_errors.ErrBadRequest
		}
		query.BreakdownPageSize = int(pageSize)
	}
	if value, ok := singleQueryValue(values, "breakdown_sort"); ok {
		sort := requestlog.UsageBreakdownSort(value)
		if !validUsageBreakdownSort(sort) {
			return app_errors.ErrBadRequest
		}
		query.BreakdownSort = sort
	}
	if value, ok := singleQueryValue(values, "breakdown_sort_direction"); ok {
		direction := requestlog.UsageBreakdownSortDirection(value)
		if direction != requestlog.UsageBreakdownSortAscending && direction != requestlog.UsageBreakdownSortDescending {
			return app_errors.ErrBadRequest
		}
		query.BreakdownSortDirection = direction
	}
	return nil
}

func validUsageBreakdownSort(sort requestlog.UsageBreakdownSort) bool {
	switch sort {
	case requestlog.UsageBreakdownSortClientModel, requestlog.UsageBreakdownSortModel,
		requestlog.UsageBreakdownSortGroup,
		requestlog.UsageBreakdownSortChannel,
		requestlog.UsageBreakdownSortRequestCount,
		requestlog.UsageBreakdownSortSuccessCount,
		requestlog.UsageBreakdownSortFailureCount,
		requestlog.UsageBreakdownSortAttemptCount,
		requestlog.UsageBreakdownSortAttemptFailureCount,
		requestlog.UsageBreakdownSortNormalAttemptCount,
		requestlog.UsageBreakdownSortSlowAttemptCount,
		requestlog.UsageBreakdownSortFaultyAttemptCount,
		requestlog.UsageBreakdownSortSuccessRate,
		requestlog.UsageBreakdownSortAverageDuration,
		requestlog.UsageBreakdownSortAverageFirstResponse,
		requestlog.UsageBreakdownSortUncachedInputTokens,
		requestlog.UsageBreakdownSortCacheReadTokens,
		requestlog.UsageBreakdownSortCacheWrite5MTokens,
		requestlog.UsageBreakdownSortCacheWrite1HTokens,
		requestlog.UsageBreakdownSortCacheWriteUnknown,
		requestlog.UsageBreakdownSortOutputTokens,
		requestlog.UsageBreakdownSortTotalTokens,
		requestlog.UsageBreakdownSortEstimatedCost,
		requestlog.UsageBreakdownSortCacheRate,
		requestlog.UsageBreakdownSortTokenEfficiency:
		return true
	default:
		return false
	}
}

type usagePreset struct {
	bucketWidthMS int64
	bucketCount   int
	granularity   requestlog.UsageGranularity
}

func usageRangePreset(value string) (usagePreset, bool) {
	switch value {
	case usageRange1Hour:
		return usagePreset{epochms.MillisecondsPerHour, 1, requestlog.UsageGranularityHour}, true
	case usageRange24Hours:
		return usagePreset{epochms.MillisecondsPerHour, 24, requestlog.UsageGranularityHour}, true
	case usageRange3Days:
		return usagePreset{3 * epochms.MillisecondsPerHour, 24, requestlog.UsageGranularityHour}, true
	case usageRange7Days:
		return usagePreset{6 * epochms.MillisecondsPerHour, 28, requestlog.UsageGranularityHour}, true
	case usageRange15Days:
		return usagePreset{12 * epochms.MillisecondsPerHour, 30, requestlog.UsageGranularityHour}, true
	case usageRange30Days:
		return usagePreset{epochms.MillisecondsPerDay, 30, requestlog.UsageGranularityDay}, true
	default:
		return usagePreset{}, false
	}
}

func validUsageModel(value string) bool {
	if !utf8.ValidString(value) || len(value) < 1 || len(value) > 255 ||
		strings.TrimSpace(value) != value {
		return false
	}
	for _, character := range value {
		if unicode.IsControl(character) {
			return false
		}
	}
	return true
}

func parseUsageGroupID(value string) (uint, *app_errors.APIError) {
	parsed, err := parseCanonicalSafePlatformUint(value)
	if err != nil {
		if errors.Is(err, errUnsafeCanonicalUint) {
			return 0, app_errors.ErrValidation
		}
		return 0, app_errors.ErrBadRequest
	}
	if parsed == 0 {
		return 0, app_errors.ErrValidation
	}
	return parsed, nil
}
