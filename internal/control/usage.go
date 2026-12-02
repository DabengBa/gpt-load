package control

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/platform/epochms"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/pricing"
	"gpt-load/internal/requestlog"
	"gpt-load/internal/usage"
)

const (
	usageHistoryHeader      = "X-GPTLoad-Usage-History"
	usageHistoryHeaderValue = "1"
	usageRange1Hour         = "1h"
	usageRange24Hours       = "24h"
	usageRange3Days         = "3d"
	usageRange7Days         = "7d"
	usageRange15Days        = "15d"
	usageRange30Days        = "30d"
	usageRangeCustom        = "custom"
	usageDistributionLimit  = 5
	usageCustomMaxMS        = 30 * epochms.MillisecondsPerDay
)

type UsageStatReader interface {
	QueryUsage(context.Context, requestlog.UsageQuery) (requestlog.UsageReport, error)
}

type usageAggregateResponse struct {
	RequestCount                 int64  `json:"request_count"`
	SuccessCount                 int64  `json:"success_count"`
	FailureCount                 int64  `json:"failure_count"`
	UncachedInputTokens          int64  `json:"uncached_input_tokens"`
	CacheReadTokens              int64  `json:"cache_read_tokens"`
	CacheWrite5MTokens           int64  `json:"cache_write_5m_tokens"`
	CacheWrite1HTokens           int64  `json:"cache_write_1h_tokens"`
	CacheWriteUnknownTokens      int64  `json:"cache_write_unknown_tokens"`
	OutputTokens                 int64  `json:"output_tokens"`
	ThinkingTokens               *int64 `json:"thinking_tokens,omitempty"`
	SuccessOutputTokens          int64  `json:"success_output_tokens"`
	SuccessDurationMsTotal       int64  `json:"success_duration_ms_total"`
	SuccessEfficiencySampleCount int64  `json:"success_efficiency_sample_count"`
	TotalTokens                  int64  `json:"total_tokens"`
	EstimatedCostNanoUSD         string `json:"estimated_cost_nano_usd"`
	DurationMsTotal              int64  `json:"duration_ms_total"`
	DurationSampleCount          int64  `json:"duration_sample_count"`
	FirstResponseMsTotal         int64  `json:"first_response_ms_total"`
	FirstResponseSampleCount     int64  `json:"first_response_sample_count"`
	UsageMissingCount            int64  `json:"usage_missing_count"`
	PartialCount                 int64  `json:"partial_count"`
	UnpricedRequestCount         int64  `json:"unpriced_request_count"`
	PricingPartialCount          int64  `json:"pricing_partial_count"`
}

type usageSeriesResponse struct {
	BucketStartMS int64 `json:"bucket_start_ms"`
	BucketEndMS   int64 `json:"bucket_end_ms"`
	usageAggregateResponse
}

type usageDistributionItemResponse struct {
	GroupID              *uint   `json:"group_id,omitempty"`
	AccessKeyID          *uint   `json:"access_key_id,omitempty"`
	Model                *string `json:"model,omitempty"`
	RequestCount         int64   `json:"request_count"`
	TotalTokens          int64   `json:"total_tokens"`
	EstimatedCostNanoUSD string  `json:"estimated_cost_nano_usd"`
}

type usageDistributionResponse struct {
	Dimension requestlog.UsageDistributionDimension `json:"dimension"`
	Metric    requestlog.UsageDistributionMetric    `json:"metric"`
	Items     []usageDistributionItemResponse       `json:"items"`
	Other     *usageDistributionAggregateResponse   `json:"other"`
}

type usageDistributionViewsResponse struct {
	Group     map[requestlog.UsageDistributionMetric]usageDistributionResponse `json:"group,omitempty"`
	Model     map[requestlog.UsageDistributionMetric]usageDistributionResponse `json:"model"`
	AccessKey map[requestlog.UsageDistributionMetric]usageDistributionResponse `json:"access_key,omitempty"`
}

type usageDistributionAggregateResponse struct {
	RequestCount         int64  `json:"request_count"`
	TotalTokens          int64  `json:"total_tokens"`
	EstimatedCostNanoUSD string `json:"estimated_cost_nano_usd"`
}

type usageCollectionHealthResponse struct {
	Scope                string `json:"scope"`
	DroppedTotal         uint64 `json:"dropped_total"`
	WriteFailureTotal    uint64 `json:"write_failure_total"`
	LastWriteFailureAtMS *int64 `json:"last_write_failure_at_ms"`
}

type usageAttemptAggregateResponse struct {
	AttemptCount        int64 `json:"attempt_count"`
	AttemptFailureCount int64 `json:"attempt_failure_count"`
	NormalAttemptCount  int64 `json:"normal_attempt_count"`
	SlowAttemptCount    int64 `json:"slow_attempt_count"`
	FaultyAttemptCount  int64 `json:"faulty_attempt_count"`
}

type usageBreakdownRowResponse struct {
	Model       string                       `json:"model"`
	ClientModel *string                      `json:"client_model"`
	GroupID     *uint                        `json:"group_id,omitempty"`
	ChannelID   *string                      `json:"channel_id,omitempty"`
	History     *[]usageHistoryPointResponse `json:"history,omitempty"`
	usageAggregateResponse
	usageAttemptAggregateResponse
}

type usageHistoryPointResponse struct {
	BucketStartMS int64 `json:"bucket_start_ms"`
	BucketEndMS   int64 `json:"bucket_end_ms"`
	RequestCount  int64 `json:"request_count"`
	SuccessCount  int64 `json:"success_count"`
}

type usageBreakdownResponse struct {
	Scope        string                        `json:"scope"`
	Rows         []usageBreakdownRowResponse   `json:"rows"`
	Total        usageAggregateResponse        `json:"total"`
	AttemptTotal usageAttemptAggregateResponse `json:"attempt_total"`
	Pagination   usagePaginationResponse       `json:"pagination"`
}

type usagePaginationResponse struct {
	Page       int `json:"page"`
	PageSize   int `json:"page_size"`
	TotalItems int `json:"total_items"`
	TotalPages int `json:"total_pages"`
}

type usageResponse struct {
	Range            string                         `json:"range"`
	Granularity      requestlog.UsageGranularity    `json:"granularity"`
	BucketWidthMS    int64                          `json:"bucket_width_ms"`
	FromMS           int64                          `json:"from_ms"`
	ToMS             int64                          `json:"to_ms"`
	ObservedAtMS     int64                          `json:"observed_at_ms"`
	Summary          usageAggregateResponse         `json:"summary"`
	Series           []usageSeriesResponse          `json:"series"`
	Distributions    usageDistributionViewsResponse `json:"distributions"`
	Breakdown        usageBreakdownResponse         `json:"breakdown"`
	CollectionHealth usageCollectionHealthResponse  `json:"collection_health"`
}

func (service *Service) QueryUsage(
	ctx context.Context,
	query requestlog.UsageQuery,
) (requestlog.UsageReport, error) {
	if service.usageStats == nil {
		return requestlog.UsageReport{}, app_errors.ErrInternalServer
	}
	report, err := service.usageStats.QueryUsage(ctx, query)
	if err != nil {
		return requestlog.UsageReport{}, app_errors.ParseDBError(err)
	}
	return report, nil
}

func (server *Server) handleUsage(c *gin.Context) {
	observedAtMS, err := safeEpochMilliseconds(server.service.now())
	if err != nil {
		writeServiceError(c, "usage", err)
		return
	}
	query, apiErr := parseUsageQuery(c.Request.URL.RawQuery, observedAtMS)
	if apiErr != nil {
		writeServiceError(c, "usage", apiErr)
		return
	}
	if accessKeyID, scoped := currentAccessKeyID(c); scoped {
		if query.GroupID != nil || query.ChannelID != "" || query.CredentialID != nil ||
			query.BreakdownSort == requestlog.UsageBreakdownSortGroup ||
			query.BreakdownSort == requestlog.UsageBreakdownSortChannel {
			writeServiceError(c, "usage", app_errors.ErrBadRequest)
			return
		}
		query.AccessKeyID = &accessKeyID
	}
	query.IncludeBreakdownHistory = c.GetHeader(usageHistoryHeader) == usageHistoryHeaderValue
	report, err := server.service.QueryUsage(c.Request.Context(), query)
	if err != nil {
		writeServiceError(c, "usage", err)
		return
	}
	result, err := server.service.mapUsageResponse(observedAtMS, query, report)
	if err != nil {
		writeServiceError(c, "usage", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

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
	case requestlog.UsageBreakdownSortModel,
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

func (service *Service) mapUsageResponse(
	observedAtMS int64,
	query requestlog.UsageQuery,
	report requestlog.UsageReport,
) (usageResponse, error) {
	accessKeyScoped := query.AccessKeyID != nil
	if !accessKeyScoped && service.requestLogStats == nil {
		return usageResponse{}, app_errors.ErrInternalServer
	}
	summary, err := mapUsageAggregate(report.Summary)
	if err != nil {
		return usageResponse{}, err
	}
	breakdown, err := mapUsageBreakdown(report.Breakdown, accessKeyScoped, query.IncludeBreakdownHistory, summary)
	if err != nil {
		return usageResponse{}, err
	}
	stats := requestlog.Stats{}
	if !accessKeyScoped {
		stats = service.requestLogStats.Stats()
	}
	if stats.DroppedTotal > uint64(maxSafeInteger) ||
		stats.WriteFailureTotal > uint64(maxSafeInteger) {
		return usageResponse{}, fmt.Errorf("map usage collection health: unsafe counter")
	}
	bucketWidthMS, err := usageResponseBucketWidth(query)
	if err != nil {
		return usageResponse{}, err
	}
	rangeValue, err := usageResponseRange(query, bucketWidthMS)
	if err != nil {
		return usageResponse{}, err
	}
	lastWriteFailureAtMS, err := optionalSafeEpochMilliseconds(stats.LastWriteFailureAt)
	if err != nil {
		return usageResponse{}, fmt.Errorf("map usage collection health: %w", err)
	}
	if err := validateSafeMilliseconds(query.FromMS); err != nil {
		return usageResponse{}, fmt.Errorf("map usage from_ms: %w", err)
	}
	if err := validateSafeMilliseconds(query.ToMS); err != nil {
		return usageResponse{}, fmt.Errorf("map usage to_ms: %w", err)
	}
	if err := validateSafeMilliseconds(observedAtMS); err != nil {
		return usageResponse{}, fmt.Errorf("map usage observed_at_ms: %w", err)
	}
	result := usageResponse{
		Range:         rangeValue,
		Granularity:   query.Granularity,
		BucketWidthMS: bucketWidthMS,
		FromMS:        query.FromMS,
		ToMS:          query.ToMS,
		ObservedAtMS:  observedAtMS,
		CollectionHealth: usageCollectionHealthResponse{
			Scope:                "current_process",
			DroppedTotal:         stats.DroppedTotal,
			WriteFailureTotal:    stats.WriteFailureTotal,
			LastWriteFailureAtMS: lastWriteFailureAtMS,
		},
		Summary:   summary,
		Breakdown: breakdown,
		Series:    make([]usageSeriesResponse, 0, len(report.Series)),
		Distributions: usageDistributionViewsResponse{
			Model: make(map[requestlog.UsageDistributionMetric]usageDistributionResponse, 3),
		},
	}
	if accessKeyScoped {
		result.CollectionHealth = usageCollectionHealthResponse{Scope: "access_key"}
	}
	if err := mapUsageSeries(&result, report); err != nil {
		return usageResponse{}, err
	}
	if err := mapUsageDistributionViews(&result, report, accessKeyScoped); err != nil {
		return usageResponse{}, err
	}
	return result, nil
}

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

func checkedUsageTokenTotal(tokens ...int64) (int64, error) {
	var total int64
	for _, value := range tokens {
		if value < 0 || value > maxSafeInteger-total {
			return 0, fmt.Errorf("map usage aggregate: unsafe total tokens")
		}
		total += value
	}
	return total, nil
}
