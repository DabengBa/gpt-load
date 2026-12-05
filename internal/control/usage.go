package control

import (
	"context"
	"fmt"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/platform/epochms"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/requestlog"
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
