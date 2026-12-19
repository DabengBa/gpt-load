package requestlog

import (
	"context"
	"errors"
	"time"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

var (
	ErrAlreadyStarted = errors.New("request log service is already started")
	ErrNotRestartable = errors.New("request log service cannot be restarted")
)

type lifecycleState string

const (
	lifecycleNew      lifecycleState = "new"
	lifecycleRunning  lifecycleState = "running"
	lifecycleStopping lifecycleState = "stopping"
	lifecycleStopped  lifecycleState = "stopped"
)

type Attempt struct {
	Sequence          int                       `json:"sequence"`
	GroupID           uint                      `json:"group_id"`
	GroupName         string                    `json:"group_name"`
	ChannelID         channel.ID                `json:"channel_id"`
	CredentialID      uint                      `json:"credential_id"`
	Operation         execution.Operation       `json:"operation"`
	RouteMode         channel.RouteMode         `json:"route_mode"`
	UpstreamModel     string                    `json:"upstream_model"`
	UpstreamRequestID string                    `json:"upstream_request_id"`
	DispatchState     execution.DispatchState   `json:"dispatch_state"`
	ResponseStarted   bool                      `json:"response_started"`
	UpstreamProtocol  protocol.Protocol         `json:"upstream_protocol"`
	Reasoning         reasoning.Config          `json:"reasoning"`
	StatusCode        int                       `json:"status_code"`
	DurationMs        int64                     `json:"duration_ms"`
	Feedback          health.Feedback           `json:"feedback"`
	FailureCategory   telemetry.FailureCategory `json:"failure_category"`
	FailureOrigin     execution.ErrorOrigin     `json:"failure_origin"`
	FailureScope      execution.ErrorScope      `json:"failure_scope"`
	RetryDirective    telemetry.RetryDirective  `json:"retry_directive"`
	Effect            telemetry.Effect          `json:"effect"`
	RuleID            string                    `json:"rule_id"`
	Action            telemetry.Action          `json:"action"`
	WillRetry         bool                      `json:"will_retry"`
	ErrorCode         string                    `json:"error_code"`
	ErrorSummary      string                    `json:"error_summary"`
	Committed         bool                      `json:"committed"`
	PricingReceipt    *pricing.Receipt          `json:"pricing_receipt,omitempty"`
}

type RetryState string

const (
	RetryStateRetried    RetryState = "retried"
	RetryStateNotRetried RetryState = "not_retried"
)

type Cursor struct {
	CompletedAtMS int64
	RequestID     string
}

type ListQuery struct {
	FromMS              *int64
	ToMS                *int64
	GroupID             *uint
	ChannelID           channel.ID
	ClientModel         string
	UpstreamModel       string
	ModelConsistency    telemetry.ModelConsistency
	AccessKeyID         *uint
	Status              telemetry.RequestStatus
	RequestID           string
	Protocol            protocol.Protocol
	Operation           execution.Operation
	Stream              *bool
	FinalStatusCode     *int
	UsageState          usage.State
	CostState           pricing.CostState
	PricingCompleteness pricing.Completeness
	CachePresent        *bool
	CredentialID        *uint
	AttemptStatusCode   *int
	FailureCategory     telemetry.FailureCategory
	AttemptErrorCode    string
	RetryState          RetryState
	AffinityKey         string
	AffinityOutcome     string
	RetryCountMin       *int
	RetryCountMax       *int
	FirstResponseMinMS  *int64
	FirstResponseMaxMS  *int64
	DurationMinMS       *int64
	DurationMaxMS       *int64
	InputTokensMin      *int64
	InputTokensMax      *int64
	OutputTokensMin     *int64
	OutputTokensMax     *int64
	CostMinNanoUSD      *int64
	CostMaxNanoUSD      *int64
	Limit               int
	Cursor              *Cursor
}

type AccessKeyRef struct {
	ID      uint
	Name    *string
	Deleted bool
}

type Record struct {
	RequestID                    string
	CompletedAtMS                int64
	AccessKey                    AccessKeyRef
	Protocol                     protocol.Protocol
	Operation                    execution.Operation
	UpstreamProtocol             protocol.Protocol
	ClientModel                  string
	UpstreamModel                string
	UpstreamReportedModel        string
	ModelConsistency             telemetry.ModelConsistency
	Status                       telemetry.RequestStatus
	StatusCode                   int
	Stream                       bool
	FirstResponseMs              *int64
	DurationMs                   int64
	FinalAttemptDurationMs       *int64
	AttemptCount                 int
	ErrorCode                    string
	ErrorSummary                 string
	AffinityHit                  bool
	AffinityOutcome              string
	AffinityFallbackReason       string
	RetryStopReason              string
	DispatchReasonSummary        string
	ResolvedAffinityCredentialID uint
	FirstAttemptCredentialID     uint
	AffinityHitAssignmentReached bool
	ContinuityHit                bool
	AffinityKey                  string
	AffinitySource               string
	AffinityState                string
	Reasoning                    reasoning.Config
	Attempts                     []Attempt
	FinalAttemptFeedback         health.Feedback
	FinalAttemptPricingReceipt   *pricing.Receipt
	GroupID                      uint
	ChannelID                    channel.ID
	CredentialID                 uint
	RouteMode                    channel.RouteMode
	UsageState                   usage.State
	CostState                    pricing.CostState
	PricingCompleteness          pricing.Completeness
	PricingMode                  pricing.Mode
	ContextThresholdTokens       *int64
	UncachedInputTokens          int64
	CacheReadTokens              int64
	CacheWrite5MTokens           int64
	CacheWrite1HTokens           int64
	CacheWriteUnknownTokens      int64
	OutputTokens                 int64
	ThinkingTokens               *int64
	EstimatedCostNanoUSD         int64
}

type Page struct {
	Items      []Record
	NextCursor *Cursor
}

// 亲和观测的 bounded 持久化值。AffinitySourceNone 和
// AffinityStateNoSignal 是针对历史行以及未评估亲和的请求所持久化的显式零值。
// 这些值永远不会携带原始 prompt_cache_key、派生 key 或 HMAC 输入。
const (
	AffinitySourceNone           = "none"
	AffinitySourcePromptCacheKey = "prompt_cache_key"
	AffinitySourcePromptPrefix   = "prompt_prefix"
)

// These persisted states describe binding resolution, not hot-cache hit/miss.
// Enabled production lookups include durable read-through: cache_miss means no
// binding was found, and hit includes an eligible binding recovered from storage.
// cache_unavailable covers local resolver conditions and durable lookup/decode
// errors; required durable lookup errors fail closed before provider dispatch.
// All-disabled candidates skip durable lookup; memory-only tests stay local.
// Post-success write errors use affinity_binding_persist_failed, not a new state.
const (
	AffinityStateNoSignal          = "no_signal"
	AffinityStateCacheMiss         = "cache_miss"
	AffinityStateHit               = "hit"
	AffinityStateGroupDisabled     = "group_disabled"
	AffinityStateTargetUnavailable = "target_unavailable"
	AffinityStateCacheUnavailable  = "cache_unavailable"
)

type UsageGranularity string

const (
	UsageGranularityHour UsageGranularity = "hour"
	UsageGranularityDay  UsageGranularity = "day"
)

type UsageBreakdownSort string

const (
	UsageBreakdownSortClientModel          UsageBreakdownSort = "client_model"
	UsageBreakdownSortModel                UsageBreakdownSort = "model"
	UsageBreakdownSortGroup                UsageBreakdownSort = "group"
	UsageBreakdownSortChannel              UsageBreakdownSort = "channel"
	UsageBreakdownSortRequestCount         UsageBreakdownSort = "request_count"
	UsageBreakdownSortSuccessCount         UsageBreakdownSort = "success_count"
	UsageBreakdownSortFailureCount         UsageBreakdownSort = "failure_count"
	UsageBreakdownSortAttemptCount         UsageBreakdownSort = "attempt_count"
	UsageBreakdownSortAttemptFailureCount  UsageBreakdownSort = "attempt_failure_count"
	UsageBreakdownSortNormalAttemptCount   UsageBreakdownSort = "normal_attempt_count"
	UsageBreakdownSortSlowAttemptCount     UsageBreakdownSort = "slow_attempt_count"
	UsageBreakdownSortFaultyAttemptCount   UsageBreakdownSort = "faulty_attempt_count"
	UsageBreakdownSortSuccessRate          UsageBreakdownSort = "success_rate"
	UsageBreakdownSortAverageDuration      UsageBreakdownSort = "average_duration_ms"
	UsageBreakdownSortAverageFirstResponse UsageBreakdownSort = "average_first_response_ms"
	UsageBreakdownSortUncachedInputTokens  UsageBreakdownSort = "uncached_input_tokens"
	UsageBreakdownSortCacheReadTokens      UsageBreakdownSort = "cache_read_tokens"
	UsageBreakdownSortCacheWrite5MTokens   UsageBreakdownSort = "cache_write_5m_tokens"
	UsageBreakdownSortCacheWrite1HTokens   UsageBreakdownSort = "cache_write_1h_tokens"
	UsageBreakdownSortCacheWriteUnknown    UsageBreakdownSort = "cache_write_unknown_tokens"
	UsageBreakdownSortOutputTokens         UsageBreakdownSort = "output_tokens"
	UsageBreakdownSortTotalTokens          UsageBreakdownSort = "total_tokens"
	UsageBreakdownSortEstimatedCost        UsageBreakdownSort = "estimated_cost_nano_usd"
	UsageBreakdownSortCacheRate            UsageBreakdownSort = "cache_rate"
	// aislop-ignore-next-line ai-slop/hardcoded-id -- Stable breakdown_sort wire value, not a deployment ID
	UsageBreakdownSortTokenEfficiency UsageBreakdownSort = "token_efficiency"
)

type UsageBreakdownSortDirection string

const (
	UsageBreakdownSortAscending  UsageBreakdownSortDirection = "asc"
	UsageBreakdownSortDescending UsageBreakdownSortDirection = "desc"
)

type UsageDistributionDimension string

const (
	UsageDistributionDimensionGroup     UsageDistributionDimension = "group"
	UsageDistributionDimensionModel     UsageDistributionDimension = "model"
	UsageDistributionDimensionAccessKey UsageDistributionDimension = "access_key"
)

type UsageDistributionMetric string

const (
	UsageDistributionMetricRequests UsageDistributionMetric = "requests"
	UsageDistributionMetricTokens   UsageDistributionMetric = "tokens"
	UsageDistributionMetricCost     UsageDistributionMetric = "cost"
)

type GroupUsageQuery struct {
	FromMS int64
	ToMS   int64
}

type GroupUsage struct {
	RequestCount int64
	SuccessCount int64
}

type GroupUsageReader interface {
	QueryGroupUsage(context.Context, GroupUsageQuery) (map[uint]GroupUsage, error)
}

type UsageQuery struct {
	FromMS                  int64
	ToMS                    int64
	Granularity             UsageGranularity
	BucketWidthMS           int64
	AccessKeyID             *uint
	GroupID                 *uint
	ChannelID               channel.ID
	CredentialID            *uint
	UpstreamModel           string
	ClientModel             string
	BreakdownByClientModel  bool
	IncludeBreakdownHistory bool
	BreakdownPage           int
	BreakdownPageSize       int
	BreakdownSort           UsageBreakdownSort
	BreakdownSortDirection  UsageBreakdownSortDirection
}

type UsageAggregate struct {
	RequestCount                 int64
	SuccessCount                 int64
	FailureCount                 int64
	UncachedInputTokens          int64
	CacheReadTokens              int64
	CacheWrite5MTokens           int64
	CacheWrite1HTokens           int64
	CacheWriteUnknownTokens      int64
	OutputTokens                 int64
	ThinkingTokens               *int64
	SuccessOutputTokens          int64
	SuccessDurationMsTotal       int64
	SuccessEfficiencySampleCount int64
	EstimatedCostNanoUSD         int64
	DurationMsTotal              int64
	DurationSampleCount          int64
	FirstResponseMsTotal         int64
	FirstResponseSampleCount     int64
	UsageMissingCount            int64
	PartialCount                 int64
	UnpricedRequestCount         int64
	PricingPartialCount          int64
}

type UsageSeriesPoint struct {
	BucketStartMS int64
	BucketEndMS   int64
	UsageAggregate
}

type UsageDistributionItem struct {
	GroupID     uint
	AccessKeyID uint
	Model       string
	UsageDistributionAggregate
}

type UsageDistributionAggregate struct {
	RequestCount         int64
	TotalTokens          int64
	EstimatedCostNanoUSD int64
}

type UsageDistribution struct {
	Dimension UsageDistributionDimension
	Metric    UsageDistributionMetric
	Items     []UsageDistributionItem
	Other     *UsageDistributionAggregate
}

type UsageReport struct {
	Summary       UsageAggregate
	Series        []UsageSeriesPoint
	Distributions UsageDistributions
	Breakdown     UsageBreakdown
	// AffinityComparison holds observational hit/miss/fallback groups built
	// from retained request detail (final-attempt receipts). Empty when the
	// requested range precedes the detail retention cutoff.
	AffinityComparison []AffinityComparisonGroup
	// AffinityDetailRetained reports whether the requested range is fully
	// within detail retention. False means no reliable comparison exists.
	AffinityDetailRetained bool
}

type UsageBreakdown struct {
	Scope        string
	Rows         []UsageBreakdownRow
	Total        UsageAggregate
	AttemptTotal UsageAttemptAggregate
	Pagination   UsagePagination
}

type UsageAttemptAggregate struct {
	AttemptCount        int64
	AttemptFailureCount int64
	NormalAttemptCount  int64
	SlowAttemptCount    int64
	FaultyAttemptCount  int64
}

type UsagePagination struct {
	Page       int
	PageSize   int
	TotalItems int
	TotalPages int
}

type UsageBreakdownRow struct {
	Model       string
	ClientModel string
	GroupID     *uint
	ChannelID   *string
	History     []UsageHistoryPoint
	UsageAggregate
	UsageAttemptAggregate
}

type UsageHistoryPoint struct {
	BucketStartMS int64
	BucketEndMS   int64
	RequestCount  int64
	SuccessCount  int64
}

type UsageDistributions struct {
	Group     map[UsageDistributionMetric]UsageDistribution
	Model     map[UsageDistributionMetric]UsageDistribution
	AccessKey map[UsageDistributionMetric]UsageDistribution
}

func (distributions UsageDistributions) Get(
	dimension UsageDistributionDimension,
	metric UsageDistributionMetric,
) (UsageDistribution, bool) {
	var values map[UsageDistributionMetric]UsageDistribution
	switch dimension {
	case UsageDistributionDimensionGroup:
		values = distributions.Group
	case UsageDistributionDimensionModel:
		values = distributions.Model
	case UsageDistributionDimensionAccessKey:
		values = distributions.AccessKey
	default:
		return UsageDistribution{}, false
	}
	distribution, ok := values[metric]
	return distribution, ok
}

type Stats struct {
	EnqueuedTotal                           uint64
	PersistedTotal                          uint64
	DroppedNotRunningTotal                  uint64
	DroppedQueueFullTotal                   uint64
	DroppedStoppingTotal                    uint64
	DroppedPersistFailedTotal               uint64
	DroppedShutdownTotal                    uint64
	DroppedTotal                            uint64
	WriteFailureTotal                       uint64
	AccessQuotaCheckpointWriteFailureTotal  uint64
	AccessQuotaCheckpointDegraded           bool
	RetentionDeleteFailureTotal             uint64
	QueueDepth                              int
	QueueCapacity                           int
	LastWriteFailureAt                      time.Time
	LastAccessQuotaCheckpointWriteFailureAt time.Time
	LastRetentionFailureAt                  time.Time
}
