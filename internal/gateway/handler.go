package gateway

import (
	"context"
	"errors"
	"os"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	"gpt-load/internal/accessquota"
	"gpt-load/internal/affinity"
	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/health"
	"gpt-load/internal/httplifecycle"
	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/platform/encryption"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/pricing"
	"gpt-load/internal/ratelimit"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
	"math/rand"
	"net/http"
	"sync"
	"time"
)

const (
	maxRequestBodyBytes    = int64(128 << 20)
	maxDataPlaneModelBytes = 255
	fixedCooldown          = time.Minute
	// accessQuotaReserveOutputTokensEnv caps the server-side output-token
	// assumption used to reserve budget before an upstream call.
	accessQuotaReserveOutputTokensEnv = "ACCESS_QUOTA_RESERVE_OUTPUT_TOKENS"
	defaultReserveOutputTokens        = 4096
	debugHeaderGroup                  = "X-GPTLoad-Group"
	// debugHeaderKey remains reserved so an upstream cannot inject it downstream.
	debugHeaderKey      = "X-GPTLoad-Key"
	debugHeaderAttempts = "X-GPTLoad-Attempts"
)

var debugHeaderNames = []string{
	debugHeaderGroup,
	debugHeaderKey,
	debugHeaderAttempts,
	requestIDHeader,
}

var errRequestTooLarge = errors.New("request body is too large")

// errRequestBodyReadTimeout is the stable internal signal for a server-side
// request-body read timeout (for example http.Server.ReadTimeout) that fired
// before the body was fully read.
var errRequestBodyReadTimeout = errors.New("request body read timed out")

type AttemptForwarder interface {
	Forward(context.Context, ForwardInput) UpstreamResult
	ForwardStream(context.Context, ForwardInput, http.ResponseWriter) UpstreamResult
}

type AccessKeyRPMLimiter interface {
	Allow(accessKeyID uint, limit int64) ratelimit.LimitDecision
}

// PriceTableProvider exposes the currently published immutable price table.
type PriceTableProvider interface {
	Load() *pricing.Table
}

type credentialMutationCoordinator interface {
	Do(uint, func())
}

// billingStreakThreshold 是余额不足冷却前必须连续出现的次数：单次余额报错
// 可能只是上游中转抖动，连续两次才当作凭据级资损。
const billingStreakThreshold = 2

type runtimeCredentialRegistry interface {
	scheduler.CredentialSource
	CaptureActiveCredentialRefs(groupIDs []uint) []state.CredentialRef
	CredentialRef(credentialID uint) (state.CredentialRef, bool)
	ActiveEncryptedCredentialDataIfMatch(ref state.CredentialRef) (string, bool)
	SetCooldownWithChange(credentialID uint, until time.Time) (exists bool, changed bool)
	SetCooldownWithChangeIfVersion(credentialID uint, expectedVersion uint64, until time.Time) (matched bool, changed bool)
	IncrFailure(credentialID uint) (int, bool)
	SetBlacklistedWithChange(credentialID uint) (exists bool, changed bool)
	ClearFailure(credentialID uint) bool
	RecordBillingFailure(credentialID uint, expectedVersion uint64, threshold int, until time.Time) (streak int, cooling bool, exists bool)
	ResetBillingStreak(credentialID uint) bool
}

type entryRuntimeRegistry interface {
	SetEntryCooldownForEntry(groupID uint, entryID string, until time.Time) (exists bool, changed bool)
	IncrEntryFailureForEntry(groupID uint, entryID string) (int, bool)
	SetEntryBlacklistedForEntry(groupID uint, entryID string) (exists bool, changed bool)
	SetEntryBlacklistReleaseAt(groupID uint, entryID string, releaseAt time.Time) bool
	ClearEntryFailureForEntry(groupID uint, entryID string) bool
}

// blacklistReleaseRegistry schedules the local-only release of a blacklisted
// credential. It is resolved by assertion like the entry runtime boundary so
// registries that only need the compact mutation contract keep compiling.
type blacklistReleaseRegistry interface {
	SetBlacklistReleaseAt(credentialID uint, releaseAt time.Time) bool
}

type Handler struct {
	manager              *state.Manager
	channels             *channel.Registry
	registry             runtimeCredentialRegistry
	encryption           encryption.Service
	forwarder            AttemptForwarder
	dialects             dialect.Set
	stats                *health.StatsStore
	mutations            credentialMutationCoordinator
	limiter              AccessKeyRPMLimiter
	retryBudget          *ratelimit.RetryBudget
	requestLogSink       telemetry.RequestLogSink
	priceTables          PriceTableProvider
	accessQuota          *accessquota.Runtime
	catalog              *catalog.Runtime
	newRandom            func() *rand.Rand
	newRequestID         func() (string, error)
	captureFactory       CaptureFactory
	captureBudget        *capturebudget.Budget
	requestNow           func() time.Time
	now                  func() time.Time
	writeTimeout         time.Duration
	modelListLimit       int64
	logger               *logrus.Logger
	authFailureEvents    *utils.RateLimitedEventCounter
	routeNotFoundEvents  *utils.RateLimitedEventCounter
	affinityLookupEvents *utils.RateLimitedEventCounter
	lifecycle            *httplifecycle.Coordinator
	affinityCache        *affinity.Cache
	affinityStore        affinity.BindingStore
	affinityBindingLocks [affinityBindingLockStripes]sync.Mutex
	responseBindings     *state.ResponseBindings
	interactionBindings  interactionRouteBindings
	websocketLimits      websocketLimits
	websocketBudget      websocketBudget
	reserveOutputTokens  int64
}

func (handler *Handler) freezeAttemptPricing(
	selection scheduler.Selection,
	observations dialect.RequestMetadata,
	observationsAvailable bool,
) frozenAttemptPricing {
	frozen := frozenAttemptPricing{
		channelID:        string(selection.ChannelID),
		groupID:          selection.GroupID,
		upstreamModel:    optionalModelValue(selection.UpstreamModelID),
		applicable:       observations.ObserveUsage,
		metadataSet:      true,
		pricingMode:      observations.PricingMode,
		usageDiagnostics: observations.UsageDiagnostics,
		reasoning:        observations.Reasoning.Clone(),
	}
	if observationsAvailable && handler != nil && handler.priceTables != nil {
		frozen.table = handler.priceTables.Load()
	}
	return frozen
}

func NewHandler(
	channelRegistry *channel.Registry,
	manager *state.Manager,
	registry *state.CredentialRegistry,
	encryptionService encryption.Service,
	forwarder AttemptForwarder,
	dialects dialect.Set,
	stats *health.StatsStore,
	mutations *health.MutationCoordinator,
	limiter AccessKeyRPMLimiter,
	requestLogSink telemetry.RequestLogSink,
	priceTables PriceTableProvider,
	accessQuotas ...*accessquota.Runtime,
) *Handler {
	if limiter == nil {
		limiter = unlimitedAccessKeyRPMLimiter{}
	}
	if requestLogSink == nil {
		requestLogSink = telemetry.NoopRequestLogSink{}
	}
	handler := &Handler{
		manager: manager, channels: channelRegistry, registry: registry, encryption: encryptionService,
		forwarder: forwarder, dialects: dialects, stats: stats, mutations: mutations,
		limiter: limiter, retryBudget: ratelimit.NewRetryBudget(), requestLogSink: requestLogSink, priceTables: priceTables,
		affinityCache:       affinity.NewCache(),
		responseBindings:    state.NewResponseBindings(),
		interactionBindings: state.NewGeminiInteractionBindings(),
		websocketLimits:     defaultWebsocketLimits(),
		reserveOutputTokens: reserveOutputTokensFromEnv(),
		newRandom:           func() *rand.Rand { return rand.New(rand.NewSource(rand.Int63())) },
		newRequestID:        newRequestID,
		requestNow:          time.Now,
		now:                 time.Now,
		writeTimeout:        downstreamWriteTimeout,
		modelListLimit:      maxNonStreamingResponseBodyBytes,
		logger:              logrus.StandardLogger(),
		authFailureEvents: utils.NewRateLimitedEventCounter(
			time.Minute,
			time.Now,
		),
		routeNotFoundEvents: utils.NewRateLimitedEventCounter(
			time.Minute,
			time.Now,
		),
		affinityLookupEvents: utils.NewRateLimitedEventCounter(time.Minute, time.Now),
	}
	for _, runtime := range accessQuotas {
		if runtime != nil {
			handler.accessQuota = runtime
			break
		}
	}
	return handler
}

// NewHandlerWithLifecycle wires the process HTTP lifecycle coordinator into
// the production gateway while preserving the compact constructor used by
// focused gateway tests.
func NewHandlerWithLifecycle(
	manager *state.Manager,
	registry *state.CredentialRegistry,
	channelRegistry *channel.Registry,
	encryptionService encryption.Service,
	forwarder AttemptForwarder,
	dialects dialect.Set,
	stats *health.StatsStore,
	mutations *health.MutationCoordinator,
	limiter AccessKeyRPMLimiter,
	requestLogSink telemetry.RequestLogSink,
	priceTables PriceTableProvider,
	accessQuota *accessquota.Runtime,
	lifecycle *httplifecycle.Coordinator,
	responseBindings *state.ResponseBindings,
	interactionBindings *state.GeminiInteractionBindings,
	affinityCache *affinity.Cache,
	affinityStore affinity.BindingStore,
	catalogRuntime *catalog.Runtime,
) *Handler {
	handler := NewHandler(
		channelRegistry,
		manager,
		registry,
		encryptionService,
		forwarder,
		dialects,
		stats,
		mutations,
		limiter,
		requestLogSink,
		priceTables,
		accessQuota,
	)

	handler.lifecycle = lifecycle
	handler.responseBindings = responseBindings
	handler.interactionBindings = interactionBindings
	if affinityCache != nil {
		handler.affinityCache = affinityCache
	}
	handler.affinityStore = affinityStore
	handler.catalog = catalogRuntime
	return handler
}

type unlimitedAccessKeyRPMLimiter struct{}

func (unlimitedAccessKeyRPMLimiter) Allow(uint, int64) ratelimit.LimitDecision {
	return ratelimit.LimitDecision{Allowed: true}
}

type requestAccessQuotaAdmission struct {
	accessKeyID       uint
	concurrencyLimit  int
	snapshot          *state.ConfigSnapshot
	ticket            accessquota.Ticket
	admitted          bool
	reservedNanoUSD   int64
	estimateAvailable bool
}

// reserveOutputTokensFromEnv reads the server-side output budget once at
// construction. Invalid or non-positive values use the conservative default.
func reserveOutputTokensFromEnv() int64 {
	value, err := strconv.ParseInt(strings.TrimSpace(os.Getenv(accessQuotaReserveOutputTokensEnv)), 10, 64)
	if err != nil || value <= 0 {
		return defaultReserveOutputTokens
	}
	return value
}
