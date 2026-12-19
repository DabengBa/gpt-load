package gateway

import (
	"gpt-load/internal/affinity"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
	"math"
	"time"
)

const (
	maxRequestLogSummaryBytes = 4096
	requestLogTruncatedMarker = "...[truncated]"
)

type requestOutcome struct {
	status                telemetry.RequestStatus
	statusCode            int
	errorCode             string
	errorSummary          string
	upstreamModel         string
	upstreamReportedModel string
	responseModelObserved bool
	responseModelMismatch bool
}

type frozenAttemptPricing struct {
	channelID        string
	groupID          uint
	upstreamModel    string
	table            *pricing.Table
	applicable       bool
	metadataSet      bool
	pricingMode      pricing.Mode
	usageDiagnostics usage.Diagnostics
	reasoning        reasoning.Config
}

type requestRecorder struct {
	sink                         telemetry.RequestLogSink
	requestID                    string
	startedAt                    time.Time
	accessKeyID                  uint
	protocol                     protocol.Protocol
	operation                    execution.Operation
	clientModel                  string
	stream                       bool
	firstResponseMs              *int64
	reasoning                    reasoning.Config
	usageApplicable              bool
	requestedPricingMode         pricing.Mode
	usageDiagnostics             usage.Diagnostics
	affinityHit                  bool
	affinityOutcome              string
	affinityFallbackReason       string
	resolvedAffinityCredentialID uint
	// resolvedAffinityTarget is the exact bound route. affinity_hit requires an
	// exact route match; resolvedAffinityCredentialID stays the credential-level
	// diagnostic. No new persisted field is introduced.
	resolvedAffinityTarget       affinity.Target
	firstAttemptCredentialID     uint
	affinityHitAssignmentReached bool
	continuityHit                bool
	affinityKey                  string
	affinitySource               telemetry.AffinitySource
	affinityState                telemetry.AffinityState
	attempts                     []telemetry.Attempt
	attemptPricing               []frozenAttemptPricing
	pendingPricing               frozenAttemptPricing
	pricingPending               bool
	outcome                      requestOutcome
	usage                        telemetry.UsageObservation
	now                          func() time.Time
	redactor                     *redact.Redactor
	emitted                      bool
	capacityBlocked              bool

	pendingRetry          int
	retryStopReason       string
	dispatchReasonSummary string
}

func (recorder *requestRecorder) freezeNextAttemptPricing(frozen frozenAttemptPricing) {
	if recorder == nil {
		return
	}
	recorder.pendingPricing = frozen
	recorder.pricingPending = true
}

func newRequestRecorder(
	sink telemetry.RequestLogSink,
	requestID string,
	startedAt time.Time,
	accessKeyID uint,
	value protocol.Protocol,
	now func() time.Time,
) *requestRecorder {
	return &requestRecorder{
		sink: sink, requestID: requestID, startedAt: startedAt,
		accessKeyID: accessKeyID, protocol: value, now: now,
		pendingRetry:    -1,
		redactor:        redact.New(),
		usageApplicable: true,
		usage:           notApplicableUsageObservation(),
	}
}

func notApplicableUsageObservation() telemetry.UsageObservation {
	return telemetry.UsageObservation{
		Result: usage.Result{State: usage.StateNotApplicable},
		Pricing: telemetry.PricingObservation{
			CostState:           string(pricing.CostStateNotApplicable),
			PricingCompleteness: string(pricing.CompletenessNotApplicable),
		},
	}
}

func (recorder *requestRecorder) emit() {
	if recorder == nil || recorder.emitted || recorder.requestID == "" ||
		recorder.sink == nil || recorder.now == nil {
		return
	}
	recorder.emitted = true
	if recorder.outcome.status != telemetry.RequestStatusSuccess {
		recorder.setAffinityOutcome("", "")
	}
	recorder.freezeSensitiveInputErrorSummaries()
	completedAt := recorder.now()
	duration := completedAt.Sub(recorder.startedAt)
	if duration < 0 {
		duration = 0
	}
	reportedModel, modelConsistency := requestOutcomeModelConsistency(recorder.outcome)
	recorder.sink.Emit(telemetry.RequestEvent{
		RequestID:                    recorder.requestID,
		CompletedAt:                  completedAt.UTC(),
		AccessKeyID:                  recorder.accessKeyID,
		Protocol:                     recorder.protocol,
		ClientModel:                  recorder.clientModel,
		UpstreamModel:                recorder.outcome.upstreamModel,
		UpstreamReportedModel:        reportedModel,
		ModelConsistency:             modelConsistency,
		Status:                       recorder.outcome.status,
		StatusCode:                   recorder.outcome.statusCode,
		ErrorCode:                    recorder.outcome.errorCode,
		ErrorSummary:                 recorder.outcome.errorSummary,
		Stream:                       recorder.stream,
		FirstResponseMs:              recorder.firstResponseMs,
		DurationMs:                   duration.Milliseconds(),
		AffinityHit:                  recorder.affinityHit,
		AffinityOutcome:              recorder.affinityOutcome,
		AffinityFallbackReason:       recorder.affinityFallbackReason,
		ResolvedAffinityCredentialID: recorder.resolvedAffinityCredentialID,
		FirstAttemptCredentialID:     recorder.firstAttemptCredentialID,
		AffinityHitAssignmentReached: recorder.affinityHitAssignmentReached,
		ContinuityHit:                recorder.continuityHit,
		AffinityKey:                  recorder.affinityKey,
		AffinitySource:               recorder.affinitySource,
		AffinityState:                recorder.affinityState,
		RetryStopReason:              recorder.retryStopReason,
		DispatchReasonSummary:        recorder.dispatchReasonSummary,
		Reasoning:                    recorder.reasoning,
		Operation:                    recorder.operation,
		Attempts:                     append([]telemetry.Attempt(nil), recorder.attempts...),
		Usage:                        recorder.usage,
		BufferedStream:               recorder.stream && hasBufferedAttempts(recorder.attempts),
		BufferedPeakBytes:            maxBufferedAttemptBytes(recorder.attempts),
		ReleaseStartedMs:             firstReleaseStarted(recorder.attempts),
	})
}

func hasBufferedAttempts(attempts []telemetry.Attempt) bool {
	for _, attempt := range attempts {
		if attempt.BufferedStream || attempt.BufferedPeakBytes > 0 || attempt.BufferedSpilled || attempt.HTTPCommitted && !attempt.PayloadReleased {
			return true
		}
	}
	return false
}

func maxBufferedAttemptBytes(attempts []telemetry.Attempt) int64 {
	var value int64
	for _, attempt := range attempts {
		if attempt.BufferedPeakBytes > value {
			value = attempt.BufferedPeakBytes
		}
	}
	return value
}

func firstReleaseStarted(attempts []telemetry.Attempt) *int64 {
	for _, attempt := range attempts {
		if attempt.PayloadReleased {
			value := attempt.PayloadReleaseStartedMs
			return &value
		}
	}
	return nil
}

func maxInt64(left, right int64) int64 {
	if left > right {
		return left
	}
	return right
}

func (recorder *requestRecorder) freezeSensitiveInputErrorSummaries() {
	if recorder == nil ||
		(recorder.protocol != protocol.OpenAIImages &&
			recorder.protocol != protocol.OpenAIEmbeddings && recorder.protocol != protocol.GeminiEmbeddings && recorder.protocol != protocol.Rerank) {
		return
	}
	if recorder.outcome.errorCode != "" {
		capacitySummary := recorder.capacityBlocked
		recorder.outcome.errorSummary = fixedErrorSummary(recorder.outcome.errorCode)
		if capacitySummary {
			recorder.outcome.errorSummary += " [schedule_capacity_exhausted: remaining eligible route entries are at capacity]"
		}
	}
	for index := range recorder.attempts {
		if recorder.attempts[index].ErrorCode != "" {
			recorder.attempts[index].ErrorSummary = fixedErrorSummary(
				recorder.attempts[index].ErrorCode,
			)
		}
	}
}

func (recorder *requestRecorder) estimatedCostNanoUSD() int64 {
	if recorder == nil {
		return 0
	}
	total := pricing.NanoUSD(recorder.usage.Pricing.EstimatedCostNanoUSD)
	for _, attempt := range recorder.attempts {
		if attempt.Sequence == recorder.usage.AttemptSequence {
			continue
		}
		var ok bool
		total, ok = pricing.CheckedAddNanoUSD(total, pricing.NanoUSD(attempt.Pricing.EstimatedCostNanoUSD))
		if !ok {
			return math.MaxInt64 // fail closed on an unrepresentable quota debit
		}
	}
	return int64(total)
}

func (recorder *requestRecorder) setAffinityHit(hit bool) {
	if recorder != nil && hit {
		recorder.affinityHit = true
	}
}

func (recorder *requestRecorder) setAffinityOutcome(outcome, reason string) {
	if recorder == nil {
		return
	}
	recorder.affinityOutcome = outcome
	recorder.affinityFallbackReason = reason
}

func (recorder *requestRecorder) observeFinalAffinityOutcome(request requestAffinity, selection scheduler.Selection, ref state.CredentialRef) {
	if recorder == nil {
		return
	}
	outcome, reason := affinityOutcomeForAttempt(request, selection, ref, recorder.capacityBlocked)
	recorder.setAffinityOutcome(outcome, reason)
}

// observeAffinityHitComparison records whether the first attempt is exactly the
// route remembered by the affinity binding. A sibling model of the same
// credential is not a hit.
func (recorder *requestRecorder) observeAffinityHitComparison(selection scheduler.Selection) {
	if recorder == nil {
		return
	}
	recorder.affinityHitAssignmentReached = true
	bound := recorder.resolvedAffinityTarget
	if recorder.resolvedAffinityCredentialID == 0 || !bound.Valid() || selection.CredentialID != bound.CredentialID ||
		selection.GroupID != bound.GroupID || selection.EntryID != bound.EntryID {
		return
	}
	upstreamModel := ""
	if selection.UpstreamModelID != nil {
		upstreamModel = *selection.UpstreamModelID
	}
	recorder.setAffinityHit(upstreamModel == bound.UpstreamModelID)
}

func (recorder *requestRecorder) setContinuityHit(hit bool) {
	if recorder != nil && hit {
		recorder.continuityHit = true
	}
}

func (recorder *requestRecorder) setAffinityKey(key string) {
	if recorder != nil {
		recorder.affinityKey = key
	}
}

func (recorder *requestRecorder) setAffinityObservations(
	source telemetry.AffinitySource,
	state telemetry.AffinityState,
) {
	if recorder == nil {
		return
	}
	recorder.affinitySource = source
	recorder.affinityState = state
}

func requestOutcomeModelConsistency(
	outcome requestOutcome,
) (string, telemetry.ModelConsistency) {
	if outcome.status != telemetry.RequestStatusSuccess || outcome.upstreamModel == "" {
		return "", telemetry.ModelConsistencyNotApplicable
	}
	if !outcome.responseModelObserved || outcome.upstreamReportedModel == "" {
		return "", telemetry.ModelConsistencyUnknown
	}
	if outcome.responseModelMismatch || outcome.upstreamReportedModel != outcome.upstreamModel {
		return outcome.upstreamReportedModel, telemetry.ModelConsistencyMismatch
	}
	return outcome.upstreamReportedModel, telemetry.ModelConsistencyMatch
}

// observeDispatch fills every admission-observed recorder field in one place
// so Handle stays free of per-field wiring.
func (recorder *requestRecorder) observeDispatch(dispatch *requestDispatch) {
	if recorder == nil || dispatch == nil {
		return
	}
	recorder.setClientModel(dispatch.model)
	recorder.setOperation(dispatch.metadata.Operation)
	recorder.setStream(dispatch.metadata.Stream)
	recorder.setReasoning(dispatch.metadata.Reasoning)
	recorder.setUsageApplicable(dispatch.metadata.ObserveUsage)
	recorder.setPricingMode(dispatch.metadata.PricingMode)
	recorder.setUsageDiagnostics(dispatch.metadata.UsageDiagnostics)
	recorder.setAffinityKey(dispatch.affinity.displayKey)
	recorder.resolvedAffinityCredentialID = dispatch.affinity.preferredCredentialID
	recorder.resolvedAffinityTarget = dispatch.affinity.boundTarget
	recorder.setAffinityObservations(dispatch.affinity.source, dispatch.affinity.state)
}
