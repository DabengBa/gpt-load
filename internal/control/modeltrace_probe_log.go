package control

import (
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"

	lmfpd "github.com/Ikaleio/lm-detector/sdk/go"

	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/pricing"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

func (s *Service) emitModelTraceRequestLog(
	run *modelTraceExecutionContext,
	executed modelTraceRequestResult,
) *string {
	if s == nil || s.requestLogSink == nil || executed.requestID == "" {
		return nil
	}
	s.requestLogSink.Emit(buildModelTraceRequestEvent(run, executed, run.priceTable, s.now().UTC()))
	logID := executed.requestID
	return &logID
}

func buildModelTraceRequestEvent(
	run *modelTraceExecutionContext,
	executed modelTraceRequestResult,
	priceTable *pricing.Table,
	completedAt time.Time,
) telemetry.RequestEvent {
	result := executed.attempt
	reason := classifyModelTraceEvidence(result)
	succeeded := strings.TrimSpace(result.GeneratedText) != "" && result.Error == nil &&
		result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices
	event := telemetry.RequestEvent{
		RequestID:     executed.requestID,
		CompletedAt:   completedAt,
		AccessKeyID:   0,
		Protocol:      run.target.protocol,
		Operation:     execution.OperationModelTrace,
		ClientModel:   run.target.model,
		UpstreamModel: run.target.model,
		Status:        telemetry.RequestStatusSuccess,
		StatusCode:    result.StatusCode,
		DurationMs:    max(executed.duration.Milliseconds(), 0),
	}
	if succeeded {
		// The gateway never reads a reported model on this path, so "unknown" is
		// the honest observation; the zero value would be rejected by the mapper.
		event.ModelConsistency = telemetry.ModelConsistencyUnknown
	} else {
		event.Status = telemetry.RequestStatusError
		event.ModelConsistency = telemetry.ModelConsistencyNotApplicable
		event.ErrorCode = probeReasonValue(reason)
	}
	decision := health.Decision{}
	if result.Error != nil {
		decision = health.JudgeExecution(health.ExecutionAttempt{
			DispatchState: result.DispatchState,
			StatusCode:    result.StatusCode,
			Header:        result.Header,
			Evidence:      result.Error,
			Now:           completedAt,
		}, health.DecisionContext{Operation: execution.OperationModelTrace})
	}
	failureCategory := telemetry.FailureCategoryOK
	if !succeeded {
		failureCategory = telemetry.FailureCategoryFromHealth(decision.Category)
	}
	summary := probeAttemptErrorSummary(result, run.group.HeaderRules)
	event.Attempts = []telemetry.Attempt{{
		Sequence:          int(executed.sequence),
		CompletedAt:       executed.completedAt,
		GroupID:           run.group.ID,
		GroupName:         run.group.Name,
		ChannelID:         run.group.ChannelID,
		CredentialID:      run.credential.ID,
		Operation:         execution.OperationModelTrace,
		RouteMode:         run.target.routeMode,
		UpstreamModel:     run.target.model,
		UpstreamRequestID: result.UpstreamRequestID,
		DispatchState:     result.DispatchState,
		ResponseStarted:   result.ResponseStarted,
		UpstreamProtocol:  result.UpstreamProtocol,
		StatusCode:        result.StatusCode,
		DurationMs:        max(executed.duration.Milliseconds(), 0),
		FailureCategory:   failureCategory,
		FailureOrigin:     decision.Origin,
		FailureScope:      decision.Scope,
		// A challenge is a single formal model request: it never reroutes and it
		// never applies a health effect.
		Action:       telemetry.ActionTerminate,
		Effect:       telemetry.EffectNone,
		ErrorCode:    "",
		ErrorSummary: summary,
	}}
	if !succeeded {
		event.Attempts[0].ErrorCode = probeReasonValue(reason)
	}
	if event.Status != telemetry.RequestStatusSuccess {
		event.ErrorSummary = summary
		if event.ErrorSummary == "" {
			event.ErrorSummary = event.ErrorCode
		}
	}
	event.Usage = modelTraceUsageObservation(run, executed, result, priceTable)
	return event
}

// modelTraceUsageObservation freezes the challenge usage like traffic: a
// dispatch that reported usage is priced against the table frozen before the
// challenge was sent, while a challenge with no usable usage is recorded as
// missing rather than silently becoming free.
func modelTraceUsageObservation(
	run *modelTraceExecutionContext,
	executed modelTraceRequestResult,
	result execution.AttemptResult,
	priceTable *pricing.Table,
) telemetry.UsageObservation {
	observation := telemetry.UsageObservation{
		Result:          usage.Result{State: usage.StateNotApplicable},
		GroupID:         run.group.ID,
		ChannelID:       run.group.ChannelID,
		CredentialID:    run.credential.ID,
		AttemptSequence: int(executed.sequence),
		Pricing: telemetry.PricingObservation{
			UpstreamModel:       run.target.model,
			CostState:           string(pricing.CostStateNotApplicable),
			PricingCompleteness: string(pricing.CompletenessNotApplicable),
		},
	}
	if result.DispatchState == execution.DispatchLocal || result.DispatchState == execution.DispatchNotSent {
		return observation
	}
	captured := usage.Result{}
	if result.Usage != nil {
		captured = result.Usage.Normalized
	}
	// A failed request can still have valid provider usage (for example a
	// truncated answer or a provider error after token generation). Preserve it
	// for formal accounting; only an absent/invalid usage observation becomes
	// missing. The attribution outcome must never decide whether tokens count.
	if !modelTraceUsableUsage(captured) {
		captured = usage.Result{State: usage.StateMissing}
	}
	observation.Result = captured
	observation.Pricing = telemetry.PricingObservation{
		UpstreamModel:       run.target.model,
		CostState:           string(pricing.CostStateUnpriced),
		PricingCompleteness: string(pricing.CompletenessUnavailable),
	}
	if priceTable == nil {
		return observation
	}
	quote, receipt := priceTable.QuoteForModeWithReceipt(
		pricing.Identity{ChannelID: string(run.group.ChannelID), ModelID: run.target.model},
		captured,
		pricing.ModeStandard,
	)
	observation.Pricing.CostState = string(quote.State)
	observation.Pricing.PricingCompleteness = string(quote.Completeness)
	observation.Pricing.EstimatedCostNanoUSD = int64(quote.EstimatedCostNanoUSD)
	if receipt != nil {
		if encoded, err := json.Marshal(receipt); err == nil {
			observation.Pricing.ReceiptJSON = string(encoded)
		}
	}
	return observation
}

// modelTraceAcceptedOutputs keeps only challenges that produced an answer, in
// challenge order. The analysis calibration therefore sees the real number of
// usable outputs instead of padded or partial text.
func modelTraceAcceptedOutputs(
	executed modelTraceExecutionContext,
	challenges []modelTraceChallengeDTO,
) []modelTraceOutput {
	outputs := make([]modelTraceOutput, 0, len(challenges))
	for index, challenge := range challenges {
		if index >= len(executed.outputs) {
			break
		}
		output := executed.outputs[index]
		if strings.TrimSpace(output.Text) == "" {
			continue
		}
		output.PromptID = challenge.ID
		output.ExpectedCount = challenge.ExpectedCount
		output.ChallengeIndex = index
		outputs = append(outputs, output)
	}
	return outputs
}

func logModelTraceProbe(outcome ModelTraceProbeResponse) {
	failure := ""
	if outcome.Failure != nil {
		failure = string(*outcome.Failure)
	}
	succeeded := 0
	for _, challenge := range outcome.Challenges {
		if challenge.Outcome == modelTraceChallengeSucceeded {
			succeeded++
		}
	}
	utils.LogPlaneBestEffort(
		logrus.StandardLogger(),
		logrus.InfoLevel,
		utils.LogPlaneControl,
		logrus.Fields{
			"event":             "modeltrace_probe_completed",
			"group_id":          outcome.GroupID,
			"model":             outcome.Model,
			"challenges":        len(outcome.Challenges),
			"challenges_passed": succeeded,
			"failure":           failure,
			"prediction":        modelTracePrediction(outcome.Analysis),
			"probability":       modelTraceProbability(outcome.Analysis),
			"used_outputs":      modelTraceUsedOutputs(outcome.Analysis),
		},
		"ModelTrace fingerprint probe completed",
	)
}

func modelTracePrediction(analysis *lmfpd.Analysis) string {
	if analysis == nil {
		return ""
	}
	return analysis.Prediction
}

func modelTraceProbability(analysis *lmfpd.Analysis) *float64 {
	if analysis == nil {
		return nil
	}
	return analysis.Probability
}

func modelTraceUsedOutputs(analysis *lmfpd.Analysis) int {
	if analysis == nil {
		return 0
	}
	return analysis.UsedOutputs
}

func (server *Server) handleModelTraceProbe(c *gin.Context) {
	var request ModelTraceRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "modeltrace_probe", mapControlJSONError(err))
		return
	}
	result, err := server.service.RunModelTraceProbe(c.Request.Context(), request)
	if err != nil {
		writeServiceError(c, "modeltrace_probe", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

// modelTraceUsableUsage reports whether a challenge result carries usage that
// can be priced. It mirrors the control-plane usage contract without importing
// the gateway's private helper.
func modelTraceUsableUsage(result usage.Result) bool {
	tokens := result.Tokens
	if tokens.UncachedInput < 0 || tokens.CacheRead < 0 || tokens.CacheWrite5M < 0 ||
		tokens.CacheWrite1H < 0 || tokens.CacheWriteUnknown < 0 || tokens.Output < 0 {
		return false
	}
	if _, ok := usage.CheckedTotal(tokens); !ok {
		return false
	}
	switch result.State {
	case usage.StateComplete, usage.StatePartial:
		return true
	case usage.StateMissing:
		return tokens == (usage.Tokens{})
	default:
		return false
	}
}

// modelTraceReason returns a stable pointer to one probe reason value. It is a
// production-local helper; tests have their own probeReasonOf.
func modelTraceReason(reason ProbeReason) *ProbeReason {
	value := reason
	return &value
}

// frozenModelTracePriceTable captures the currently published immutable table.
// A missing table is frozen as nil, which prices the challenge as unpriced.
