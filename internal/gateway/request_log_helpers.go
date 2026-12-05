package gateway

import (
	"gpt-load/internal/health"
	"gpt-load/internal/telemetry"
	"net/http"
)

func (recorder *requestRecorder) completeResponse(
	result UpstreamResult,
	decision health.Decision,
	upstreamModel string,
	attemptIndex int,
) {
	if recorder == nil {
		return
	}
	if isSuccessfulUnaryResult(result) {
		recorder.outcome = requestOutcome{
			status:                telemetry.RequestStatusSuccess,
			statusCode:            result.StatusCode,
			upstreamModel:         upstreamModel,
			upstreamReportedModel: result.UpstreamReportedModel,
			responseModelObserved: result.ResponseModelObserved,
			responseModelMismatch: result.ResponseModelMismatch,
		}
		recorder.bindUsage(attemptIndex, result.Usage, true)
		return
	}
	code := upstreamErrorCode(result, decision.Category)
	summary := result.ErrorSummary
	if attemptIndex >= 0 && attemptIndex < len(recorder.attempts) {
		summary = recorder.attempts[attemptIndex].ErrorSummary
	}
	if summary == "" {
		summary = fixedErrorSummary(code)
	}
	recorder.outcome = requestOutcome{
		status: telemetry.RequestStatusError, statusCode: result.StatusCode,
		errorCode: code, errorSummary: summary, upstreamModel: upstreamModel,
	}
	diagnostic := result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices &&
		result.ExecutionError != nil && isUpstreamDiagnosticErrorCode(result.ExecutionError.Code)
	if diagnostic {
		recorder.bindUsage(attemptIndex, result.Usage, true)
	} else {
		recorder.bindUsage(attemptIndex, result.Usage, reportedUsage(result.Usage))
	}
}
