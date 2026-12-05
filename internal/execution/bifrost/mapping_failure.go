package bifrost

import (
	"net/http"

	"gpt-load/internal/execution"
)

// Failure constructors keep attempt/stream result states consistent across mappings.
func notSentUnaryFailure(kind execution.ErrorKind, summary string) execution.AttemptResult {
	return execution.AttemptResult{
		DispatchState: execution.DispatchNotSent,
		Error:         &execution.ErrorEvidence{Kind: kind, Summary: summary},
	}
}

func notSentConversionFailure(code, summary string) execution.AttemptResult {
	return execution.AttemptResult{
		DispatchState: execution.DispatchNotSent,
		Error: &execution.ErrorEvidence{
			Kind:    execution.ErrorKindConversionUnsupported,
			Code:    code,
			Summary: summary,
		},
	}
}

func attemptedUnaryFailure(kind execution.ErrorKind, summary string) execution.AttemptResult {
	return execution.AttemptResult{
		DispatchState: execution.DispatchMaybeSent,
		Error:         &execution.ErrorEvidence{Kind: kind, Summary: summary},
	}
}

func startedUnaryFailure(status int, headers http.Header, kind execution.ErrorKind, summary string) execution.AttemptResult {
	requestID := upstreamRequestID(headers)
	return execution.AttemptResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		UpstreamRequestID: requestID,
		Error: &execution.ErrorEvidence{
			Kind:      kind,
			Summary:   summary,
			RequestID: requestID,
		},
	}
}

func notSentStreamFailure(kind execution.ErrorKind, summary string) execution.StreamResult {
	return execution.StreamResult{
		DispatchState: execution.DispatchNotSent,
		Error:         &execution.ErrorEvidence{Kind: kind, Summary: summary},
	}
}

func attemptedStreamFailure(kind execution.ErrorKind, summary string) execution.StreamResult {
	return execution.StreamResult{
		DispatchState: execution.DispatchMaybeSent,
		Error:         &execution.ErrorEvidence{Kind: kind, Summary: summary},
	}
}

func streamFromAttemptFailure(failure execution.AttemptResult) execution.StreamResult {
	return execution.StreamResult{
		DispatchState: failure.DispatchState,
		Error:         cloneError(failure.Error),
	}
}

func streamSinkFailure(headers http.Header, requestID, model string, usageEvidence *execution.UsageEvidence) execution.StreamResult {
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        http.StatusOK,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      execution.ErrorKindCanceled,
			Summary:   "stream consumer stopped",
			RequestID: requestID,
		},
	}
}

func cloneUsage(source *execution.UsageEvidence) *execution.UsageEvidence {
	if source == nil {
		return nil
	}
	clone := source.Clone()
	return &clone
}

func cloneError(source *execution.ErrorEvidence) *execution.ErrorEvidence {
	if source == nil {
		return nil
	}
	clone := source.Clone()
	return &clone
}
