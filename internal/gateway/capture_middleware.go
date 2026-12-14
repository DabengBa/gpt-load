package gateway

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"sort"
	"strconv"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/execution"
	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/state"
)

func (handler *Handler) SetCaptureFactory(factory CaptureFactory) {
	if handler != nil {
		handler.captureFactory = factory
	}
}

// SetCaptureBudget installs a shared budget for queued capture bytes. A nil
// budget means unlimited; callers inject the same instance used by the store.
func (handler *Handler) SetCaptureBudget(budget *capturebudget.Budget) {
	if handler != nil {
		handler.captureBudget = budget
	}
}
func (handler *Handler) CaptureMiddleware() gin.HandlerFunc {
	return func(ginContext *gin.Context) {
		captureDataPlaneRequest(handler, ginContext)
		defer func() { _ = finalizeDataPlaneCapture(ginContext) }()
		if ginContext != nil {
			ginContext.Next()
		}
	}
}
func captureDataPlaneRequest(handler *Handler, ginContext *gin.Context) {
	if handler == nil || handler.captureFactory == nil || ginContext == nil || ginContext.Request == nil ||
		ginContext.Request.URL == nil || !isDataPlaneNamespacePath(ginContext.Request.URL.Path) {
		return
	}
	if _, exists := ginContext.Get(captureContextKey); exists {
		return
	}
	if admission, ok := handler.captureFactory.(captureSessionAdmission); ok && !admission.CanStartSession() {
		ginContext.Set(captureContextKey, nil)
		if provider, ok := handler.captureFactory.(interface {
			CaptureReporter() CaptureBudgetReporter
		}); ok {
			reporter := provider.CaptureReporter()
			if reporter != nil {
				reporter.RecordDroppedSession()
			}
		}
		return
	}
	request := ginContext.Request
	metadata := CaptureSessionMetadata{Method: request.Method, Headers: request.Header.Clone()}
	if request.URL != nil {
		metadata.Path = request.URL.Path
	}
	capture := newDeferredDataPlaneCapture(handler.captureFactory, handler.captureBudget, metadata, request.Context())
	// Install the coordinator before any asynchronous storage work so route
	// terminal hooks cannot create a second capture after an init failure.
	ginContext.Set(captureContextKey, capture)
	if capture.clientAttempt != nil {
		if appendErr := capture.clientAttempt.AppendRequestHeaders(serializeHeaders(request.Header)); appendErr != nil {
			capture.recordFailure(fmt.Errorf("capture request headers: %w", appendErr))
		}
	}
	if request.Body != nil {
		request.Body = &captureRequestBody{
			ReadCloser: request.Body,
			context:    request.Context(),
			observe: func(data []byte) {
				if capture.clientAttempt != nil {
					if err := capture.clientAttempt.AppendRequestBody(data); err != nil {
						capture.recordFailure(fmt.Errorf("capture request body: %w", err))
					}
				}
			},
			recordReadError:  capture.recordRequestError,
			recordCloseError: capture.recordRequestClose,
			recordFailure:    capture.recordFailure,
			recordOutcome:    capture.recordRequestOutcome,
		}
	}
	ginContext.Writer = newCaptureResponseWriter(
		ginContext.Writer,
		capture.clientAttempt,
		capture.recordFailure,
	)
}
func finalizeDataPlaneCapture(ginContext *gin.Context) error {
	if ginContext == nil {
		return nil
	}
	value, exists := ginContext.Get(captureContextKey)
	if !exists {
		return nil
	}
	capture, ok := value.(*dataPlaneCapture)
	if !ok || capture == nil {
		return nil
	}
	return capture.finalize(capture.requestContext)
}
func captureFromContext(ginContext *gin.Context) *dataPlaneCapture {
	if ginContext == nil {
		return nil
	}
	value, _ := ginContext.Get(captureContextKey)
	capture, _ := value.(*dataPlaneCapture)
	return capture
}
func (capture *dataPlaneCapture) beginForward(ctx context.Context, input ForwardInput) (CaptureAttempt, *captureHTTPObserver, context.Context, bool) {
	if ctx == nil {
		ctx = context.Background()
	}
	attemptContext := execution.WithHTTPAttemptID(ctx, input.AttemptID)
	if capture == nil || !capture.captureEnabled() {
		return nil, nil, attemptContext, false
	}
	if !capture.beginForwardCapture() {
		return nil, nil, attemptContext, false
	}
	fields := map[string]string{"kind": "forward"}
	if input.Credential.ID != 0 {
		fields["credential_id"] = strconv.FormatUint(uint64(input.Credential.ID), 10)
	}
	attempt := capture.startAttempt(CaptureAttemptMetadata{
		AttemptID: input.AttemptID,
		Sequence:  input.AttemptSequence,
		Fields:    fields,
	})
	if attempt == nil {
		return nil, nil, attemptContext, true
	}
	observer := newCaptureHTTPObserver(&credentialHeaderCaptureAttempt{CaptureAttempt: attempt, names: state.CaptureCredentialHeaders(input.Group.HeaderRules)}, input.AttemptID)
	observer.setFailureSink(capture.recordObserverFailure)
	if !captureObserverSourceAvailable(input) {
		return attempt, nil, attemptContext, true
	}
	return attempt, observer, execution.WithHTTPObserver(attemptContext, observer), true
}

type credentialHeaderCaptureAttempt struct {
	CaptureAttempt
	names map[string]bool
}

func (a *credentialHeaderCaptureAttempt) AppendRequestHeaders(data []byte) error {
	return a.CaptureAttempt.AppendRequestHeaders(state.RedactCaptureHeaders(data, a.names))
}

func (a *credentialHeaderCaptureAttempt) RecordResponseTermination(kind, detail string) error {
	if events, ok := a.CaptureAttempt.(captureResponseTerminationEvents); ok {
		return events.RecordResponseTermination(kind, detail)
	}
	return fmt.Errorf("capture attempt cannot record response termination")
}
func (a *credentialHeaderCaptureAttempt) RecordResponseError(err error) error {
	if events, ok := a.CaptureAttempt.(captureResponseEvents); ok {
		return events.RecordResponseError(err)
	}
	return nil
}
func (a *credentialHeaderCaptureAttempt) RecordResponseFlush() error {
	if events, ok := a.CaptureAttempt.(captureResponseEvents); ok {
		return events.RecordResponseFlush()
	}
	return nil
}
func (a *credentialHeaderCaptureAttempt) RecordResponseShortWrite(written, requested int) error {
	if events, ok := a.CaptureAttempt.(captureResponseEvents); ok {
		return events.RecordResponseShortWrite(written, requested)
	}
	return nil
}
func captureObserverSourceAvailable(input ForwardInput) bool {
	// Every registered channel that reaches beginForward uses an HTTP provider
	// adapter. WebSocket attempts use a separate path and never reach here.
	return input.ChannelID != ""
}
func (capture *dataPlaneCapture) normalizeAndFinishForward(
	attempt CaptureAttempt,
	observer *captureHTTPObserver,
	result UpstreamResult,
) UpstreamResult {
	return capture.normalizeAndFinishForwardOwned(attempt, observer, result, true)
}
func (capture *dataPlaneCapture) normalizeAndFinishForwardOwned(
	attempt CaptureAttempt,
	observer *captureHTTPObserver,
	result UpstreamResult,
	owned bool,
) UpstreamResult {
	result = normalizeUpstreamResultContract(result)
	if owned {
		capture.finishForward(attempt, observer, result)
	}
	return result
}
func (capture *dataPlaneCapture) finishForward(attempt CaptureAttempt, observer *captureHTTPObserver, result UpstreamResult) {
	if attempt == nil {
		capture.finishForwardCapture()
		return
	}
	if observer != nil {
		if captureShouldAwaitObserver(result) {
			observer.AwaitCompletion()
		} else {
			observer.NoCompletionSource()
		}
	}
	go func() {
		defer capture.finishForwardCapture()
		if observer != nil {
			observer.Wait()
			if observer.failureValue() != nil {
				// Capture failures affect only capture terminal state, never the
				// response returned by the data plane.
				capture.recordFailure(observer.failureValue())
			}
		}
		capture.finishAttempt(attempt, result.Err)
	}()
}
func captureShouldAwaitObserver(result UpstreamResult) bool {
	if result.DispatchState == execution.DispatchLocal || result.DispatchState == execution.DispatchNotSent {
		return false
	}
	if isConversionUnsupportedResult(result) {
		return false
	}
	return result.Err != nil || result.DispatchState == execution.DispatchMaybeSent ||
		result.RequestWritten || result.ResponseStarted || result.Committed || result.StatusCode != 0
}
func serializeHeaders(headers http.Header) []byte {
	if len(headers) == 0 {
		return nil
	}
	keys := make([]string, 0, len(headers))
	for key := range headers {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var output bytes.Buffer
	for _, key := range keys {
		for _, value := range headers[key] {
			output.WriteString(key)
			output.WriteString(": ")
			output.WriteString(value)
			output.WriteString("\r\n")
		}
	}
	return output.Bytes()
}
