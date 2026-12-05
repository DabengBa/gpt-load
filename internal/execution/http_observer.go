package execution

import (
	"context"
	"net/http"
)

// HTTPObserver receives ordered notifications for bytes consumed by one
// selected upstream HTTP attempt. Implementations may run callbacks
// asynchronously, but must not assume they are called inline with transport
// operations.
type HTTPObserver interface {
	ObserveRequest(string, *http.Request)
	ObserveRequestBody(string, []byte)
	ObserveResponse(string, int, http.Header)
	ObserveResponseBody(string, []byte)
	ObserveResponseComplete(string, http.Header, error)
}

// HTTPObservationLifecycle optionally brackets an HTTP observation source.
// Begin is called before the source can emit any callback and End after its
// final completion callback returns, so an observer can distinguish "no
// callback can arrive" from "callbacks are still queued" without a timeout.
// An implementation must not block either call.
type HTTPObservationLifecycle interface {
	BeginHTTPObservation(string)
	EndHTTPObservation(string)
}

// These string keys are shared with the nested CPA module at the Bifrost
// context boundary, which cannot import this root module because it is a
// separate Go module. Standard context keys stay private to this module.
const (
	HTTPObserverContextKey  = "gpt-load.http-observer"
	HTTPAttemptIDContextKey = "gpt-load.http-attempt-id"
)

// observerContextKey is a private standard-context key. The Bifrost adapter
// bridges these values back to the public string keys above at the module edge.
type observerContextKey string

const (
	observerKey  observerContextKey = observerContextKey(HTTPObserverContextKey)
	attemptIDKey observerContextKey = observerContextKey(HTTPAttemptIDContextKey)
)

// WithHTTPObserver attaches an optional observer to an execution context.
func WithHTTPObserver(ctx context.Context, observer HTTPObserver) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	if observer == nil {
		return ctx
	}
	return context.WithValue(ctx, observerKey, observer)
}

// HTTPObserverFromContext returns the observer attached to ctx, if any.
func HTTPObserverFromContext(ctx context.Context) HTTPObserver {
	if ctx == nil {
		return nil
	}
	observer, _ := ctx.Value(observerKey).(HTTPObserver)
	return observer
}

// WithHTTPAttemptID binds the selected attempt identity to downstream HTTP
// execution contexts where the provider request type has no attempt field.
func WithHTTPAttemptID(ctx context.Context, attemptID string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, attemptIDKey, attemptID)
}

// HTTPAttemptIDFromContext returns the selected upstream attempt identity.
func HTTPAttemptIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	attemptID, _ := ctx.Value(attemptIDKey).(string)
	return attemptID
}
