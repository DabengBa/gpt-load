// Package execution defines provider-neutral contracts for one selected upstream attempt.
package execution

import (
	"net/http"
	"strings"
	"time"

	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/usage"
)

// DispatchState describes whether an attempt may have reached an upstream or
// was completed entirely within GPT-Load.
type DispatchState string

const (
	DispatchNotSent   DispatchState = "not_sent"
	DispatchMaybeSent DispatchState = "maybe_sent"
	DispatchLocal     DispatchState = "local"
)

// Valid reports whether the dispatch state is recognized.
func (s DispatchState) Valid() bool {
	return s == DispatchNotSent || s == DispatchMaybeSent || s == DispatchLocal
}

// MaxErrorSummaryLength bounds sanitized error messages retained by the contract.
const MaxErrorSummaryLength = 4096

// ErrorOrigin identifies the responsibility domain where a failure originated.
type ErrorOrigin string

const (
	ErrorOriginClient     ErrorOrigin = "client"
	ErrorOriginUpstream   ErrorOrigin = "upstream"
	ErrorOriginDownstream ErrorOrigin = "downstream"
	ErrorOriginInternal   ErrorOrigin = "internal"
)

// Valid reports whether the optional origin is recognized.
func (o ErrorOrigin) Valid() bool {
	switch o {
	case "", ErrorOriginClient, ErrorOriginUpstream, ErrorOriginDownstream, ErrorOriginInternal:
		return true
	default:
		return false
	}
}

// ErrorScope identifies the resource boundary affected by a failure.
type ErrorScope string

const (
	ErrorScopeRequest    ErrorScope = "request"
	ErrorScopeModel      ErrorScope = "model"
	ErrorScopeCredential ErrorScope = "credential"
	ErrorScopeGroup      ErrorScope = "group"
)

// Valid reports whether the optional scope is recognized.
func (s ErrorScope) Valid() bool {
	switch s {
	case "", ErrorScopeRequest, ErrorScopeModel, ErrorScopeCredential, ErrorScopeGroup:
		return true
	default:
		return false
	}
}

// ErrorKind is the stable category used for retry and health decisions.
type ErrorKind string

const (
	ErrorKindTransport             ErrorKind = "transport"
	ErrorKindTimeout               ErrorKind = "timeout"
	ErrorKindCanceled              ErrorKind = "canceled"
	ErrorKindHTTP                  ErrorKind = "http"
	ErrorKindProvider              ErrorKind = "provider"
	ErrorKindInvalidRequest        ErrorKind = "invalid_request"
	ErrorKindConversionUnsupported ErrorKind = "conversion_unsupported"
	ErrorKindInternal              ErrorKind = "internal"
)

const (
	ErrorCodeCriticalSemanticLoss         = "critical_semantic_loss"
	ErrorCodeTargetConversionNotSupported = "target_conversion_not_supported"
	ErrorCodeTargetSerializationFailed    = "target_serialization_failed"
)

// Valid reports whether the error kind is recognized.
func (k ErrorKind) Valid() bool {
	switch k {
	case ErrorKindTransport,
		ErrorKindTimeout,
		ErrorKindCanceled,
		ErrorKindHTTP,
		ErrorKindProvider,
		ErrorKindInvalidRequest,
		ErrorKindConversionUnsupported,
		ErrorKindInternal:
		return true
	default:
		return false
	}
}

// FailureHint is a provider-neutral classification hint. GPT-Load remains the
// owner of health and retry decisions.
type FailureHint string

const (
	FailureHintInvalidCredential       FailureHint = "invalid_credential"
	FailureHintRefreshRequired         FailureHint = "refresh_required"
	FailureHintRefreshUnavailable      FailureHint = "refresh_temporarily_unavailable"
	FailureHintReauthorizationRequired FailureHint = "reauthorization_required"
	FailureHintRateLimited             FailureHint = "rate_limited"
	FailureHintRequestRejected         FailureHint = "request_rejected"
	FailureHintCandidateUnavailable    FailureHint = "candidate_unavailable"
	FailureHintModelUnavailable        FailureHint = "model_unavailable"
	FailureHintHostError               FailureHint = "host_error"
	FailureHintInsufficientBalance     FailureHint = "insufficient_balance"
)

// Valid reports whether the optional hint is recognized.
func (h FailureHint) Valid() bool {
	switch h {
	case "", FailureHintInvalidCredential, FailureHintRefreshRequired,
		FailureHintRefreshUnavailable,
		FailureHintReauthorizationRequired, FailureHintRateLimited,
		FailureHintRequestRejected, FailureHintCandidateUnavailable,
		FailureHintModelUnavailable, FailureHintHostError,
		FailureHintInsufficientBalance:
		return true
	default:
		return false
	}
}

// insufficientBalanceMarkers 是「余额/付费不足」的保守特征表：只收录明确指向
// 账户余额、付费配额的信号。会自愈的窗口限流（quota_exceeded、resource_exhausted、
// usage_limit_reached）刻意不在其中，仍归限流处理。
var insufficientBalanceMarkers = []string{
	"insufficient_quota", "insufficient quota",
	"insufficient balance", "insufficient_balance",
	"insufficient credits", "insufficient_credits",
	"credit balance", "balance is too low", "balance insufficient",
	"exceeded your current quota",
	"payment required", "payment_required",
	"余额不足", "额度不足", "欠费", "预扣费额度",
}

// InsufficientBalanceSignal reports whether an upstream status or error text
// carries an explicit account-billing signal. HTTP 402 alone is sufficient;
// otherwise any marker match inside type/code/message qualifies. Classifiers
// must evaluate this before status-based rate-limit and auth rules: providers
// report quota exhaustion as 429 (OpenAI insufficient_quota) and occasionally
// as 401/403.
func InsufficientBalanceSignal(statusCode int, values ...string) bool {
	if statusCode == http.StatusPaymentRequired {
		return true
	}
	markers := strings.ToLower(strings.Join(values, " "))
	for _, marker := range insufficientBalanceMarkers {
		if strings.Contains(markers, marker) {
			return true
		}
	}
	return false
}

// ReplaySafety records whether a provider has explicitly confirmed that the
// failed model request was rejected before processing.
type ReplaySafety string

const (
	ReplaySafetyUnknown                  ReplaySafety = "unknown"
	ReplaySafetyRejectedBeforeProcessing ReplaySafety = "rejected_before_processing"
)

func (s ReplaySafety) Valid() bool {
	return s == "" || s == ReplaySafetyUnknown || s == ReplaySafetyRejectedBeforeProcessing
}

// ErrorEvidence contains provider-neutral evidence for an unsuccessful attempt.
// Summary may retain a bounded, sanitized upstream error message; raw error
// bodies are never retained.
type ErrorEvidence struct {
	Kind       ErrorKind   `json:"kind"`
	Hint       FailureHint `json:"hint,omitempty"`
	OriginHint ErrorOrigin `json:"origin_hint,omitempty"`
	ScopeHint  ErrorScope  `json:"scope_hint,omitempty"`
	StatusCode int         `json:"status_code,omitempty"`
	Type       string      `json:"type,omitempty"`
	Code       string      `json:"code,omitempty"`
	Summary    string      `json:"summary,omitempty"`
	// ClientMessage is explicitly safe for downstream use. Only local failures
	// may set it; never copy upstream errors or request content into it.
	ClientMessage string        `json:"-"`
	RequestID     string        `json:"request_id,omitempty"`
	RetryAfter    time.Duration `json:"retry_after,omitempty"`
	ReplaySafety  ReplaySafety  `json:"replay_safety,omitempty"`
	// Probe route diagnostics are bounded booleans derived from the executed
	// request path and the raw upstream response. They carry no URL or body
	// text and never replace the health failure decision.
	ProbeDuplicateVersionPath bool        `json:"probe_duplicate_version_path,omitempty"`
	ProbeRawNonJSON404        bool        `json:"probe_raw_non_json_404,omitempty"`
	Header                    http.Header `json:"-"`
}

// Clone returns an independent error evidence value.
func (e ErrorEvidence) Clone() ErrorEvidence {
	clone := e
	clone.Header = cloneHeader(e.Header)
	return clone
}

// UsageEvidence contains normalized usage and the raw provider evidence used to derive it.
type UsageEvidence struct {
	Normalized usage.Result `json:"normalized"`
	Raw        []byte       `json:"raw,omitempty"`
}

// Clone returns an independent usage evidence value.
func (e UsageEvidence) Clone() UsageEvidence {
	clone := e
	clone.Raw = cloneBytes(e.Raw)
	return clone
}

// AttemptResult is the terminal result of a non-streaming attempt.
// The result owns Header, Body, Usage, and Error after return from Executor.
type AttemptResult struct {
	DispatchState     DispatchState     `json:"dispatch_state"`
	ResponseStarted   bool              `json:"response_started"`
	UpstreamProtocol  protocol.Protocol `json:"upstream_protocol,omitempty"`
	AppliedReasoning  *reasoning.Config `json:"applied_reasoning,omitempty"`
	StatusCode        int               `json:"status_code,omitempty"`
	Header            http.Header       `json:"header,omitempty"`
	Body              []byte            `json:"body,omitempty"`
	Model             string            `json:"model,omitempty"`
	UpstreamRequestID string            `json:"upstream_request_id,omitempty"`
	Usage             *UsageEvidence    `json:"usage,omitempty"`
	Error             *ErrorEvidence    `json:"error,omitempty"`
	// ProbeAnswerPresent reports whether a probe response contained usable
	// generated text. It is only set for OperationProbe results.
	ProbeAnswerPresent bool `json:"probe_answer_present,omitempty"`
	// ProbeResponseInvalid reports whether a probe response could not be parsed
	// as the selected protocol's wire shape at all (non-JSON body, missing
	// required protocol fields). It is only set for OperationProbe results and
	// lets the control layer distinguish invalid_response from no_answer: a
	// parseable response without text is no_answer, an unparseable one is invalid.
	ProbeResponseInvalid bool `json:"probe_response_invalid,omitempty"`
	// GeneratedText is the single generated answer extracted from a diagnostic
	// response (OperationModelTrace). It is deliberately independent of the probe
	// answer flags so the challenge path cannot inherit probe judgement semantics.
	GeneratedText string `json:"generated_text,omitempty"`
	// GeneratedTextInvalid reports that a diagnostic response could not be parsed
	// as the selected protocol's wire shape at all.
	GeneratedTextInvalid bool `json:"generated_text_invalid,omitempty"`
}

// Clone returns an independent attempt result.
func (r AttemptResult) Clone() AttemptResult {
	clone := r
	clone.Header = cloneHeader(r.Header)
	clone.Body = cloneBytes(r.Body)
	if r.Usage != nil {
		usage := r.Usage.Clone()
		clone.Usage = &usage
	}
	if r.Error != nil {
		evidence := r.Error.Clone()
		clone.Error = &evidence
	}
	if r.AppliedReasoning != nil {
		reasoningConfig := r.AppliedReasoning.Clone()
		clone.AppliedReasoning = &reasoningConfig
	}
	return clone
}

// StreamEventKind identifies one streaming event category.
type StreamEventKind string

const (
	StreamEventReady StreamEventKind = "ready"
	StreamEventData  StreamEventKind = "data"
	StreamEventUsage StreamEventKind = "usage"
)

// Valid reports whether the streaming event kind is recognized.
func (k StreamEventKind) Valid() bool {
	return k == StreamEventReady || k == StreamEventData || k == StreamEventUsage
}

// StreamEvent is one ordered item emitted by a streaming attempt.
// Ownership of Header, Data, and Usage transfers to the stream sink. Executors
// must not mutate or reuse reference-backed event values after the sink call.
type StreamEvent struct {
	Sequence          uint64          `json:"sequence"`
	Kind              StreamEventKind `json:"kind"`
	StatusCode        int             `json:"status_code,omitempty"`
	Header            http.Header     `json:"header,omitempty"`
	UpstreamRequestID string          `json:"upstream_request_id,omitempty"`
	Data              []byte          `json:"data,omitempty"`
	Usage             *UsageEvidence  `json:"usage,omitempty"`
}

// Clone returns an independent stream event.
func (e StreamEvent) Clone() StreamEvent {
	clone := e
	clone.Header = cloneHeader(e.Header)
	clone.Data = cloneBytes(e.Data)
	if e.Usage != nil {
		usage := e.Usage.Clone()
		clone.Usage = &usage
	}
	return clone
}

// StreamResult is the terminal metadata returned after streaming ends.
// The result owns Header, Usage, and Error after return from Executor.
type StreamResult struct {
	DispatchState     DispatchState     `json:"dispatch_state"`
	ResponseStarted   bool              `json:"response_started"`
	UpstreamProtocol  protocol.Protocol `json:"upstream_protocol,omitempty"`
	AppliedReasoning  *reasoning.Config `json:"applied_reasoning,omitempty"`
	StatusCode        int               `json:"status_code,omitempty"`
	Header            http.Header       `json:"header,omitempty"`
	Model             string            `json:"model,omitempty"`
	UpstreamRequestID string            `json:"upstream_request_id,omitempty"`
	Usage             *UsageEvidence    `json:"usage,omitempty"`
	Error             *ErrorEvidence    `json:"error,omitempty"`
}

// Clone returns an independent streaming result.
func (r StreamResult) Clone() StreamResult {
	clone := r
	clone.Header = cloneHeader(r.Header)
	if r.Usage != nil {
		usage := r.Usage.Clone()
		clone.Usage = &usage
	}
	if r.Error != nil {
		evidence := r.Error.Clone()
		clone.Error = &evidence
	}
	if r.AppliedReasoning != nil {
		reasoningConfig := r.AppliedReasoning.Clone()
		clone.AppliedReasoning = &reasoningConfig
	}
	return clone
}

// StreamSink consumes events synchronously. Returning an error stops the stream.
type StreamSink func(StreamEvent) error
