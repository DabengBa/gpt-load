// Package execution defines provider-neutral contracts for one selected upstream attempt.
package execution

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"time"

	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/protocol"
)

// ValidationError identifies one invalid contract field without embedding secret values.
type ValidationError struct {
	Field  string
	Reason string
}

// Error implements error.
func (e *ValidationError) Error() string {
	return fmt.Sprintf("%s: %s", e.Field, e.Reason)
}

// Operation identifies one logical upstream operation.
type Operation string

const (
	OperationChatCompletion       Operation = "chat_completion"
	OperationResponsesCreate      Operation = "responses_create"
	OperationInteractionsCreate   Operation = "interactions_create"
	OperationInteractionsGet      Operation = "interactions_get"
	OperationInteractionsCancel   Operation = "interactions_cancel"
	OperationInteractionsDelete   Operation = "interactions_delete"
	OperationResponsesRetrieve    Operation = "responses_retrieve"
	OperationResponsesDelete      Operation = "responses_delete"
	OperationResponsesCancel      Operation = "responses_cancel"
	OperationResponsesInputItems  Operation = "responses_input_items"
	OperationResponsesCompact     Operation = "responses_compact"
	OperationResponsesInputTokens Operation = "responses_input_tokens"
	OperationCountTokens          Operation = "count_tokens"
	OperationResponsesPassthrough Operation = "responses_passthrough"
	OperationImagesGenerate       Operation = "images_generate"
	OperationImagesEdit           Operation = "images_edit"
	OperationEmbeddingsCreate     Operation = "embeddings_create"
	OperationRerank               Operation = "rerank"
	OperationListModels           Operation = "list_models"
	OperationProbe                Operation = "probe"
	// OperationModelTrace is a formal model request that answers one ModelTrace
	// fingerprint challenge. It runs through the same attempt contract as any
	// generated-text request, so its outcome and usage are recorded like traffic;
	// only its attribution result stays a control-plane fact.
	OperationModelTrace Operation = "modeltrace"
)

// Valid reports whether the operation is supported by the execution contract.
func (o Operation) Valid() bool {
	switch o {
	case OperationChatCompletion,
		OperationInteractionsCreate,
		OperationInteractionsGet,
		OperationInteractionsCancel,
		OperationInteractionsDelete,
		OperationResponsesCreate,
		OperationResponsesRetrieve,
		OperationResponsesDelete,
		OperationResponsesCancel,
		OperationResponsesInputItems,
		OperationResponsesCompact,
		OperationResponsesInputTokens,
		OperationCountTokens,
		OperationResponsesPassthrough,
		OperationImagesGenerate,
		OperationImagesEdit,
		OperationEmbeddingsCreate,
		OperationRerank,
		OperationListModels,
		OperationProbe,
		OperationModelTrace:
		return true
	default:
		return false
	}
}

// ReplayPolicy describes the proof required before GPT-Load may dispatch the
// same logical request to another upstream candidate after a request may have
// reached an upstream.
type ReplayPolicy uint8

const (
	// ReplayPolicyLegacy preserves the established behavior of existing
	// operations. Individual health rules still decide whether retry is safe.
	ReplayPolicyLegacy ReplayPolicy = iota
	// ReplayPolicyRequireRejectedBeforeProcessing permits another dispatch only
	// when the provider explicitly proves that processing never started.
	ReplayPolicyRequireRejectedBeforeProcessing
)

// ReplayPolicy returns the operation-level replay contract.
func (o Operation) ReplayPolicy() ReplayPolicy {
	switch o {
	case OperationImagesGenerate, OperationImagesEdit, OperationEmbeddingsCreate, OperationRerank:
		return ReplayPolicyRequireRejectedBeforeProcessing
	default:
		return ReplayPolicyLegacy
	}
}

// RouteMode records the already-selected wire strategy for one attempt.
// Executors must execute this decision or reject it; they must not reroute it.
type RouteMode string

const (
	RouteNative    RouteMode = "native"
	RouteConverted RouteMode = "converted"
)

// Valid reports whether the route mode is recognized.
func (m RouteMode) Valid() bool {
	return m == RouteNative || m == RouteConverted
}

// RouteRequirement describes whether a request may use a converted route.
// It protects operation and provider-resource semantics, not optional model
// capabilities such as tools, reasoning, or multimodal input.
type RouteRequirement string

const (
	RouteRequirementAny    RouteRequirement = "any"
	RouteRequirementNative RouteRequirement = "native"
)

// Normalize maps the internal zero value to the default best-effort policy.
func (r RouteRequirement) Normalize() RouteRequirement {
	if r == "" {
		return RouteRequirementAny
	}
	return r
}

// Valid reports whether the normalized requirement is recognized.
func (r RouteRequirement) Valid() bool {
	switch r.Normalize() {
	case RouteRequirementAny, RouteRequirementNative:
		return true
	default:
		return false
	}
}

// Allows reports whether the selected wire route mode satisfies the native
// requirement. Target operation coverage is validated separately.
func (r RouteRequirement) Allows(mode RouteMode) bool {
	if !mode.Valid() || !r.Valid() {
		return false
	}
	return r.Normalize() == RouteRequirementAny || mode == RouteNative
}

// ResponsesStorePreference records the Responses Create storage requirement
// and whether an explicitly declared stateless compatibility route is allowed.
type ResponsesStorePreference string

const (
	ResponsesStorePreferenceNone         ResponsesStorePreference = ""
	ResponsesStorePreferencePreferStored ResponsesStorePreference = "prefer_stored"
	// 续接上一轮响应必须保留状态语义，不允许降级为无状态。
	ResponsesStorePreferenceRequireStored ResponsesStorePreference = "require_stored"
)

// Valid reports whether the Responses storage preference is recognized.
func (p ResponsesStorePreference) Valid() bool {
	return p == ResponsesStorePreferenceNone || p == ResponsesStorePreferencePreferStored ||
		p == ResponsesStorePreferenceRequireStored
}

// CredentialSnapshot is the exact logical credential selected for an attempt.
// Secret data is private and is never included in JSON.
type CredentialSnapshot struct {
	ID                 uint   `json:"id"`
	Version            uint64 `json:"version"`
	IdentityGeneration uint64 `json:"identity_generation"`

	data []byte
}

// NewCredentialSnapshot copies the credential data into a snapshot.
func NewCredentialSnapshot(id uint, version, identityGeneration uint64, data []byte) CredentialSnapshot {
	return CredentialSnapshot{
		ID:                 id,
		Version:            version,
		IdentityGeneration: identityGeneration,
		data:               cloneBytes(data),
	}
}

// Data returns an independent copy of the secret credential data.
func (c CredentialSnapshot) Data() []byte {
	return cloneBytes(c.data)
}

// Clone returns an independent credential snapshot.
func (c CredentialSnapshot) Clone() CredentialSnapshot {
	clone := c
	clone.data = cloneBytes(c.data)
	return clone
}

// MarshalJSON exposes only non-secret credential identity metadata.
func (c CredentialSnapshot) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		ID                 uint   `json:"id"`
		Version            uint64 `json:"version"`
		IdentityGeneration uint64 `json:"identity_generation"`
	}{
		ID:                 c.ID,
		Version:            c.Version,
		IdentityGeneration: c.IdentityGeneration,
	})
}

// AttemptTimeouts contains per-attempt timeout overrides. Zero inherits the caller default.
type AttemptTimeouts struct {
	FirstByte   time.Duration `json:"first_byte,omitempty"`
	Request     time.Duration `json:"request,omitempty"`
	StreamTotal time.Duration `json:"stream_total,omitempty"`
	StreamIdle  time.Duration `json:"stream_idle,omitempty"`
}

// AttemptSpec is a fully selected, provider-neutral upstream attempt.
// NewAttemptSpec or Clone must be used at ownership boundaries because Query,
// Header, ConfiguredHeaders, ConfiguredParameters, Body, TargetConfig, and Credential contain reference-backed values.
type AttemptSpec struct {
	RequestID      string            `json:"request_id"`
	AttemptID      string            `json:"attempt_id"`
	Sequence       uint32            `json:"sequence"`
	ChannelID      string            `json:"channel_id"`
	RouteMode      RouteMode         `json:"route_mode"`
	ClientProtocol protocol.Protocol `json:"client_protocol"`
	Operation      Operation         `json:"operation"`
	// ListModelsPrimaryOnly skips supplemental catalogs for a single address check.
	ListModelsPrimaryOnly    bool                     `json:"-"`
	RouteRequirement         RouteRequirement         `json:"route_requirement"`
	ResponsesStorePreference ResponsesStorePreference `json:"responses_store_preference,omitempty"`
	ResponsesStoreDowngraded bool                     `json:"responses_store_downgraded,omitempty"`
	ClientModel              string                   `json:"client_model,omitempty"`
	UpstreamModel            string                   `json:"upstream_model,omitempty"`
	Method                   string                   `json:"method"`
	Path                     string                   `json:"path"`
	Query                    url.Values               `json:"query,omitempty"`
	// RawQuery preserves the original query bytes when exact forwarding matters.
	// It is mutually exclusive with Query and intentionally is not URL-decoded.
	RawQuery string      `json:"raw_query,omitempty"`
	Header   http.Header `json:"header,omitempty"`
	Body     []byte      `json:"body,omitempty"`
	// ConfiguredHeaders 记录显式请求头规则的字段；最终值由 Header 提供，缺失表示移除。
	ConfiguredHeaders []string `json:"-"`
	// ConfiguredParameters 仅记录本次分组覆盖设置的字段，值从最终 Body 读取。
	ConfiguredParameters []string `json:"-"`
	// ReasoningEffortOverridden records that the selected entry, rather than
	// the client, supplied the effective reasoning effort.
	ReasoningEffortOverridden bool `json:"-"`
	// IncludeUsage asks the executor to request provider usage details when the
	// selected operation supports an explicit wire option.
	IncludeUsage bool `json:"include_usage,omitempty"`
	// ProbeMaxOutputTokens is the code-owned output budget for a probe. The
	// channel probe contract selects it; it is never applied to ordinary
	// requests. A generation probe must set it.
	ProbeMaxOutputTokens int `json:"probe_max_output_tokens,omitempty"`
	// ProbePreparedBody is an internal, code-owned model-probe preset after
	// group request preparation. It is never accepted from a client request.
	ProbePreparedBody []byte `json:"-"`
	// PromptText is the single code-owned user prompt of a diagnostic
	// generated-text request (OperationModelTrace). Like ProbeMaxOutputTokens it
	// replaces wire fields instead of adding them; ordinary requests never set it.
	PromptText string `json:"-"`

	// ContinuityKey is an opaque tenant-scoped value for provider-private
	// thinking/tool continuity. It is never persisted, logged, or exposed.
	ContinuityKey string `json:"-"`
	// TargetConfig is non-secret configuration resolved by the channel registry.
	TargetConfig     json.RawMessage         `json:"target_config,omitempty"`
	Timeouts         AttemptTimeouts         `json:"timeouts"`
	Credential       CredentialSnapshot      `json:"credential"`
	Proxy            outboundproxy.Effective `json:"-"`
	ProxyFingerprint string                  `json:"-"`
}

// NewAttemptSpec takes ownership of an independent clone of spec.
func NewAttemptSpec(spec AttemptSpec) AttemptSpec {
	spec.RouteRequirement = spec.RouteRequirement.Normalize()
	return spec.Clone()
}

// Clone returns an independent attempt specification.
func (s AttemptSpec) Clone() AttemptSpec {
	clone := s
	clone.Query = cloneValues(s.Query)
	clone.Header = cloneHeader(s.Header)
	clone.ConfiguredHeaders = append([]string(nil), s.ConfiguredHeaders...)
	clone.ConfiguredParameters = append([]string(nil), s.ConfiguredParameters...)
	clone.Body = cloneBytes(s.Body)
	clone.ProbePreparedBody = cloneBytes(s.ProbePreparedBody)
	clone.TargetConfig = cloneRawMessage(s.TargetConfig)
	clone.Credential = s.Credential.Clone()
	return clone
}

// Executor executes exactly the selected attempt described by AttemptSpec.
// Implementations must not mutate spec or retain reference-backed values from it.
type Executor interface {
	Execute(context.Context, AttemptSpec) AttemptResult
	ExecuteStream(context.Context, AttemptSpec, StreamSink) StreamResult
}

var _ json.Marshaler = CredentialSnapshot{}
