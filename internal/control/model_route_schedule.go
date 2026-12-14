// Central model-route schedule management API (design
// docs/design/model-route-central-scheduling.md §5): cross-group aggregation
// by external model name, per-context detail with entry-level circuit breaker
// state, transactional tri-state PATCH with optimistic snapshot revision, and
// per-entry runtime recovery.
package control

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

// scheduleBreakerSourceDefault marks a breaker parameter resolved from the
// built-in behavior instead of an explicit entry override (§5.3).
const scheduleBreakerSourceDefault = "default"

// scheduleBreakerSourceEntry marks a breaker parameter explicitly configured
// on the route entry (§5.3).
const scheduleBreakerSourceEntry = "entry"

// scheduleDefaultModelCooldownSeconds is the effective model-level cooldown
// when the entry does not override it: the judge's model-unavailable default
// of one hour (internal/health/execution_judge.go).
const scheduleDefaultModelCooldownSeconds = 3600

// modelRouteScheduleRevisionConflict rejects a schedule PATCH whose optimistic
// snapshot_revision no longer matches the published snapshot (§5.5).
var modelRouteScheduleRevisionConflict = &app_errors.APIError{
	HTTPStatus: http.StatusConflict,
	Code:       "MODEL_ROUTE_SCHEDULE_REVISION_CONFLICT",
	Message:    "Snapshot revision changed, reload and retry",
}

var modelRouteScheduleRuntimeConflict = &app_errors.APIError{
	HTTPStatus: http.StatusConflict,
	Code:       "MODEL_ROUTE_SCHEDULE_RUNTIME_CONFLICT",
	Message:    "Route entry runtime changed, reload and retry",
}

type modelRouteScheduleIndexItem struct {
	ExternalModel         string              `json:"external_model"`
	Protocol              protocol.Protocol   `json:"protocol"`
	Operation             execution.Operation `json:"operation"`
	CandidateCount        int                 `json:"candidate_count"`
	GroupCount            int                 `json:"group_count"`
	CooledCandidates      int                 `json:"cooled_candidates"`
	BlacklistedCandidates int                 `json:"blacklisted_candidates"`
}

type modelRouteScheduleIndexResponse struct {
	Items []modelRouteScheduleIndexItem `json:"items"`
}

type modelRouteScheduleDetailRequest struct {
	Protocol      protocol.Protocol
	ExternalModel string
	Operation     execution.Operation
	AccessKeyID   uint
}

type scheduleBreakerParameterView struct {
	BlacklistThreshold *int `json:"blacklist_threshold"`
	CooldownSeconds    *int `json:"cooldown_seconds"`
}

type scheduleBreakerSourcesView struct {
	BlacklistThreshold string `json:"blacklist_threshold"`
	CooldownSeconds    string `json:"cooldown_seconds"`
}

// scheduleBreakerView is the §5.3 response triple: configured (explicit entry
// override, null when absent), effective (resolved values) and per-parameter
// entry|default sources.
type scheduleBreakerView struct {
	Configured scheduleBreakerParameterView `json:"configured"`
	Effective  scheduleBreakerParameterView `json:"effective"`
	Sources    scheduleBreakerSourcesView   `json:"sources"`
}

type scheduleEntryRuntimeView struct {
	State                state.EntryRuntimeState `json:"state"`
	CooldownUntilMS      *int64                  `json:"cooldown_until_ms"`
	BlacklistReleaseAtMS *int64                  `json:"blacklist_release_at_ms"`
	FailureCount         int                     `json:"failure_count"`
	FailureVersion       uint64                  `json:"failure_version"`
}

type modelRouteScheduleEntryResponse struct {
	EntryID         string `json:"entry_id"`
	ModelID         string `json:"model_id"`
	Alias           string `json:"alias"`
	Weight          int    `json:"weight"`
	EffectiveWeight int    `json:"effective_weight"`
	Priority        int    `json:"priority"`
	// ConcurrencyLimit is the entry's in-flight cap; 0 means unlimited.
	ConcurrencyLimit          int                              `json:"concurrency_limit"`
	EffectiveConcurrencyLimit int                              `json:"effective_concurrency_limit"`
	RecoveryState             state.RecoveryPhase              `json:"recovery_state"`
	RecoveryCycle             uint64                           `json:"recovery_cycle"`
	RecoveryOccupancy         int                              `json:"recovery_occupancy"`
	CircuitBreaker            scheduleBreakerView              `json:"circuit_breaker"`
	Reasoning                 scheduleReasoningView            `json:"reasoning"`
	Runtime                   scheduleEntryRuntimeView         `json:"runtime"`
	Enabled                   bool                             `json:"enabled"`
	Included                  bool                             `json:"included"`
	Routable                  bool                             `json:"routable"`
	ReasonCode                *scheduler.ReasonCode            `json:"reason_code"`
	ConfiguredShare           float64                          `json:"configured_share"`
	EffectiveShare            float64                          `json:"effective_share"`
	Credentials               []routeInspectCredentialResponse `json:"credentials"`
}

type modelRouteScheduleGroupResponse struct {
	GroupID      uint                              `json:"group_id"`
	GroupName    string                            `json:"group_name"`
	ChannelID    channel.ID                        `json:"channel_id"`
	Enabled      bool                              `json:"enabled"`
	RequestCount int64                             `json:"request_count"`
	SuccessRate  float64                           `json:"success_rate"`
	Entries      []modelRouteScheduleEntryResponse `json:"entries"`
}

type scheduleReasoningView struct {
	Configured *string                `json:"configured"`
	Effective  *string                `json:"effective"`
	Source     reasoning.EffortSource `json:"source"`
}

type modelRouteScheduleDetailResponse struct {
	ObservedAtMS     int64                             `json:"observed_at_ms"`
	SnapshotRevision uint64                            `json:"snapshot_revision"`
	ExternalModel    *string                           `json:"external_model"`
	Protocol         protocol.Protocol                 `json:"protocol"`
	Operation        execution.Operation               `json:"operation"`
	RouteRequirement execution.RouteRequirement        `json:"route_requirement"`
	AccessKey        *routeInspectAccessKeyResponse    `json:"access_key,omitempty"`
	Routable         bool                              `json:"routable"`
	ReasonCode       *scheduler.ReasonCode             `json:"reason_code"`
	Groups           []modelRouteScheduleGroupResponse `json:"groups"`
}

func scheduleRouteRequirement(
	clientProtocol protocol.Protocol,
	operation execution.Operation,
	defaultRequirement execution.RouteRequirement,
) execution.RouteRequirement {
	if clientProtocol == protocol.OpenAIResponses {
		switch operation {
		case execution.OperationResponsesRetrieve,
			execution.OperationResponsesDelete,
			execution.OperationResponsesCancel,
			execution.OperationResponsesInputItems,
			execution.OperationResponsesPassthrough:
			return execution.RouteRequirementNative
		}
	}
	return defaultRequirement
}

func preferScheduleContext(candidate protocol.Protocol, current protocol.Protocol) bool {
	order := map[protocol.Protocol]int{
		protocol.OpenAICompletions: 0,
		protocol.OpenAIResponses:   1,
		protocol.Anthropic:         2,
		protocol.Gemini:            3,
		protocol.OpenAIImages:      4,
		protocol.OpenAIEmbeddings:  5,
	}
	candidateRank, candidateKnown := order[candidate]
	currentRank, currentKnown := order[current]
	if candidateKnown != currentKnown {
		return candidateKnown
	}
	if candidateKnown && candidateRank != currentRank {
		return candidateRank < currentRank
	}
	return string(candidate) < string(current)
}

// GetModelRouteScheduleIndex aggregates the real route candidates of the
// current snapshot across groups by external model name (§5.1). Targets are
// deduplicated per (group, entry) so the operations of one protocol do not
// multiply the counts, and runtime badges come from the entry runtime only.
func (s *Service) GetModelRouteScheduleIndex() (modelRouteScheduleIndexResponse, error) {
	observation, err := s.captureRuntimeObservation()
	if err != nil {
		return modelRouteScheduleIndexResponse{}, err
	}
	runtimeByKey := scheduleRuntimeByKey(s.registry.EntryRuntimeSnapshot())
	// Test aliases select one provider/model for client requests; they are not dispatch-center contexts.
	testAliases := make(map[string]struct{})
	for _, group := range observation.snapshot.GroupCatalog {
		for _, model := range group.Models {
			if model.TestAlias != "" {
				testAliases[model.TestAlias] = struct{}{}
			}
		}
	}

	items := collectModelRouteScheduleIndexItems(observation, runtimeByKey, testAliases)
	return mapModelRouteScheduleIndex(items), nil
}

func validateModelRouteScheduleDetailRequest(request modelRouteScheduleDetailRequest) error {
	if !request.Protocol.DataPlaneEnabled() ||
		!validUsageModel(request.ExternalModel) {
		return app_errors.ErrValidation
	}
	if request.Operation != "" && !request.Operation.Valid() {
		return app_errors.ErrValidation
	}
	if _, err := dialect.InspectStandardRequest(request.Protocol, request.ExternalModel); err != nil {
		return app_errors.ErrValidation
	}
	return nil
}

// parseModelRouteScheduleDetailQuery reads the §5.2 detail query context:
// required protocol/external_model plus the optional access_key_id scope and
// the optional operation that defaults to the protocol's standard operation.
func parseModelRouteScheduleDetailQuery(c *gin.Context) (modelRouteScheduleDetailRequest, error) {
	request := modelRouteScheduleDetailRequest{
		Protocol:      protocol.Protocol(strings.TrimSpace(c.Query("protocol"))),
		ExternalModel: c.Query("external_model"),
		Operation:     execution.Operation(strings.TrimSpace(c.Query("operation"))),
	}
	if rawAccessKeyID := strings.TrimSpace(c.Query("access_key_id")); rawAccessKeyID != "" {
		parsed, err := parseCanonicalSafePlatformUint(rawAccessKeyID)
		if err != nil || parsed == 0 {
			return modelRouteScheduleDetailRequest{}, app_errors.ErrValidation
		}
		request.AccessKeyID = parsed
	}
	if err := validateModelRouteScheduleDetailRequest(request); err != nil {
		return modelRouteScheduleDetailRequest{}, err
	}
	return request, nil
}

// GetModelRouteScheduleDetail returns the real inspection candidates for one
// external model under a protocol/operation context (§5.2), each row carrying
// the entry identity, the §5.3 breaker triple and the entry runtime state.
// An optional access_key_id scopes the inspection through that key's filters;
// when omitted the dispatch center observes the unfiltered candidate table.
func (s *Service) RecoverModelRouteScheduleEntry(
	request modelRouteScheduleRecoverRequest,
) (modelRouteScheduleRecoverResponse, error) {
	entryID := strings.TrimSpace(request.EntryID)
	if request.GroupID == 0 || entryID == "" {
		return modelRouteScheduleRecoverResponse{}, app_errors.ErrValidation
	}
	if request.FailureVersion == nil {
		return modelRouteScheduleRecoverResponse{}, modelRouteScheduleRuntimeConflict
	}
	if !s.registry.RecoverEntryIfVersionMatch(
		request.GroupID, entryID, *request.FailureVersion,
	) {
		return modelRouteScheduleRecoverResponse{}, modelRouteScheduleRuntimeConflict
	}
	now := s.now().UTC()
	view, _ := s.registry.EntryRuntime(state.RouteEntryKey{
		GroupID: request.GroupID, EntryID: entryID,
	}, now)
	cooldownUntilMS, err := optionalSafeEpochMilliseconds(view.CooldownUntil)
	if err != nil {
		return modelRouteScheduleRecoverResponse{}, fmt.Errorf(
			"map model route schedule recovery cooldown: %w", err,
		)
	}
	blacklistReleaseAtMS, err := optionalSafeEpochMilliseconds(view.BlacklistReleaseAt)
	if err != nil {
		return modelRouteScheduleRecoverResponse{}, fmt.Errorf(
			"map model route schedule recovery blacklist_release_at_ms: %w", err,
		)
	}
	return modelRouteScheduleRecoverResponse{
		GroupID: request.GroupID,
		EntryID: entryID,
		Runtime: scheduleEntryRuntimeView{
			State:                view.RuntimeState(now),
			CooldownUntilMS:      cooldownUntilMS,
			BlacklistReleaseAtMS: blacklistReleaseAtMS,
			FailureCount:         view.FailureCount,
			FailureVersion:       view.FailureVersion,
		},
	}, nil
}
