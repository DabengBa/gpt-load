package control

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"gpt-load/internal/dialect"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/requestlog"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func (s *Service) GetModelRouteScheduleDetail(
	request modelRouteScheduleDetailRequest,
) (modelRouteScheduleDetailResponse, error) {
	if err := validateModelRouteScheduleDetailRequest(request); err != nil {
		return modelRouteScheduleDetailResponse{}, err
	}
	metadata, err := dialect.InspectStandardRequest(request.Protocol, request.ExternalModel)
	if err != nil || metadata.Model == nil {
		return modelRouteScheduleDetailResponse{}, app_errors.ErrValidation
	}
	observation, err := s.captureRuntimeObservation()
	if err != nil {
		return modelRouteScheduleDetailResponse{}, err
	}
	// Access-key scope is optional: the dispatch center sends none, so the
	// inspection runs against an unfiltered active key view.
	accessKey := state.AccessKeyView{Status: state.AccessKeyStatusActive}
	if request.AccessKeyID != 0 {
		scoped, exists := observation.snapshot.AccessKeysByID[request.AccessKeyID]
		if !exists {
			return modelRouteScheduleDetailResponse{}, app_errors.ErrResourceNotFound
		}
		accessKey = scoped
	}
	operation := metadata.Operation
	if request.Operation != "" {
		operation = request.Operation
	}
	routeRequirement := scheduleRouteRequirement(request.Protocol, operation, metadata.RouteRequirement)
	entryRuntime := s.registry.EntryRuntimeSnapshot()
	groupUsage, err := s.queryModelRouteScheduleGroupUsage(observation.observedAt)
	if err != nil {
		return modelRouteScheduleDetailResponse{}, err
	}
	explanation := scheduler.Inspection{
		ClientProtocol:   request.Protocol,
		Operation:        operation,
		RouteRequirement: routeRequirement,
		ExternalModel:    cloneRouteModel(metadata.Model),
		Reason:           scheduler.ReasonAccessKeyExpired,
		Groups:           []scheduler.GroupInspection{},
	}
	if accessKey.ExpiresAtMS == nil ||
		observation.observedAt.UnixMilli() < *accessKey.ExpiresAtMS {
		explanation, err = scheduler.InspectWithRecovery(
			observation.snapshot,
			observation.keys,
			entryRuntime,
			scheduler.RecoveryStatusesForSnapshot(s.manager, observation.snapshot, observation.observedAt),
			scheduler.Query{
				ClientProtocol:   request.Protocol,
				Operation:        operation,
				RouteRequirement: routeRequirement,
				ExternalModel:    cloneRouteModel(metadata.Model),
				AccessKey:        accessKey,
			},
			observation.observedAt,
		)
		if err != nil {
			if errors.Is(err, scheduler.ErrInconsistentSnapshot) {
				return modelRouteScheduleDetailResponse{}, fmt.Errorf(
					"inspect model route schedule: %w",
					app_errors.ErrInternalServer,
				)
			}
			return modelRouteScheduleDetailResponse{}, err
		}
	}
	return mapModelRouteScheduleDetail(
		observation, request, accessKey, explanation, entryRuntime, groupUsage,
	)
}

func mapModelRouteScheduleDetail(
	observation runtimeObservation,
	request modelRouteScheduleDetailRequest,
	accessKey state.AccessKeyView,
	explanation scheduler.Inspection,
	entryRuntime []state.EntryRuntimeView,
	groupUsage map[uint]requestlog.GroupUsage,
) (modelRouteScheduleDetailResponse, error) {
	observedAtMS, err := safeEpochMilliseconds(observation.observedAt)
	if err != nil {
		return modelRouteScheduleDetailResponse{}, fmt.Errorf(
			"map model route schedule observed_at_ms: %w", err,
		)
	}
	configurations := scheduleEntryConfigurations(observation.snapshot)
	runtimeByKey := scheduleRuntimeByKey(entryRuntime)
	result := modelRouteScheduleDetailResponse{
		ObservedAtMS:     observedAtMS,
		SnapshotRevision: observation.snapshot.Revision,
		ExternalModel:    cloneRouteModel(explanation.ExternalModel),
		Protocol:         request.Protocol,
		Operation:        explanation.Operation,
		RouteRequirement: explanation.RouteRequirement,
		Routable:         explanation.Routable,
		ReasonCode:       optionalReason(explanation.Reason),
		Groups:           []modelRouteScheduleGroupResponse{},
	}
	if request.AccessKeyID != 0 {
		result.AccessKey = &routeInspectAccessKeyResponse{
			ID: accessKey.ID, Name: accessKey.Name, Status: accessKey.Status,
		}
	}
	groupIndex := make(map[uint]int, len(explanation.Groups))
	for _, group := range explanation.Groups {
		if _, exists := groupIndex[group.GroupID]; exists {
			continue
		}
		catalog, exists := observation.snapshot.GroupCatalog[group.GroupID]
		if !exists {
			return modelRouteScheduleDetailResponse{}, fmt.Errorf(
				"map model route schedule group %d: %w",
				group.GroupID, app_errors.ErrInternalServer,
			)
		}
		usage := groupUsage[group.GroupID]
		successRate := float64(0)
		if usage.RequestCount > 0 {
			successRate = float64(usage.SuccessCount) / float64(usage.RequestCount)
		}
		result.Groups = append(result.Groups, modelRouteScheduleGroupResponse{
			GroupID: group.GroupID, GroupName: group.GroupName, ChannelID: group.ChannelID,
			Enabled: catalog.Enabled, RequestCount: usage.RequestCount, SuccessRate: successRate,
			Entries: []modelRouteScheduleEntryResponse{},
		})
		groupIndex[group.GroupID] = len(result.Groups) - 1
	}
	// Entries are appended below after the group metadata is initialized.
	configuredShares := configuredEntryShares(explanation.Groups)
	for index, group := range explanation.Groups {
		credentials, err := mapScheduleCredentials(group)
		if err != nil {
			return modelRouteScheduleDetailResponse{}, err
		}
		entryCooldownUntilMS, err := optionalSafeEpochMilliseconds(group.EntryCooldownUntil)
		if err != nil {
			return modelRouteScheduleDetailResponse{}, fmt.Errorf(
				"map model route schedule entry_cooldown_until_ms: %w", err,
			)
		}
		// Disabled groups have no GroupView in the snapshot, so their alias
		// and configured breaker are unavailable; model_id comes from the
		// inspection row which always carries the upstream model.
		configuration := configurations[group.GroupID][group.EntryID]
		upstreamModel := ""
		if group.UpstreamModelID != nil {
			upstreamModel = *group.UpstreamModelID
		}
		runtimeView, err := scheduleEntryRuntime(
			runtimeByKey, group, entryCooldownUntilMS, observation.observedAt,
		)
		if err != nil {
			return modelRouteScheduleDetailResponse{}, err
		}
		entry := modelRouteScheduleEntryResponse{
			EntryID:         group.EntryID,
			ModelID:         upstreamModel,
			Alias:           configuration.alias,
			Enabled:         configuration.enabled,
			Weight:          group.EntryWeight,
			EffectiveWeight: group.EffectiveWeight,
			Priority:        group.Priority,
			CircuitBreaker: scheduleBreakerViewFromConfiguration(
				configuration.circuitBreaker,
			),
			ConcurrencyLimit:          configuration.concurrencyLimit,
			EffectiveConcurrencyLimit: group.EffectiveConcurrencyLimit,
			RecoveryState:             group.RecoveryPhase,
			RecoveryCycle:             group.RecoveryStatus.Cycle,
			RecoveryOccupancy:         group.RecoveryStatus.CurrentOccupancy,
			Runtime:                   runtimeView,
			Included:                  group.Included,
			Routable:                  group.Routable,
			ReasonCode:                optionalReason(group.Reason),
			ConfiguredShare:           configuredShares[index],
			EffectiveShare:            group.EffectiveShare,
			Credentials:               credentials,
		}
		entry.Reasoning, err = scheduleReasoningProjection(configuration)
		if err != nil {
			return modelRouteScheduleDetailResponse{}, fmt.Errorf("map model route schedule reasoning: %w", app_errors.ErrInternalServer)
		}
		position := groupIndex[group.GroupID]
		result.Groups[position].Entries = append(result.Groups[position].Entries, entry)
	}
	return result, nil
}

func (s *Service) queryModelRouteScheduleGroupUsage(observedAt time.Time) (map[uint]requestlog.GroupUsage, error) {
	result := make(map[uint]requestlog.GroupUsage)
	reader, ok := s.requestLogs.(requestlog.GroupUsageReader)
	if !ok || reader == nil {
		return result, nil
	}
	toMS, err := safeEpochMilliseconds(observedAt)
	if err != nil {
		return nil, fmt.Errorf("query model route schedule group usage end: %w", err)
	}
	fromMS, err := safeEpochMilliseconds(observedAt.Add(-24 * time.Hour))
	if err != nil {
		return nil, fmt.Errorf("query model route schedule group usage start: %w", err)
	}
	usage, err := reader.QueryGroupUsage(context.Background(), requestlog.GroupUsageQuery{
		FromMS: fromMS,
		ToMS:   toMS,
	})
	if err != nil {
		return nil, fmt.Errorf("query model route schedule group usage: %w", err)
	}
	for groupID, value := range usage {
		if groupID == 0 || value.RequestCount < 0 || value.RequestCount > maxSafeInteger ||
			value.SuccessCount < 0 || value.SuccessCount > maxSafeInteger ||
			value.SuccessCount > value.RequestCount {
			return nil, fmt.Errorf("query model route schedule group usage: invalid aggregate")
		}
		result[groupID] = value
	}
	return result, nil
}

func mapScheduleCredentials(
	group scheduler.GroupInspection,
) ([]routeInspectCredentialResponse, error) {
	credentials := make([]routeInspectCredentialResponse, 0, len(group.Credentials))
	for _, credential := range group.Credentials {
		cooldownUntilMS, err := optionalSafeEpochMilliseconds(credential.CooldownUntil)
		if err != nil {
			return nil, fmt.Errorf("map model route schedule cooldown_until_ms: %w", err)
		}
		credentials = append(credentials, routeInspectCredentialResponse{
			CredentialID:    credential.CredentialID,
			Available:       credential.Available,
			ReasonCode:      optionalReason(credential.Reason),
			CooldownUntilMS: cooldownUntilMS,
		})
	}
	return credentials, nil
}

func scheduleRuntimeByKey(
	views []state.EntryRuntimeView,
) map[state.RouteEntryKey]state.EntryRuntimeView {
	result := make(map[state.RouteEntryKey]state.EntryRuntimeView, len(views))
	for _, view := range views {
		if view.Key.GroupID == 0 || view.Key.EntryID == "" {
			continue
		}
		result[view.Key] = view
	}
	return result
}

func scheduleEntryRuntime(
	runtimeByKey map[state.RouteEntryKey]state.EntryRuntimeView,
	group scheduler.GroupInspection,
	entryCooldownUntilMS *int64,
	observedAt time.Time,
) (scheduleEntryRuntimeView, error) {
	result := scheduleEntryRuntimeView{
		State:           state.EntryRuntimeAvailable,
		CooldownUntilMS: entryCooldownUntilMS,
	}
	view, exists := runtimeByKey[state.RouteEntryKey{
		GroupID: group.GroupID, EntryID: group.EntryID,
	}]
	if !exists {
		return result, nil
	}
	blacklistReleaseAtMS, err := optionalSafeEpochMilliseconds(view.BlacklistReleaseAt)
	if err != nil {
		return scheduleEntryRuntimeView{}, fmt.Errorf(
			"map model route schedule blacklist_release_at_ms: %w", err,
		)
	}
	result.FailureCount = view.FailureCount
	result.FailureVersion = view.FailureVersion
	result.BlacklistReleaseAtMS = blacklistReleaseAtMS
	result.State = view.RuntimeState(observedAt)
	return result, nil
}

type scheduleEntryConfiguration struct {
	alias            string
	enabled          bool
	circuitBreaker   *state.EntryCircuitBreaker
	reasoningEffort  string
	concurrencyLimit int
}

// scheduleEntryConfigurations indexes every snapshot catalog group's models by
// route entry identity (real entry_id or the derived identity of design §2.2-2)
// so detail rows surface persisted alias and breaker configuration even when a
// group is disabled and therefore absent from snapshot.Groups.
func scheduleEntryConfigurations(
	snapshot *state.ConfigSnapshot,
) map[uint]map[string]scheduleEntryConfiguration {
	result := make(map[uint]map[string]scheduleEntryConfiguration)
	if snapshot == nil {
		return result
	}
	for groupID, group := range snapshot.GroupCatalog {
		for _, model := range group.Models {
			upstream := strings.TrimSpace(model.ID)
			external := state.ExternalModelName(upstream, model.Alias)
			identity := model.EntryID
			if identity == "" {
				identity = "derived:" + external + "#" + upstream
			}
			if result[groupID] == nil {
				result[groupID] = make(map[string]scheduleEntryConfiguration)
			}
			result[groupID][identity] = scheduleEntryConfiguration{
				alias:            model.Alias,
				enabled:          model.Enabled == nil || *model.Enabled,
				circuitBreaker:   cloneEntryCircuitBreaker(model.CircuitBreaker),
				reasoningEffort:  model.ReasoningEffort,
				concurrencyLimit: model.ConcurrencyLimit,
			}
		}
	}
	return result
}

func optionalString(value string) *string {
	if value == "" {
		return nil
	}
	return new(value)
}

func scheduleReasoningProjection(configuration scheduleEntryConfiguration) (scheduleReasoningView, error) {
	effective, source, err := reasoning.ResolveEffort(configuration.reasoningEffort, "")
	if err != nil {
		return scheduleReasoningView{}, err
	}
	return scheduleReasoningView{
		Configured: optionalString(configuration.reasoningEffort),
		Effective:  optionalString(effective),
		Source:     source,
	}, nil
}

// scheduleBreakerViewFromConfiguration renders the §5.3 triple: no default
// threshold exists (unset means the entry never counts failures) while
// cooldown falls back to the judge's one-hour default.
func scheduleBreakerViewFromConfiguration(
	configured *state.EntryCircuitBreaker,
) scheduleBreakerView {
	defaultCooldown := scheduleDefaultModelCooldownSeconds
	view := scheduleBreakerView{
		Configured: scheduleBreakerParameterView{},
		Effective: scheduleBreakerParameterView{
			CooldownSeconds: &defaultCooldown,
		},
		Sources: scheduleBreakerSourcesView{
			BlacklistThreshold: scheduleBreakerSourceDefault,
			CooldownSeconds:    scheduleBreakerSourceDefault,
		},
	}
	if configured == nil {
		return view
	}
	if configured.BlacklistThreshold != nil {
		threshold := *configured.BlacklistThreshold
		view.Configured.BlacklistThreshold = &threshold
		view.Effective.BlacklistThreshold = &threshold
		view.Sources.BlacklistThreshold = scheduleBreakerSourceEntry
	}
	if configured.CooldownSeconds != nil {
		seconds := *configured.CooldownSeconds
		view.Configured.CooldownSeconds = &seconds
		view.Effective.CooldownSeconds = &seconds
		view.Sources.CooldownSeconds = scheduleBreakerSourceEntry
	}
	return view
}

type modelRouteScheduleRecoverRequest struct {
	GroupID        uint    `json:"group_id"`
	EntryID        string  `json:"entry_id"`
	FailureVersion *uint64 `json:"failure_version"`
}

type modelRouteScheduleRecoverResponse struct {
	GroupID uint                     `json:"group_id"`
	EntryID string                   `json:"entry_id"`
	Runtime scheduleEntryRuntimeView `json:"runtime"`
}

// RecoverModelRouteScheduleEntry clears the in-memory failure runtime (count,
// blacklist, cooldown) of one (group_id, entry_id) route entry (§5.6).
// Credential runtime state is not touched.
