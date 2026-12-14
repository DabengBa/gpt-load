package control

import (
	"context"
	cryptorand "crypto/rand"
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/sirupsen/logrus"
	"gorm.io/gorm"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/platform/epochms"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	stateloader "gpt-load/internal/state/loader"
	"gpt-load/internal/storage/models"
)

type ProbeOutcome string

const (
	ProbeOutcomePassed       ProbeOutcome = "passed"
	ProbeOutcomeFailed       ProbeOutcome = "failed"
	ProbeOutcomeInconclusive ProbeOutcome = "inconclusive"
)

// ProbeReason is the shared probe reason vocabulary. Execution outcomes come from
// classifyCredentialProbeEvidence; the two target-level reasons are only produced
// by the model probe, which resolves (group, model) before it can execute.
type ProbeReason string

const (
	ProbeReasonInvalidCredential    ProbeReason = "invalid_credential"
	ProbeReasonInsufficientBalance  ProbeReason = "insufficient_balance"
	ProbeReasonModelUnavailable     ProbeReason = "model_unavailable"
	ProbeReasonRateLimited          ProbeReason = "rate_limited"
	ProbeReasonTimeout              ProbeReason = "timeout"
	ProbeReasonUpstreamError        ProbeReason = "upstream_error"
	ProbeReasonIncompatible         ProbeReason = "probe_incompatible"
	ProbeReasonNoAnswer             ProbeReason = "no_answer"
	ProbeReasonInvalidResponse      ProbeReason = "invalid_response"
	ProbeReasonUnknown              ProbeReason = "unknown"
	ProbeReasonSuspectedBaseURLPath ProbeReason = "suspected_base_url_path"

	ProbeReasonTargetUnavailable       ProbeReason = "target_unavailable"
	ProbeReasonNoSchedulableCredential ProbeReason = "no_schedulable_credential"
)

type CredentialProbeResponse struct {
	Outcome    ProbeOutcome      `json:"outcome"`
	Model      string            `json:"model"`
	Protocol   protocol.Protocol `json:"protocol"`
	LatencyMS  int64             `json:"latency_ms"`
	Reason     *ProbeReason      `json:"reason"`
	Recovered  bool              `json:"recovered"`
	LogID      *string           `json:"log_id"`
	TestedAtMS int64             `json:"tested_at_ms"`
}

type credentialProbeFailure struct {
	stage string
	cause error
}

func (failure *credentialProbeFailure) Error() string {
	return "credential probe preparation failed at " + failure.stage
}

func (failure *credentialProbeFailure) Unwrap() error {
	return failure.cause
}

func newCredentialProbeFailure(stage string, cause error) error {
	return &credentialProbeFailure{stage: stage, cause: cause}
}

type credentialProbeCredential struct {
	ref           state.CredentialRef
	cooldownUntil time.Time
}

// credentialProbeExecution is one completed probe. A manual target resolves
// exactly one protocol and therefore produces at most one upstream attempt.
type credentialProbeExecution struct {
	requestID string
	result    execution.AttemptResult
	latency   time.Duration
	protocol  protocol.Protocol
	attempts  []credentialProbeAttempt
}

type credentialProbeAttempt struct {
	sequence    uint32
	routeMode   channel.RouteMode
	completedAt time.Time
	duration    time.Duration
	result      execution.AttemptResult
}

type credentialProbeExecutor struct {
	decryptor      credentialDecryptor
	channels       *channel.Registry
	executor       execution.Executor
	captureFactory ProbeCaptureFactory
	now            func() time.Time
}

func newCredentialProbeExecutor(
	decryptor credentialDecryptor,
	channels *channel.Registry,
	executor execution.Executor,
	captureFactory ProbeCaptureFactory,
) *credentialProbeExecutor {
	return &credentialProbeExecutor{
		decryptor:      decryptor,
		channels:       channels,
		executor:       executor,
		captureFactory: captureFactory,
		now:            time.Now,
	}
}

func (probe *credentialProbeExecutor) Probe(
	ctx context.Context,
	group state.GroupView,
	target groupValidationTarget,
	ref state.CredentialRef,
) (credentialProbeExecution, error) {
	if probe == nil || probe.executor == nil || probe.channels == nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"missing_executor",
			app_errors.ErrInternalServer,
		)
	}
	if probe.decryptor == nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"decrypt",
			app_errors.ErrInternalServer,
		)
	}
	if err := ctx.Err(); err != nil {
		return credentialProbeExecution{}, err
	}
	plaintext, err := probe.decryptor.Decrypt(ref.EncryptedValue)
	if err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"decrypt",
			app_errors.ErrInternalServer,
		)
	}
	credential, err := normalizeStoredCredential(probe.channels, group.ChannelID, plaintext)
	if err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"credential",
			app_errors.ErrInternalServer,
		)
	}
	apiKey, _ := credential.Value("api_key")
	proxy, proxyFingerprint, err := probeAttemptProxy(group.Proxy)
	if err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"proxy",
			app_errors.ErrInternalServer,
		)
	}
	requestID, err := newOperationID(cryptorand.Reader)
	if err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"request_identity",
			app_errors.ErrInternalServer,
		)
	}
	version := ref.Version
	if version == 0 {
		version = 1
	}
	generation := ref.IdentityGeneration
	if generation == 0 {
		generation = 1
	}
	attempts := make([]credentialProbeAttempt, 0, 1)
	startedAt := probe.now()
	probeProtocol := target.protocol
	routeMode := target.routeMode
	attemptID, err := newOperationID(cryptorand.Reader)
	if err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"attempt_identity",
			app_errors.ErrInternalServer,
		)
	}
	spec := execution.NewAttemptSpec(execution.AttemptSpec{
		RequestID: requestID, AttemptID: attemptID, Sequence: 1,
		ChannelID: string(group.ChannelID),
		RouteMode: execution.RouteMode(target.routeMode), ClientProtocol: probeProtocol,
		Operation: execution.OperationProbe, ClientModel: target.model, UpstreamModel: target.model,
		Header:            applyControlHeaderRules(group.HeaderRules, apiKey),
		ConfiguredHeaders: group.HeaderRules.ConfiguredNames(),
		TargetConfig:      group.ResolvedTarget.TargetConfig,
		Timeouts:          executionTimeouts(group.Timeouts),
		Credential: execution.NewCredentialSnapshot(
			ref.ID,
			version,
			generation,
			credential.CanonicalJSON(),
		),
		ProbeMaxOutputTokens:      target.maxOutputTokens,
		ProbePreparedBody:         target.preparedBody,
		ConfiguredParameters:      target.configuredParameters,
		ReasoningEffortOverridden: target.reasoningEffortOverridden,
		Proxy:                     proxy, ProxyFingerprint: proxyFingerprint,
	})
	if err := spec.Validate(); err != nil {
		return credentialProbeExecution{}, newCredentialProbeFailure(
			"request",
			app_errors.ErrValidation,
		)
	}
	attemptStartedAt := probe.now()
	executionContext, finishCapture := probe.startCapture(ctx, spec, group.HeaderRules)
	result := probe.executor.Execute(executionContext, spec)
	finishCapture(result)
	if err := ctx.Err(); err != nil {
		return credentialProbeExecution{}, err
	}
	completedAt := probe.now().UTC()
	attempts = append(attempts, credentialProbeAttempt{
		sequence:    spec.Sequence,
		routeMode:   routeMode,
		completedAt: completedAt,
		duration:    max(completedAt.Sub(attemptStartedAt), 0),
		result:      result,
	})
	return credentialProbeExecution{
		requestID: requestID,
		result:    result,
		latency:   max(probe.now().Sub(startedAt), 0),
		protocol:  probeProtocol,
		attempts:  attempts,
	}, nil
}

func probeAttemptProxy(groupProxy outboundproxy.Effective) (outboundproxy.Effective, string, error) {
	effective, err := outboundproxy.NormalizeEffective(groupProxy)
	if err != nil {
		return outboundproxy.Effective{}, "", err
	}
	return effective, "", nil
}

func credentialProbePassed(result execution.AttemptResult) bool {
	return result.Validate() == nil && result.Error == nil &&
		result.StatusCode >= http.StatusOK &&
		result.StatusCode < http.StatusMultipleChoices &&
		result.ProbeAnswerPresent && !result.ProbeResponseInvalid
}

// credentialProbeEvidence is one probe judgement: the reported outcome and reason
// plus the health decision behind them. The response needs outcome/reason and the
// durable log needs the decision (category/origin/scope), so both read a single
// judgement instead of judging twice and drifting apart.
type credentialProbeEvidence struct {
	outcome  ProbeOutcome
	reason   *ProbeReason
	decision health.Decision
}

func classifyCredentialProbeResult(result execution.AttemptResult) (
	ProbeOutcome,
	*ProbeReason,
) {
	evidence := classifyCredentialProbeEvidence(result)
	return evidence.outcome, evidence.reason
}

func classifyCredentialProbeEvidence(result execution.AttemptResult) credentialProbeEvidence {
	if result.Validate() != nil {
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonUnknown, health.Decision{})
	}
	if credentialProbePassed(result) {
		return credentialProbeEvidence{outcome: ProbeOutcomePassed}
	}
	if result.Error == nil {
		return classifyCredentialProbeHTTPResult(result)
	}
	return classifyCredentialProbeExecutionFailure(result)
}

func classifyCredentialProbeHTTPResult(result execution.AttemptResult) credentialProbeEvidence {
	if result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices {
		if result.ProbeResponseInvalid {
			// The upstream answered 2xx but the body cannot be parsed as the
			// selected protocol's shape. That is response corruption, not
			// merely a missing answer.
			return credentialProbeEvidenceWith(
				ProbeOutcomeFailed,
				ProbeReasonInvalidResponse,
				health.Decision{},
			)
		}
		// The upstream accepted the probe but produced no usable text. This is
		// a definitive negative observation, not an execution failure.
		return credentialProbeEvidenceWith(
			ProbeOutcomeFailed,
			ProbeReasonNoAnswer,
			health.Decision{},
		)
	}
	return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonUnknown, health.Decision{})
}

func classifyCredentialProbeExecutionFailure(result execution.AttemptResult) credentialProbeEvidence {
	decision := health.JudgeExecution(health.ExecutionAttempt{
		DispatchState: result.DispatchState,
		StatusCode:    result.StatusCode,
		Header:        result.Header,
		Evidence:      result.Error,
		Now:           time.Now(),
	}, health.DecisionContext{Operation: execution.OperationProbe})
	if credentialProbeLooksLikeRouteNotFound(result) &&
		decision.Category == health.FailureCategoryClientError {
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonSuspectedBaseURLPath, decision)
	}
	if evidence, ok := classifyCredentialProbeDecision(decision); ok {
		return evidence
	}
	return classifyCredentialProbeErrorKind(result, decision)
}

func classifyCredentialProbeDecision(decision health.Decision) (credentialProbeEvidence, bool) {
	switch decision.Category {
	case health.FailureCategoryInvalidKey:
		return credentialProbeEvidenceWith(ProbeOutcomeFailed, ProbeReasonInvalidCredential, decision), true
	case health.FailureCategoryBilling:
		return credentialProbeEvidenceWith(ProbeOutcomeFailed, ProbeReasonInsufficientBalance, decision), true
	case health.FailureCategoryModelUnavailable:
		return credentialProbeEvidenceWith(ProbeOutcomeFailed, ProbeReasonModelUnavailable, decision), true
	case health.FailureCategoryRateLimited:
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonRateLimited, decision), true
	}
	return credentialProbeEvidence{}, false
}

func classifyCredentialProbeErrorKind(
	result execution.AttemptResult,
	decision health.Decision,
) credentialProbeEvidence {
	switch {
	case result.Error.Kind == execution.ErrorKindTimeout:
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonTimeout, decision)
	case result.Error.Kind == execution.ErrorKindConversionUnsupported ||
		result.Error.Kind == execution.ErrorKindInvalidRequest:
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonIncompatible, decision)
	case decision.Category == health.FailureCategoryUpstreamHostError ||
		result.Error.Kind == execution.ErrorKindTransport ||
		result.Error.Kind == execution.ErrorKindHTTP ||
		result.Error.Kind == execution.ErrorKindProvider:
		return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonUpstreamError, decision)
	}
	return credentialProbeEvidenceWith(ProbeOutcomeInconclusive, ProbeReasonUnknown, decision)
}

func credentialProbeEvidenceWith(
	outcome ProbeOutcome,
	reason ProbeReason,
	decision health.Decision,
) credentialProbeEvidence {
	value := reason
	return credentialProbeEvidence{outcome: outcome, reason: &value, decision: decision}
}

// credentialProbeLooksLikeRouteNotFound is deliberately narrow: it only fires
// for an HTTP 404 whose failure hint is empty (no model/auth/rate marker) and
// with explicit route evidence. A normal JSON provider error stays on the
// original path. The response body is only inspected as bounded textual
// evidence; no secret-bearing text is copied into the reason.
func credentialProbeLooksLikeRouteNotFound(
	result execution.AttemptResult,
) bool {
	if result.StatusCode != http.StatusNotFound ||
		result.Error == nil ||
		result.Error.Kind != execution.ErrorKindHTTP ||
		result.Error.Hint != "" {
		return false
	}
	return result.Error.ProbeDuplicateVersionPath || result.Error.ProbeRawNonJSON404
}

func (s *Service) TestGroupCredential(
	ctx context.Context,
	groupID uint,
	credentialID uint,
) (CredentialProbeResponse, error) {
	if groupID == 0 || credentialID == 0 {
		return CredentialProbeResponse{}, app_errors.ErrBadRequest
	}
	group, target, credential, err := s.captureCredentialProbe(ctx, groupID, credentialID)
	if err != nil {
		return CredentialProbeResponse{}, err
	}
	probe := newCredentialProbeExecutor(s.encryption, s.channelRegistry, s.executor, s.probeCaptures)
	executed, err := probe.Probe(ctx, group, target, credential.ref)
	if err != nil {
		return CredentialProbeResponse{}, err
	}
	evidence := classifyCredentialProbeEvidence(executed.result)
	completedAt := s.now().UTC()
	testedAt, err := epochms.FromTime(completedAt)
	if err != nil {
		return CredentialProbeResponse{}, fmt.Errorf(
			"encode credential probe time: %w",
			app_errors.ErrInternalServer,
		)
	}
	response := CredentialProbeResponse{
		Outcome: evidence.outcome, Model: target.model, Protocol: executed.protocol,
		LatencyMS:  max(executed.latency.Milliseconds(), 0),
		Reason:     evidence.reason,
		TestedAtMS: testedAt,
	}
	if evidence.outcome == ProbeOutcomePassed {
		response.Recovered = s.recoverTestedCredential(credential, target.model, target.signature)
	}
	response.LogID = s.emitProbeRequestLog(probeLogObservation{
		group:       group,
		model:       target.model,
		credential:  credential.ref,
		executed:    executed,
		evidence:    evidence,
		completedAt: completedAt,
	})
	logCredentialProbe(credential.ref, response)
	return response, nil
}

func (s *Service) captureCredentialProbe(
	ctx context.Context,
	groupID uint,
	credentialID uint,
) (state.GroupView, groupValidationTarget, credentialProbeCredential, error) {
	if s == nil || s.db == nil || s.manager == nil || s.registry == nil {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, app_errors.ErrInternalServer
	}
	s.writeMu.RLock()
	defer s.writeMu.RUnlock()
	groupRow, err := loadGroupRow(s.db.WithContext(ctx), groupID)
	if err != nil {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, err
	}

	var credentialRow models.Credential
	if err := s.db.WithContext(ctx).
		Where("id = ? AND group_id = ?", credentialID, groupID).
		Take(&credentialRow).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, credentialNotFoundError()
		}
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, app_errors.ParseDBError(err)
	}
	view, exists := findRuntimeCredential(s.registry.Snapshot(), credentialID)
	if err := validateCredentialRuntimeRow(groupRow, credentialRow, view, exists); err != nil {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, err
	}
	entries, err := s.registry.SnapshotGroupCredentialEntriesExact(groupID, []uint{credentialID})
	if err != nil || len(entries) != 1 {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, dbRegistryMismatch(
			mismatchMissingRegistry,
			groupID,
			credentialID,
		)
	}
	entry := entries[0]
	if entry.Fingerprint != credentialRow.Fingerprint ||
		entry.EncryptedValue != credentialRow.Data {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, dbRegistryMismatch(
			mismatchIdentity,
			groupID,
			credentialID,
		)
	}
	snapshot := s.manager.Current()
	if snapshot == nil {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, app_errors.ErrInternalServer
	}
	group, exists := snapshot.Groups[groupID]
	if !exists && !groupRow.Enabled {
		group, err = s.compileDisabledGroupProbe(ctx, groupRow)
		if err != nil {
			return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, err
		}
		exists = true
	}
	if !exists {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, dbRegistryMismatch(
			mismatchMissingRegistry,
			groupID,
			credentialID,
		)
	}
	target, valid := buildGroupProbeTarget(group, "", "")
	if !valid {
		return state.GroupView{}, groupValidationTarget{}, credentialProbeCredential{}, app_errors.ErrValidation
	}
	return group, target, credentialProbeCredentialFromEntry(entry), nil
}

func credentialProbeRef(entry state.CredentialEntry) state.CredentialRef {
	return state.CredentialRef{
		ID: entry.ID, GroupID: entry.GroupID,
		Version: entry.Version, IdentityGeneration: entry.IdentityGeneration,
		Fingerprint: entry.Fingerprint, EncryptedValue: entry.EncryptedValue,
		FailureGeneration: entry.FailureGeneration,
	}
}

func credentialProbeCredentialFromEntry(entry state.CredentialEntry) credentialProbeCredential {
	return credentialProbeCredential{
		ref:           credentialProbeRef(entry),
		cooldownUntil: entry.CooldownUntil,
	}
}

func (s *Service) recoverTestedCredential(
	tested credentialProbeCredential,
	model string,
	testedSignature groupValidationSignature,
) bool {
	if s == nil || s.manager == nil || s.registry == nil {
		return false
	}
	recovered := false
	s.manager.WithCurrentSnapshot(func(snapshot *state.ConfigSnapshot) bool {
		if snapshot == nil {
			return false
		}
		group, exists := snapshot.LookupGroup(tested.ref.GroupID)
		if !exists || !groupHasModel(group, model) {
			return false
		}
		currentTarget, valid := buildGroupProbeTarget(group, model, "")
		if !valid || currentTarget.signature != testedSignature {
			return false
		}
		restore := func() {
			entries, err := s.registry.SnapshotGroupCredentialEntriesExact(
				tested.ref.GroupID, []uint{tested.ref.ID},
			)
			if err != nil || len(entries) != 1 {
				return
			}
			current := credentialProbeCredentialFromEntry(entries[0])
			if !entries[0].Blacklisted || current.ref != tested.ref ||
				!current.cooldownUntil.Equal(tested.cooldownUntil) {
				return
			}
			recovered = s.registry.RestoreRuntimeStateIfMatch(
				tested.ref, tested.cooldownUntil,
			)
			if recovered && s.stats != nil {
				s.stats.ClearProblemState(tested.ref.ID)
			}
		}
		if s.mutations != nil {
			s.mutations.Do(tested.ref.ID, restore)
		} else {
			restore()
		}
		return recovered
	})
	return recovered
}

// compileDisabledGroupProbe 为禁用手动测试的分组编译局部快照视图。
// 禁用分组不进入数据面快照；此处只为手动测活编译局部视图，不发布或启用分组。
func (s *Service) compileDisabledGroupProbe(ctx context.Context, row models.Group) (state.GroupView, error) {
	group, err := mapGroupRowToState(row)
	if err != nil {
		return state.GroupView{}, err
	}
	group.Enabled = true
	group.Proxy, err = decryptProxyOverride(s.encryption, row.ProxyConfig)
	if err != nil {
		return state.GroupView{}, err
	}
	settings, globalProxy, err := stateloader.LoadSystemSettingsAndProxy(ctx, s.db, s.encryption)
	if err != nil {
		return state.GroupView{}, err
	}
	snapshot, err := state.Compile(state.CompileInput{
		SystemSettings: settings, GlobalProxy: globalProxy, EnvironmentProxy: s.environmentProxy,
		ChannelRegistry: s.channelRegistry, Groups: []state.GroupConfig{group},
	})
	if err != nil {
		return state.GroupView{}, err
	}
	view, exists := snapshot.Groups[row.ID]
	if !exists {
		return state.GroupView{}, app_errors.ErrInternalServer
	}
	return view, nil
}

func logCredentialProbe(ref state.CredentialRef, response CredentialProbeResponse) {
	reason := ""
	if response.Reason != nil {
		reason = string(*response.Reason)
	}
	utils.LogPlaneBestEffort(
		logrus.StandardLogger(),
		logrus.InfoLevel,
		utils.LogPlaneControl,
		logrus.Fields{
			"event":         "credential_probe_completed",
			"credential_id": ref.ID,
			"group_id":      ref.GroupID,
			"outcome":       response.Outcome,
			"reason":        reason,
			"model":         response.Model,
			"protocol":      response.Protocol,
			"latency_ms":    response.LatencyMS,
		},
		"Credential probe completed",
	)
}
