package gateway

import (
	"errors"
	"fmt"
	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
	"gpt-load/internal/accessquota"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/metrics"
	"gpt-load/internal/platform/contentcoding"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

func (handler *Handler) applyDecisionEffect(
	credentialID uint,
	decision health.Decision,
	statusCode int,
	attemptNow time.Time,
) {
	defaults := state.DefaultRuntimeSettings()
	handler.applyDecisionEffectWithBlacklistPolicy(
		credentialID,
		0,
		decision,
		statusCode,
		attemptNow,
		defaults.BlacklistThreshold,
		handler.blacklistReleaseDeadline(attemptNow),
	)
}

func (handler *Handler) applyGroupDecisionEffect(
	group state.GroupView,
	credentialID uint,
	credentialVersion uint64,
	decision health.Decision,
	statusCode int,
	attemptNow time.Time,
) {
	handler.applyGroupDecisionEffectForEntry(
		group,
		credentialID,
		credentialVersion,
		"",
		decision,
		statusCode,
		attemptNow,
	)
}

func (handler *Handler) applyGroupDecisionEffectForEntry(
	group state.GroupView,
	credentialID uint,
	credentialVersion uint64,
	entryID string,
	decision health.Decision,
	statusCode int,
	attemptNow time.Time,
) {
	entryID = strings.TrimSpace(entryID)
	releaseAt := handler.blacklistReleaseDeadline(attemptNow)
	if decision.Scope == execution.ErrorScopeModel && entryID != "" {
		if registry, ok := handler.registry.(entryRuntimeRegistry); ok {
			mutate := func() {
				handler.resetBillingStreakForResult(credentialID, decision)
				if !isModelEntryFailure(decision) {
					// Compatibility C1: model-scoped decisions outside the
					// counted failure families (safety.replay_unknown and any
					// other uncounted rule) keep the legacy Effect-driven
					// behavior byte for byte.
					applyLegacyModelScopeEntryEffect(registry, group, entryID, decision, releaseAt)
					return
				}
				applyModelEntryBreakerEffect(registry, group, entryID, decision, attemptNow, releaseAt)
			}
			if handler.mutations == nil {
				mutate()
			} else {
				handler.mutations.Do(credentialID, mutate)
			}
			return
		}
	}
	handler.resetBillingStreakForResult(credentialID, decision)
	handler.applyDecisionEffectWithBlacklistPolicy(
		credentialID,
		credentialVersion,
		decision,
		statusCode,
		attemptNow,
		group.BlacklistThreshold,
		releaseAt,
	)
}

// blacklistReleaseDeadline computes the local-only blacklist release deadline
// for one failure event from the current published system setting, falling back
// to the shipped default when no snapshot is available.
func (handler *Handler) blacklistReleaseDeadline(attemptNow time.Time) time.Time {
	return attemptNow.Add(handler.blacklistReleaseDuration())
}

// blacklistReleaseDuration reads the published system 熔断释放 window.
func (handler *Handler) blacklistReleaseDuration() time.Duration {
	seconds := state.DefaultRuntimeSettings().BlacklistReleaseSeconds
	if handler != nil && handler.manager != nil {
		if snapshot := handler.manager.Current(); snapshot != nil &&
			snapshot.Settings.BlacklistReleaseSeconds > 0 {
			seconds = snapshot.Settings.BlacklistReleaseSeconds
		}
	}
	return time.Duration(seconds) * time.Second
}

// isModelEntryFailure implements design §4.1: a model-level failure is defined
// by the decision features alone, independent of Effect. Every upstream-model
// failure family of the judge qualifies (model.unavailable,
// images.model_unavailable, embeddings.model_unavailable,
// candidate.unavailable); only safety.replay_unknown is excluded because the
// replay safety of the attempt is unknown.
func isModelEntryFailure(decision health.Decision) bool {
	return decision.Category == health.FailureCategoryModelUnavailable &&
		decision.Scope == execution.ErrorScopeModel &&
		decision.RuleID != "safety.replay_unknown"
}

// applyModelEntryBreakerEffect counts model-level failures and applies the
// per-entry circuit breaker configuration. Without an explicit per-entry
// threshold the failure is not counted at all (design §3.2: the group-level
// BlacklistThreshold is deliberately not inherited); without an explicit
// cooldown the decision's own cooldown applies.
func applyModelEntryBreakerEffect(
	registry entryRuntimeRegistry,
	group state.GroupView,
	entryID string,
	decision health.Decision,
	attemptNow time.Time,
	releaseAt time.Time,
) {
	breaker := group.ModelBreakerByEntry[group.ID][entryID]
	if breaker != nil && breaker.BlacklistThreshold != nil {
		if atomicRegistry, ok := registry.(*state.CredentialRegistry); ok {
			atomicRegistry.RecordEntryFailureWithBlacklist(
				group.ID, entryID, *breaker.BlacklistThreshold, releaseAt,
			)
		} else if count, exists := registry.IncrEntryFailureForEntry(group.ID, entryID); exists &&
			count >= *breaker.BlacklistThreshold {
			if _, changed := registry.SetEntryBlacklistedForEntry(group.ID, entryID); changed {
				registry.SetEntryBlacklistReleaseAt(group.ID, entryID, releaseAt)
			}
		}
	}
	if breaker != nil && breaker.CooldownSeconds != nil {
		if *breaker.CooldownSeconds > 0 {
			registry.SetEntryCooldownForEntry(
				group.ID,
				entryID,
				attemptNow.Add(time.Duration(*breaker.CooldownSeconds)*time.Second),
			)
		}
		// cooldown_seconds == 0 counts the failure without any cooldown;
		// no SetEntryCooldown call so no stale deadline can surface in
		// route inspection.
		return
	}
	if decision.Effect == health.EffectCooldownCredential && !decision.CooldownUntil.IsZero() {
		registry.SetEntryCooldownForEntry(group.ID, entryID, decision.CooldownUntil)
	}
}

// applyLegacyModelScopeEntryEffect preserves the pre-entry-breaker behavior
// for model-scoped decisions that are not counted as model-level failures.
func applyLegacyModelScopeEntryEffect(
	registry entryRuntimeRegistry,
	group state.GroupView,
	entryID string,
	decision health.Decision,
	releaseAt time.Time,
) {
	if decision.Effect == health.EffectCooldownCredential && !decision.CooldownUntil.IsZero() {
		registry.SetEntryCooldownForEntry(group.ID, entryID, decision.CooldownUntil)
	}
	if decision.Effect != health.EffectRecordCredentialFailure {
		return
	}
	if atomicRegistry, ok := registry.(*state.CredentialRegistry); ok {
		atomicRegistry.RecordEntryFailureWithBlacklist(
			group.ID, entryID, group.BlacklistThreshold, releaseAt,
		)
		return
	}
	count, exists := registry.IncrEntryFailureForEntry(group.ID, entryID)
	if !exists {
		return
	}
	if group.BlacklistThreshold > 0 && count >= group.BlacklistThreshold {
		if _, changed := registry.SetEntryBlacklistedForEntry(group.ID, entryID); changed {
			registry.SetEntryBlacklistReleaseAt(group.ID, entryID, releaseAt)
		}
	}
}

func refreshCooldownCredentialVersion(result UpstreamResult, credentialVersion uint64) uint64 {
	if result.DispatchState == execution.DispatchNotSent && result.ExecutionError != nil &&
		result.ExecutionError.Hint == execution.FailureHintRefreshUnavailable {
		return credentialVersion
	}
	return 0
}

func (handler *Handler) applyDecisionEffectWithBlacklistPolicy(
	credentialID uint,
	credentialVersion uint64,
	decision health.Decision,
	statusCode int,
	attemptNow time.Time,
	blacklistThreshold int,
	releaseAt time.Time,
) {
	switch decision.Effect {
	case health.EffectCooldownCredential:
		mutate := func() {
			until := decision.CooldownUntil
			exists, changed := false, false
			if decision.Category == health.FailureCategoryBilling {
				// 余额不足要连续两次才冷却：计数与冷却在 registry 的同一次加锁内
				// 完成，并按产出决策的凭据版本校验；未达阈值时本次只换候选。
				_, changed, exists = handler.registry.RecordBillingFailure(
					credentialID,
					credentialVersion,
					billingStreakThreshold,
					until,
				)
				if !exists || !changed {
					return
				}
			} else if credentialVersion == 0 {
				exists, changed = handler.registry.SetCooldownWithChange(credentialID, until)
			} else {
				exists, changed = handler.registry.SetCooldownWithChangeIfVersion(
					credentialID,
					credentialVersion,
					until,
				)
			}
			if !exists {
				return
			}
			handler.stats.RecordProblem(credentialID, decision.Category, statusCode, attemptNow)
			if changed {
				handler.logCredentialCooldown(credentialID, decision.Category, statusCode)
			}
		}
		if handler.mutations == nil {
			mutate()
		} else {
			handler.mutations.Do(credentialID, mutate)
		}
	case health.EffectRecordCredentialFailure:
		handler.mutations.Do(credentialID, func() {
			count := 0
			ok := false
			becameBlacklisted := false
			if atomicRegistry, atomic := handler.registry.(*state.CredentialRegistry); atomic {
				count, ok, becameBlacklisted = atomicRegistry.RecordFailureWithBlacklist(
					credentialID, blacklistThreshold, releaseAt,
				)
			} else {
				count, ok = handler.registry.IncrFailure(credentialID)
				if ok && blacklistThreshold > 0 && count >= blacklistThreshold {
					var exists bool
					exists, becameBlacklisted = handler.registry.SetBlacklistedWithChange(credentialID)
					if exists && becameBlacklisted {
						if releaser, releaserOK := handler.registry.(blacklistReleaseRegistry); releaserOK {
							releaser.SetBlacklistReleaseAt(credentialID, releaseAt)
						}
					}
				}
			}
			if !ok {
				return
			}
			handler.stats.RecordFailure(credentialID, decision.Category, statusCode, attemptNow)
			if becameBlacklisted {
				handler.logCredentialBlacklisted(credentialID, count, decision.Category, statusCode)
			}
		})
	}
}

func (handler *Handler) recordCredentialSuccess(credentialID uint, at time.Time) {
	handler.mutations.Do(credentialID, func() {
		handler.registry.ResetBillingStreak(credentialID)
		if handler.registry.ClearFailure(credentialID) {
			handler.stats.RecordSuccess(credentialID, at)
		}
	})
}

// resetBillingStreakForResult is the single outcome entry point for the
// consecutive-billing run: any decision that is not an insufficient-balance
// cooldown breaks the streak, whatever its effect or scope. Billing cooldowns
// advance the streak themselves inside applyDecisionEffectWithBlacklistPolicy.
// Successes reset it in recordCredentialSuccess.
func (handler *Handler) resetBillingStreakForResult(credentialID uint, decision health.Decision) {
	if decision.Category == health.FailureCategoryBilling {
		return
	}
	handler.registry.ResetBillingStreak(credentialID)
}

// recordEntrySuccess mirrors the credential success path for route entries
// (design §4.2): a confirmed success clears the entry failure counter while
// leaving cooldown and blacklist untouched.
func (handler *Handler) recordEntrySuccess(groupID uint, entryID string, credentialID uint) {
	entryID = strings.TrimSpace(entryID)
	if groupID == 0 || entryID == "" {
		return
	}
	registry, ok := handler.registry.(entryRuntimeRegistry)
	if !ok {
		return
	}
	clear := func() {
		registry.ClearEntryFailureForEntry(groupID, entryID)
	}
	if handler.mutations == nil {
		clear()
	} else {
		handler.mutations.Do(credentialID, clear)
	}
}

// retryAttemptLimit converts the system retry_count into the total forward
// attempt budget of one request. retry_count is that budget itself: 0 and 1 both
// stop after the first attempt, 2 allows one candidate switch. The budget never
// decides whether a candidate switch is legal; replay safety owns that.
func retryAttemptLimit(retryCount int) int {
	if retryCount <= 1 {
		return 1
	}
	return retryCount
}

// completeAdmissionRejection maps an admission rejection onto the wire. The
// reason catalog in reason.go is the frozen HTTP contract; this mapping only
// applies the headers each rejection carries and delegates the body write.

func (handler *Handler) quotaNow() time.Time {
	if handler != nil && handler.now != nil {
		return handler.now()
	}
	return time.Now()
}

func (handler *Handler) checkAccessQuotaForSnapshot(
	snapshot *state.ConfigSnapshot,
	accessKeyID uint,
	now time.Time,
) (accessquota.Decision, bool) {
	var decision accessquota.Decision
	if handler == nil || handler.manager == nil || handler.accessQuota == nil || snapshot == nil {
		return decision, false
	}
	current := handler.manager.WithCurrentSnapshotRead(func(currentSnapshot *state.ConfigSnapshot) bool {
		if currentSnapshot != snapshot {
			return false
		}
		decision = handler.accessQuota.Check(accessKeyID, now)
		return true
	})
	return decision, current
}

func (handler *Handler) admitAccessQuotaReservedForSnapshot(
	snapshot *state.ConfigSnapshot,
	accessKeyID uint,
	now time.Time,
	concurrencyLimit int,
	amount int64,
) (accessquota.Ticket, accessquota.Decision, bool) {
	var ticket accessquota.Ticket
	var decision accessquota.Decision
	if handler == nil || handler.manager == nil || handler.accessQuota == nil || snapshot == nil {
		return ticket, decision, false
	}
	current := handler.manager.WithCurrentSnapshotRead(func(currentSnapshot *state.ConfigSnapshot) bool {
		if currentSnapshot != snapshot {
			return false
		}
		ticket, decision = handler.accessQuota.AdmitReserved(accessKeyID, now, concurrencyLimit, amount)
		return true
	})
	return ticket, decision, current
}

func (handler *Handler) logAccessQuotaCompletionFault(
	accessKeyID uint,
	completion accessquota.CompletionResult,
) {
	if completion.Fault == "" {
		return
	}
	metrics.IncQuotaSettlementFault()
	utils.LogPlaneBestEffort(
		handler.logger,
		logrus.ErrorLevel,
		utils.LogPlaneData,
		logrus.Fields{
			"access_key_id": accessKeyID,
			"failure_type":  string(completion.Fault),
		},
		"Access key cost limit accounting saturated",
	)
}

func optionalModelValue(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func retryAfterSeconds(duration time.Duration) int {
	seconds := int((duration + time.Second - 1) / time.Second)
	if seconds < 1 {
		return 1
	}
	if seconds > 60 {
		return 60
	}
	return seconds
}

func (handler *Handler) completeReason(
	ginContext *gin.Context,
	recorder *requestRecorder,
	value reason,
) {
	recorder.completeReason(value)
	if err := handler.writeReason(ginContext, value); err != nil {
		if value == reasonRequestBodyReadTimeout {
			// The server-side read timeout already canceled the request
			// context, so a failed write must keep the read-timeout
			// classification instead of being relabeled as a client cancel.
			return
		}
		handler.completeWriteTerminal(ginContext, recorder, value.Status)
	}
}

func (handler *Handler) completeWriteTerminal(
	ginContext *gin.Context,
	recorder *requestRecorder,
	selectedStatus int,
) {
	if ginContext != nil && ginContext.Request != nil &&
		ginContext.Request.Context().Err() != nil {
		status := 0
		if ginContext.Writer != nil && ginContext.Writer.Written() {
			status = ginContext.Writer.Status()
		}
		recorder.completeCanceled(ginContext.Request.Context(), status, -1)
		return
	}
	recorder.completeDownstreamWrite(selectedStatus)
}

func readDecodedRequestBody(
	request *http.Request,
	encoding contentcoding.Encoding,
	encodedLimit int64,
	decodedLimit int64,
) ([]byte, error) {
	if request == nil || request.Body == nil {
		return nil, fmt.Errorf("request body is required")
	}
	if encodedLimit < 0 {
		return nil, fmt.Errorf("encoded request body limit must not be negative")
	}
	if decodedLimit < 0 {
		return nil, fmt.Errorf("decoded request body limit must not be negative")
	}
	if request.ContentLength > 0 && request.ContentLength > encodedLimit {
		return nil, errRequestTooLarge
	}
	reader := io.Reader(request.Body)
	if encodedLimit < math.MaxInt64 {
		reader = io.LimitReader(request.Body, encodedLimit+1)
	}
	encoded, err := io.ReadAll(reader)
	if err != nil {
		if isTimeoutError(err) {
			return nil, fmt.Errorf("read request body: %w: %w", errRequestBodyReadTimeout, err)
		}
		return nil, fmt.Errorf("read request body: %w", err)
	}
	if int64(len(encoded)) > encodedLimit {
		return nil, errRequestTooLarge
	}
	body, err := contentcoding.DecodeLimited(encoding, encoded, decodedLimit)
	if errors.Is(err, contentcoding.ErrDecodedBodyTooLarge) {
		return nil, errRequestTooLarge
	}
	return body, err
}

func headerFieldValues(headers http.Header, name string) []string {
	var values []string
	for actualName, fieldValues := range headers {
		if strings.EqualFold(actualName, name) {
			values = append(values, fieldValues...)
		}
	}
	return values
}

// executeAttempts runs the candidate loop. All admission-derived inputs come
// from the frozen dispatch; orchestration state lives on attemptLoop.
func (handler *Handler) executeAttempts(
	ginContext *gin.Context,
	iterator *scheduler.Iterator,
	forwardAttemptLimit int,
	firstProviderAttempts int,
	dispatch *requestDispatch,
	recorder *requestRecorder,
) {
	newAttemptLoop(
		handler, ginContext, iterator, forwardAttemptLimit, firstProviderAttempts, dispatch, recorder,
	).run()
}

func initializeDebugHeaders(headers http.Header) {
	headers.Set(debugHeaderGroup, "")
	headers.Set(debugHeaderAttempts, "0")
}

func updateDebugHeaders(headers http.Header, group string, attempts int) {
	headers.Set(debugHeaderGroup, group)
	headers.Set(debugHeaderAttempts, strconv.Itoa(attempts))
}

func transportReason(result UpstreamResult) reason {
	switch {
	case isConversionUnsupportedResult(result):
		value := reasonProtocolConversionUnsupported
		if result.ExecutionError.ClientMessage != "" {
			value.Message = result.ExecutionError.ClientMessage
		}
		return value
	case result.DispatchState == execution.DispatchNotSent && result.ExecutionError != nil &&
		result.ExecutionError.Kind == execution.ErrorKindInvalidRequest:
		return reasonInvalidProtocolRequest
	case errors.Is(result.Err, ErrUpstreamProtocol):
		return reasonUpstreamProtocol
	case isTimeoutError(result.Err):
		return reasonUpstreamTimeout
	default:
		return reasonUpstreamConnect
	}
}

func isConversionUnsupportedResult(result UpstreamResult) bool {
	return result.DispatchState == execution.DispatchNotSent && result.ExecutionError != nil &&
		result.ExecutionError.Kind == execution.ErrorKindConversionUnsupported
}

func (handler *Handler) writeUpstreamResponse(ginContext *gin.Context, result UpstreamResult) error {
	return handler.writeBufferedResponse(ginContext, result.StatusCode, result.Header, result.Body)
}

func (handler *Handler) writeBufferedResponse(
	ginContext *gin.Context,
	status int,
	headers http.Header,
	body []byte,
) (err error) {
	if handler == nil || ginContext == nil {
		return fmt.Errorf("downstream response writer is required")
	}
	controlled := newStreamWriteController(ginContext.Writer, handler.writeTimeout)
	defer func() {
		if clearErr := controlled.clear(); err == nil && clearErr != nil {
			err = fmt.Errorf("clear downstream write deadline: %w", clearErr)
		}
	}()

	method := ""
	if ginContext.Request != nil {
		method = ginContext.Request.Method
	}
	normalizedHeaders, writeBody := normalizeBufferedResponse(method, status, headers, body)
	for name, values := range normalizedHeaders {
		for _, value := range values {
			ginContext.Writer.Header().Add(name, value)
		}
	}
	if err := controlled.writeHeader(status); err != nil {
		return fmt.Errorf("write downstream response headers: %w", err)
	}
	ginContext.Writer.WriteHeaderNow()
	if writeBody && len(body) > 0 {
		written, writeErr := controlled.write(body)
		if writeErr != nil {
			return fmt.Errorf("write downstream response: %w", writeErr)
		}
		if written != len(body) {
			return fmt.Errorf("write downstream response: %w", io.ErrShortWrite)
		}
	}
	if err := controlled.flush(); err != nil {
		return fmt.Errorf("flush downstream response: %w", err)
	}
	return nil
}
