package control

import (
	"fmt"
	"slices"
	"time"

	"github.com/gin-gonic/gin"
	"gpt-load/internal/channel"
	"gpt-load/internal/debugcapture"
	"gpt-load/internal/health"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/platform/version"
	"gpt-load/internal/requestlog"
	"gpt-load/internal/state"
)

type RequestLogStatsReader interface {
	Stats() requestlog.Stats
}

type healthCountsResponse struct {
	Credentials int `json:"credentials"`
	Available   int `json:"available"`
	Cooldown    int `json:"cooldown"`
	Blacklisted int `json:"blacklisted"`
}

type healthGroupResponse struct {
	ID      uint                 `json:"id"`
	Name    string               `json:"name"`
	Enabled bool                 `json:"enabled"`
	Counts  healthCountsResponse `json:"counts"`
}

type healthRecoveryMode string

const (
	healthRecoveryModeCooldownExpiry   healthRecoveryMode = "cooldown_expiry"
	healthRecoveryModeScheduledRelease healthRecoveryMode = "scheduled_release"
)

type healthRecoveryResponse struct {
	Automatic bool               `json:"automatic"`
	Mode      healthRecoveryMode `json:"mode"`
	AtMS      *int64             `json:"at_ms"`
}

type healthProblemCredentialResponse struct {
	CredentialID            uint                   `json:"credential_id"`
	GroupID                 uint                   `json:"group_id"`
	GroupName               string                 `json:"group_name"`
	Identity                string                 `json:"identity"`
	LastFailureCategory     string                 `json:"last_failure_category"`
	LastStatusCode          *int                   `json:"last_status_code"`
	CooldownUntilMS         *int64                 `json:"cooldown_until_ms"`
	FailureCount            int                    `json:"failure_count"`
	RecentSuccessCount      uint64                 `json:"recent_success_count"`
	RecentProblemCount      uint64                 `json:"recent_problem_count"`
	ConsecutiveProblemCount uint64                 `json:"consecutive_problem_count"`
	Recovery                healthRecoveryResponse `json:"recovery"`
}

type requestLogHealthResponse struct {
	EnqueuedTotal                             uint64 `json:"enqueued_total"`
	PersistedTotal                            uint64 `json:"persisted_total"`
	DroppedNotRunningTotal                    uint64 `json:"dropped_not_running_total"`
	DroppedQueueFullTotal                     uint64 `json:"dropped_queue_full_total"`
	DroppedStoppingTotal                      uint64 `json:"dropped_stopping_total"`
	DroppedPersistFailedTotal                 uint64 `json:"dropped_persist_failed_total"`
	DroppedShutdownTotal                      uint64 `json:"dropped_shutdown_total"`
	DroppedTotal                              uint64 `json:"dropped_total"`
	WriteFailureTotal                         uint64 `json:"write_failure_total"`
	AccessQuotaCheckpointWriteFailureTotal    uint64 `json:"access_quota_checkpoint_write_failure_total"`
	AccessQuotaCheckpointDegraded             bool   `json:"access_quota_checkpoint_degraded"`
	RetentionDeleteFailureTotal               uint64 `json:"retention_delete_failure_total"`
	QueueDepth                                int    `json:"queue_depth"`
	QueueCapacity                             int    `json:"queue_capacity"`
	LastWriteFailureAtMS                      *int64 `json:"last_write_failure_at_ms"`
	LastAccessQuotaCheckpointWriteFailureAtMS *int64 `json:"last_access_quota_checkpoint_write_failure_at_ms"`
	LastRetentionFailureAtMS                  *int64 `json:"last_retention_failure_at_ms"`
}

type debugCaptureHealthResponse struct {
	Enabled               bool   `json:"enabled"`
	Running               bool   `json:"running"`
	RetentionSeconds      int64  `json:"retention_seconds"`
	Active                int64  `json:"active"`
	Completed             int64  `json:"completed"`
	Failed                int64  `json:"failed"`
	SweepTotal            uint64 `json:"sweep_total"`
	RemovedTotal          uint64 `json:"removed_total"`
	SweepFailureTotal     uint64 `json:"sweep_failure_total"`
	BudgetInFlightBytes   int64  `json:"budget_in_flight_bytes"`
	BudgetTotalBytes      int64  `json:"budget_total_bytes"`
	DroppedSessionsTotal  uint64 `json:"dropped_sessions_total"`
	DroppedAttemptsTotal  uint64 `json:"dropped_attempts_total"`
	DroppedBudgetTotal    uint64 `json:"dropped_budget_total"`
	DroppedQueueFullTotal uint64 `json:"dropped_queue_full_total"`
	DroppedBodyLimitTotal uint64 `json:"dropped_body_limit_total"`
	Error                 string `json:"error"`
	LastSweepAtMS         *int64 `json:"last_sweep_at_ms"`
	LastFailureAtMS       *int64 `json:"last_failure_at_ms"`
}

type runtimeHealthResponse struct {
	ObservedAtMS           int64                              `json:"observed_at_ms"`
	Version                string                             `json:"version"`
	UptimeSeconds          int64                              `json:"uptime_seconds"`
	SnapshotRevision       uint64                             `json:"snapshot_revision"`
	StatsWindowSeconds     int64                              `json:"stats_window_seconds"`
	Counts                 healthCountsResponse               `json:"counts"`
	Groups                 []healthGroupResponse              `json:"groups"`
	CooldownCredentials    []healthProblemCredentialResponse  `json:"cooldown_credentials"`
	BlacklistedCredentials []healthProblemCredentialResponse  `json:"blacklisted_credentials"`
	BlockedAccessKeys      []healthAccessKeyCostLimitResponse `json:"blocked_access_keys"`
	RequestLog             requestLogHealthResponse           `json:"request_log"`
	DebugCapture           debugCaptureHealthResponse         `json:"debug_capture"`
}

type healthAccessKeyCostLimitResponse struct {
	AccessKeyID       uint                           `json:"access_key_id"`
	Name              string                         `json:"name"`
	MaskedKey         string                         `json:"masked_key"`
	Recoverable       bool                           `json:"recoverable"`
	NextAvailableAtMS *int64                         `json:"next_available_at_ms"`
	BlockingRules     []AccessKeyCostLimitRuleStatus `json:"blocking_rules"`
}

// healthProblemCredentialDetailLimit 限制健康页「需要关注的凭据」中的
// 冷却和拉黑上游凭据明细，避免异常批量出现时放大接口响应和页面渲染。
const healthProblemCredentialDetailLimit = 100

type healthBucket string

const (
	healthBucketAvailable   healthBucket = "available"
	healthBucketCooldown    healthBucket = "cooldown"
	healthBucketBlacklisted healthBucket = "blacklisted"
	healthBucketDisabled    healthBucket = "disabled"
)

func classifyHealthKey(
	group state.GroupCatalogView,
	key state.CredentialRuntimeView,
	now time.Time,
) healthBucket {
	if !group.Enabled {
		return healthBucketDisabled
	}
	switch key.RuntimeState(now) {
	case state.CredentialRuntimeBlacklisted:
		return healthBucketBlacklisted
	case state.CredentialRuntimeCooldown:
		return healthBucketCooldown
	default:
		return healthBucketAvailable
	}
}

func addHealthCount(counts *healthCountsResponse, bucket healthBucket) {
	switch bucket {
	case healthBucketAvailable:
		counts.Credentials++
		counts.Available++
	case healthBucketCooldown:
		counts.Credentials++
		counts.Cooldown++
	case healthBucketBlacklisted:
		counts.Credentials++
		counts.Blacklisted++
	}
}

func cloneInt(value *int) *int {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func optionalHealthStatusCode(value int) *int {
	if value < 100 || value > 999 {
		return nil
	}
	cloned := value
	return &cloned
}

// healthProblemCredentialIdentity 返回健康问题列表里凭据的脱敏展示身份。
func (service *Service) healthProblemCredentialIdentity(
	ciphertexts map[uint]string,
	credentialID uint,
	channelID channel.ID,
) (string, error) {
	if service == nil || service.encryption == nil || credentialID == 0 {
		return "", fmt.Errorf(
			"map runtime health problem key: %w",
			app_errors.ErrInternalServer,
		)
	}
	ciphertext, exists := ciphertexts[credentialID]
	if !exists || ciphertext == "" {
		return "", fmt.Errorf(
			"map runtime health problem key %d: ciphertext unavailable: %w",
			credentialID,
			app_errors.ErrInternalServer,
		)
	}
	plaintext, err := service.encryption.Decrypt(ciphertext)
	if err != nil {
		return "", fmt.Errorf(
			"map runtime health problem key %d: decrypt credential: %v: %w",
			credentialID,
			err,
			app_errors.ErrInternalServer,
		)
	}
	validated, err := normalizeStoredCredential(service.channelRegistry, channelID, plaintext)
	if err != nil {
		return "", fmt.Errorf(
			"map runtime health problem credential %d: validate credential: %v: %w",
			credentialID,
			err,
			app_errors.ErrInternalServer,
		)
	}
	return maskCanonicalCredential(validated.CanonicalJSON())
}

func (service *Service) RuntimeHealth() (runtimeHealthResponse, error) {
	observation, err := service.captureRuntimeHealthObservation()
	if err != nil {
		return runtimeHealthResponse{}, err
	}
	if service.stats == nil || service.requestLogStats == nil {
		return runtimeHealthResponse{}, fmt.Errorf(
			"runtime health dependencies unavailable: %w",
			app_errors.ErrInternalServer,
		)
	}
	result, err := initializeRuntimeHealthResult(observation)
	if err != nil {
		return runtimeHealthResponse{}, err
	}
	groupIndexes := initializeHealthGroups(result, observation.snapshot.GroupCatalog, sortedHealthGroupIDs(observation))
	if err := service.addRuntimeHealthCredentials(result, observation, groupIndexes); err != nil {
		return runtimeHealthResponse{}, err
	}
	if err := service.addRuntimeHealthAccessKeys(result, observation); err != nil {
		return runtimeHealthResponse{}, err
	}
	requestLog, err := mapRequestLogHealth(service.requestLogStats.Stats())
	if err != nil {
		return runtimeHealthResponse{}, fmt.Errorf("map request log health: %w", err)
	}
	result.RequestLog = requestLog
	if service.debugCaptureHealth != nil {
		debugCapture, err := service.debugCaptureHealth.Health()
		if err != nil {
			return runtimeHealthResponse{}, fmt.Errorf("map debug capture health: %w", app_errors.ErrInternalServer)
		}
		result.DebugCapture, err = mapDebugCaptureHealth(debugCapture)
		if err != nil {
			return runtimeHealthResponse{}, fmt.Errorf("map debug capture health: %w", app_errors.ErrInternalServer)
		}
	}
	return *result, nil
}

func initializeRuntimeHealthResult(
	observation runtimeHealthObservation,
) (*runtimeHealthResponse, error) {
	observedAtMS, err := safeEpochMilliseconds(observation.observedAt)
	if err != nil {
		return nil, fmt.Errorf("map runtime health observed_at_ms: %w", err)
	}
	return &runtimeHealthResponse{
		ObservedAtMS:           observedAtMS,
		SnapshotRevision:       observation.snapshot.Revision,
		StatsWindowSeconds:     int64(health.StatsWindow / time.Second),
		Groups:                 []healthGroupResponse{},
		CooldownCredentials:    []healthProblemCredentialResponse{},
		BlacklistedCredentials: []healthProblemCredentialResponse{},
		BlockedAccessKeys:      []healthAccessKeyCostLimitResponse{},
	}, nil
}

func sortedHealthGroupIDs(observation runtimeHealthObservation) []uint {
	groupIDs := make([]uint, 0, len(observation.snapshot.GroupCatalog))
	for groupID := range observation.snapshot.GroupCatalog {
		groupIDs = append(groupIDs, groupID)
	}
	slices.Sort(groupIDs)
	return groupIDs
}

func (service *Service) addRuntimeHealthCredentials(
	result *runtimeHealthResponse,
	observation runtimeHealthObservation,
	groupIndexes map[uint]int,
) error {
	for _, key := range observation.keys {
		group := observation.snapshot.GroupCatalog[key.GroupID]
		index := groupIndexes[key.GroupID]
		bucket := classifyHealthKey(group, key, observation.observedAt)
		addHealthCount(&result.Counts, bucket)
		addHealthCount(&result.Groups[index].Counts, bucket)
		// 额度只用于管理面展示，不参与健康分桶或调度；低额度凭据在这里单列提示。
		if bucket != healthBucketCooldown && bucket != healthBucketBlacklisted {
			continue
		}
		if (bucket == healthBucketCooldown && len(result.CooldownCredentials) >= healthProblemCredentialDetailLimit) ||
			(bucket == healthBucketBlacklisted && len(result.BlacklistedCredentials) >= healthProblemCredentialDetailLimit) {
			continue
		}
		detail, err := service.mapRuntimeHealthProblemCredential(observation, group, key)
		if err != nil {
			return err
		}
		if bucket == healthBucketCooldown {
			result.CooldownCredentials = append(result.CooldownCredentials, detail)
		} else {
			result.BlacklistedCredentials = append(result.BlacklistedCredentials, detail)
		}
	}
	return nil
}

func (service *Service) addRuntimeHealthAccessKeys(
	result *runtimeHealthResponse,
	observation runtimeHealthObservation,
) error {
	if observation.accessQuotaViews == nil {
		return nil
	}
	accessKeyIDs := make([]uint, 0, len(observation.snapshot.AccessKeysByID))
	for accessKeyID := range observation.snapshot.AccessKeysByID {
		accessKeyIDs = append(accessKeyIDs, accessKeyID)
	}
	slices.Sort(accessKeyIDs)
	for _, accessKeyID := range accessKeyIDs {
		accessKey := observation.snapshot.AccessKeysByID[accessKeyID]
		if accessKey.Status != state.AccessKeyStatusActive {
			continue
		}
		view := observation.accessQuotaViews[accessKeyID]
		if view.Allowed {
			continue
		}
		if !validAccessKeySuffix(accessKey.KeySuffix) {
			return fmt.Errorf(
				"map blocked access key %d suffix: %w",
				accessKeyID,
				app_errors.ErrInternalServer,
			)
		}
		status := mapAccessKeyCostLimitStatus(view)
		result.BlockedAccessKeys = append(result.BlockedAccessKeys, healthAccessKeyCostLimitResponse{
			AccessKeyID: accessKeyID, Name: accessKey.Name,
			MaskedKey:         maskedAccessKey(accessKey.KeySuffix),
			Recoverable:       status.Recoverable,
			NextAvailableAtMS: cloneCostLimitMilliseconds(status.NextAvailableAtMS),
			BlockingRules:     blockingCostLimitRuleStatuses(status),
		})
	}
	return nil
}

func initializeHealthGroups(
	result *runtimeHealthResponse,
	catalog map[uint]state.GroupCatalogView,
	groupIDs []uint,
) map[uint]int {
	indexes := make(map[uint]int, len(groupIDs))
	for _, groupID := range groupIDs {
		group := catalog[groupID]
		indexes[groupID] = len(result.Groups)
		result.Groups = append(result.Groups, healthGroupResponse{
			ID: group.ID, Name: group.Name, Enabled: group.Enabled,
		})
	}
	return indexes
}

func (service *Service) mapRuntimeHealthProblemCredential(
	observation runtimeHealthObservation,
	group state.GroupCatalogView,
	key state.CredentialRuntimeView,
) (healthProblemCredentialResponse, error) {
	groupView := observation.snapshot.Groups[key.GroupID]
	identity, err := service.healthProblemCredentialIdentity(
		observation.problemCiphertexts,
		key.ID,
		groupView.ChannelID,
	)
	if err != nil {
		return healthProblemCredentialResponse{}, err
	}
	stats := service.stats.Snapshot(key.ID, observation.observedAt)
	lastFailureCategory := stats.LastFailureCategory
	lastStatusCode := stats.LastStatusCode
	if lastFailureCategory == health.FailureCategoryOK {
		lastFailureCategory = health.FailureCategoryAmbiguous
		lastStatusCode = 0
	}
	detail := healthProblemCredentialResponse{
		CredentialID:            key.ID,
		GroupID:                 key.GroupID,
		GroupName:               group.Name,
		Identity:                identity,
		LastFailureCategory:     lastFailureCategory.String(),
		LastStatusCode:          optionalHealthStatusCode(lastStatusCode),
		FailureCount:            key.FailureCount,
		RecentSuccessCount:      stats.Success,
		RecentProblemCount:      stats.Problem,
		ConsecutiveProblemCount: stats.ConsecutiveProblem,
	}
	if key.RuntimeState(observation.observedAt) == state.CredentialRuntimeCooldown {
		cooldownUntilMS, err := optionalSafeEpochMilliseconds(key.CooldownUntil)
		if err != nil {
			return healthProblemCredentialResponse{}, fmt.Errorf("map runtime health cooldown_until_ms: %w", err)
		}
		detail.CooldownUntilMS = cooldownUntilMS
		detail.Recovery = healthRecoveryResponse{
			Automatic: true,
			Mode:      healthRecoveryModeCooldownExpiry,
			AtMS:      cooldownUntilMS,
		}
		return detail, nil
	}
	releaseAtMS, err := optionalSafeEpochMilliseconds(key.BlacklistReleaseAt)
	if err != nil {
		return healthProblemCredentialResponse{}, fmt.Errorf("map runtime health blacklist_release_at_ms: %w", err)
	}
	detail.Recovery = healthRecoveryResponse{
		Automatic: true,
		Mode:      healthRecoveryModeScheduledRelease,
		AtMS:      releaseAtMS,
	}
	return detail, nil
}

func mapRequestLogHealth(stats requestlog.Stats) (requestLogHealthResponse, error) {
	for _, value := range []uint64{
		stats.EnqueuedTotal,
		stats.PersistedTotal,
		stats.DroppedNotRunningTotal,
		stats.DroppedQueueFullTotal,
		stats.DroppedStoppingTotal,
		stats.DroppedPersistFailedTotal,
		stats.DroppedShutdownTotal,
		stats.DroppedTotal,
		stats.WriteFailureTotal,
		stats.AccessQuotaCheckpointWriteFailureTotal,
		stats.RetentionDeleteFailureTotal,
	} {
		if value > uint64(maxSafeInteger) {
			return requestLogHealthResponse{}, fmt.Errorf("map request log health: unsafe counter")
		}
	}
	if stats.QueueDepth < 0 || uint64(stats.QueueDepth) > uint64(maxSafeInteger) ||
		stats.QueueCapacity < 0 || uint64(stats.QueueCapacity) > uint64(maxSafeInteger) {
		return requestLogHealthResponse{}, fmt.Errorf("map request log health: unsafe queue")
	}
	lastWriteFailureAtMS, err := optionalSafeEpochMilliseconds(stats.LastWriteFailureAt)
	if err != nil {
		return requestLogHealthResponse{}, fmt.Errorf("map last write failure timestamp: %w", err)
	}
	lastAccessQuotaCheckpointWriteFailureAtMS, err := optionalSafeEpochMilliseconds(
		stats.LastAccessQuotaCheckpointWriteFailureAt,
	)
	if err != nil {
		return requestLogHealthResponse{}, fmt.Errorf(
			"map last access quota checkpoint write failure timestamp: %w",
			err,
		)
	}
	lastRetentionFailureAtMS, err := optionalSafeEpochMilliseconds(stats.LastRetentionFailureAt)
	if err != nil {
		return requestLogHealthResponse{}, fmt.Errorf("map last retention failure timestamp: %w", err)
	}
	return requestLogHealthResponse{
		EnqueuedTotal:                             stats.EnqueuedTotal,
		PersistedTotal:                            stats.PersistedTotal,
		DroppedNotRunningTotal:                    stats.DroppedNotRunningTotal,
		DroppedQueueFullTotal:                     stats.DroppedQueueFullTotal,
		DroppedStoppingTotal:                      stats.DroppedStoppingTotal,
		DroppedPersistFailedTotal:                 stats.DroppedPersistFailedTotal,
		DroppedShutdownTotal:                      stats.DroppedShutdownTotal,
		DroppedTotal:                              stats.DroppedTotal,
		WriteFailureTotal:                         stats.WriteFailureTotal,
		AccessQuotaCheckpointWriteFailureTotal:    stats.AccessQuotaCheckpointWriteFailureTotal,
		AccessQuotaCheckpointDegraded:             stats.AccessQuotaCheckpointDegraded,
		RetentionDeleteFailureTotal:               stats.RetentionDeleteFailureTotal,
		QueueDepth:                                stats.QueueDepth,
		QueueCapacity:                             stats.QueueCapacity,
		LastWriteFailureAtMS:                      lastWriteFailureAtMS,
		LastAccessQuotaCheckpointWriteFailureAtMS: lastAccessQuotaCheckpointWriteFailureAtMS,
		LastRetentionFailureAtMS:                  lastRetentionFailureAtMS,
	}, nil
}

// mapDebugCaptureHealth 把内部 debugcapture.Health 投影到管理面 wire 契约：
// 时间字段改用 _at_ms（epoch 毫秒且可空），所有键恒定出现（无 omitempty），
// uint64 累加计数器受 maxSafeInteger 守卫，与 mapRequestLogHealth 一致。
func mapDebugCaptureHealth(health debugcapture.Health) (debugCaptureHealthResponse, error) {
	budgetInFlightBytes := health.BudgetInFlightBytes
	if budgetInFlightBytes < 0 {
		budgetInFlightBytes = 0
	}
	for _, value := range []uint64{
		health.SweepTotal,
		health.RemovedTotal,
		health.SweepFailureTotal,
		health.DroppedSessionsTotal,
		health.DroppedAttemptsTotal,
		health.DroppedBudgetTotal,
		health.DroppedQueueFullTotal,
		health.DroppedBodyLimitTotal,
	} {
		if value > uint64(maxSafeInteger) {
			return debugCaptureHealthResponse{}, fmt.Errorf("map debug capture health: unsafe counter")
		}
	}
	var lastSweepAtMS *int64
	if health.LastSweepAt != nil {
		milliseconds, err := optionalSafeEpochMilliseconds(*health.LastSweepAt)
		if err != nil {
			return debugCaptureHealthResponse{}, fmt.Errorf("map debug capture last sweep timestamp: %w", err)
		}
		lastSweepAtMS = milliseconds
	}
	var lastFailureAtMS *int64
	if health.LastFailureAt != nil {
		milliseconds, err := optionalSafeEpochMilliseconds(*health.LastFailureAt)
		if err != nil {
			return debugCaptureHealthResponse{}, fmt.Errorf("map debug capture last failure timestamp: %w", err)
		}
		lastFailureAtMS = milliseconds
	}
	return debugCaptureHealthResponse{
		Enabled:               health.Enabled,
		Running:               health.Running,
		RetentionSeconds:      health.RetentionSeconds,
		Active:                health.Active,
		Completed:             health.Completed,
		Failed:                health.Failed,
		SweepTotal:            health.SweepTotal,
		RemovedTotal:          health.RemovedTotal,
		SweepFailureTotal:     health.SweepFailureTotal,
		BudgetInFlightBytes:   budgetInFlightBytes,
		BudgetTotalBytes:      health.BudgetTotalBytes,
		DroppedSessionsTotal:  health.DroppedSessionsTotal,
		DroppedAttemptsTotal:  health.DroppedAttemptsTotal,
		DroppedBudgetTotal:    health.DroppedBudgetTotal,
		DroppedQueueFullTotal: health.DroppedQueueFullTotal,
		DroppedBodyLimitTotal: health.DroppedBodyLimitTotal,
		Error:                 health.Error,
		LastSweepAtMS:         lastSweepAtMS,
		LastFailureAtMS:       lastFailureAtMS,
	}, nil
}

func (server *Server) handleRuntimeHealth(c *gin.Context) {
	result, err := server.service.RuntimeHealth()
	if err != nil {
		writeServiceError(c, "runtime_health", err)
		return
	}
	now := server.now().UTC()
	uptime := now.Sub(server.startedAt)
	if uptime < 0 {
		uptime = 0
	}
	result.Version = version.Version
	result.UptimeSeconds = int64(uptime / time.Second)
	response.SuccessI18n(c, "common.success", result)
}
