package control

import (
	"fmt"
	"time"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/metrics"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/state"
)

type systemRuntimeGatewayResponse struct {
	InFlight             int64  `json:"in_flight"`
	ActiveSSE            int64  `json:"active_sse"`
	ActiveWebSocket      int64  `json:"active_websocket"`
	UpstreamCallsTotal   uint64 `json:"upstream_calls_total"`
	UpstreamRetriesTotal uint64 `json:"upstream_retries_total"`
}

type systemRuntimeQuotaResponse struct {
	InFlight                 int64  `json:"in_flight"`
	ReservedRequests         int64  `json:"reserved_requests"`
	ReservedNanoUSD          int64  `json:"reserved_nano_usd"`
	ConcurrencyRejectedTotal uint64 `json:"concurrency_rejected_total"`
	BudgetRejectedTotal      uint64 `json:"budget_rejected_total"`
	OverflowFaultTotal       uint64 `json:"overflow_fault_total"`
}

type systemRuntimeSQLiteResponse struct {
	WaitCount          int64 `json:"wait_count"`
	WaitDurationMs     int64 `json:"wait_duration_ms"`
	MaxOpenConnections int   `json:"max_open_connections"`
	InUse              int   `json:"in_use"`
}

type systemRuntimeResponse struct {
	ObservedAtMS           int64                        `json:"observed_at_ms"`
	UptimeSeconds          int64                        `json:"uptime_seconds"`
	BlockedAccessKeysCount int                          `json:"blocked_access_keys_count"`
	Gateway                systemRuntimeGatewayResponse `json:"gateway"`
	AccessQuota            systemRuntimeQuotaResponse   `json:"access_quota"`
	SQLite                 systemRuntimeSQLiteResponse  `json:"sqlite"`
	RequestLog             requestLogHealthResponse     `json:"request_log"`
	DebugCapture           debugCaptureHealthResponse   `json:"debug_capture"`
}

func (service *Service) SystemRuntime() (systemRuntimeResponse, error) {
	now := time.Now().UTC()
	if service != nil && service.now != nil {
		now = service.now().UTC()
	}
	return service.systemRuntimeAt(now)
}

func (service *Service) systemRuntimeAt(now time.Time) (systemRuntimeResponse, error) {
	observedAtMS, err := safeEpochMilliseconds(now)
	if err != nil {
		return systemRuntimeResponse{}, fmt.Errorf("map system runtime observed_at_ms: %w", err)
	}
	gw := metrics.CurrentGatewayStats()
	quota := metrics.CurrentQuotaStats()
	if service != nil && service.accessQuota != nil {
		quota = liveQuotaStats(service.accessQuota)
	}
	sqliteStats := metrics.CurrentSQLiteStats()
	if sqliteStats.WaitDurationNanos < 0 {
		return systemRuntimeResponse{}, fmt.Errorf("map system runtime: negative sqlite wait duration")
	}
	waitDurationMs := sqliteStats.WaitDurationNanos / int64(time.Millisecond)
	if err := validateSystemRuntimeCounters(gw, quota, sqliteStats, waitDurationMs); err != nil {
		return systemRuntimeResponse{}, err
	}
	result := systemRuntimeResponse{
		ObservedAtMS:           observedAtMS,
		BlockedAccessKeysCount: service.countBlockedAccessKeys(now),
		Gateway: systemRuntimeGatewayResponse{
			InFlight:             gw.InFlight,
			ActiveSSE:            gw.ActiveSSE,
			ActiveWebSocket:      gw.ActiveWebSocket,
			UpstreamCallsTotal:   gw.UpstreamCalls,
			UpstreamRetriesTotal: gw.UpstreamRetries,
		},
		AccessQuota: systemRuntimeQuotaResponse{
			InFlight:                 quota.InFlight,
			ReservedRequests:         quota.ReservedRequests,
			ReservedNanoUSD:          quota.ReservedNanoUSD,
			ConcurrencyRejectedTotal: quota.ConcurrencyRejected,
			BudgetRejectedTotal:      quota.BudgetRejected,
			OverflowFaultTotal:       quota.OverflowFaultTotal,
		},
		SQLite: systemRuntimeSQLiteResponse{
			WaitCount:          sqliteStats.WaitCount,
			WaitDurationMs:     waitDurationMs,
			MaxOpenConnections: sqliteStats.MaxOpenConnections,
			InUse:              sqliteStats.InUse,
		},
	}
	if service != nil && service.requestLogStats != nil {
		requestLog, err := mapRequestLogHealth(service.requestLogStats.Stats())
		if err != nil {
			return systemRuntimeResponse{}, fmt.Errorf("map system runtime request_log: %w", err)
		}
		result.RequestLog = requestLog
	}
	if service != nil && service.debugCaptureHealth != nil {
		debugCapture, err := service.debugCaptureHealth.Health()
		if err != nil {
			return systemRuntimeResponse{}, fmt.Errorf("map system runtime debug_capture: %w", err)
		}
		mapped, err := mapDebugCaptureHealth(debugCapture)
		if err != nil {
			return systemRuntimeResponse{}, fmt.Errorf("map system runtime debug_capture: %w", err)
		}
		result.DebugCapture = mapped
	}
	return result, nil
}

func liveQuotaStats(source interface{ Stats() accessquota.Stats }) metrics.QuotaStats {
	v := source.Stats()
	return metrics.QuotaStats{
		InFlight:            v.InFlight,
		ReservedRequests:    v.ReservedRequests,
		ReservedNanoUSD:     v.ReservedNanoUSD,
		ConcurrencyRejected: v.ConcurrencyRejected,
		BudgetRejected:      v.BudgetRejected,
		OverflowFaultTotal:  v.OverflowFaultTotal,
	}
}

func validateSystemRuntimeCounters(
	gw metrics.GatewayStats,
	quota metrics.QuotaStats,
	sqliteStats metrics.SQLiteStats,
	waitDurationMs int64,
) error {
	for _, value := range []uint64{
		gw.UpstreamCalls,
		gw.UpstreamRetries,
		quota.ConcurrencyRejected,
		quota.BudgetRejected,
		quota.OverflowFaultTotal,
	} {
		if value > uint64(maxSafeInteger) {
			return fmt.Errorf("map system runtime: unsafe counter")
		}
	}
	for _, value := range []int64{
		gw.InFlight,
		gw.ActiveSSE,
		gw.ActiveWebSocket,
		quota.InFlight,
		quota.ReservedRequests,
		quota.ReservedNanoUSD,
		sqliteStats.WaitCount,
		waitDurationMs,
		int64(sqliteStats.MaxOpenConnections),
		int64(sqliteStats.InUse),
	} {
		if value < 0 || value > maxSafeInteger {
			return fmt.Errorf("map system runtime: unsafe gauge")
		}
	}
	return nil
}

func (service *Service) countBlockedAccessKeys(now time.Time) int {
	if service == nil || service.manager == nil || service.accessQuota == nil {
		return 0
	}
	snapshot := service.manager.Current()
	if snapshot == nil {
		return 0
	}
	blocked := 0
	for id, key := range snapshot.AccessKeysByID {
		if key.Status != state.AccessKeyStatusActive {
			continue
		}
		if !service.accessQuota.Check(id, now).Allowed {
			blocked++
		}
	}
	return blocked
}

func (s *Server) handleSystemRuntime(c *gin.Context) {
	now := s.now().UTC()
	result, err := s.service.systemRuntimeAt(now)
	if err != nil {
		writeServiceError(c, "system_runtime", err)
		return
	}
	uptime := now.Sub(s.startedAt)
	if uptime < 0 {
		uptime = 0
	}
	result.UptimeSeconds = int64(uptime / time.Second)
	response.SuccessI18n(c, "common.success", result)
}
