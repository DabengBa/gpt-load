package control

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/state"
)

func TestServiceSystemRuntimeCountsBlockedAccessKeysAndReturnsSnapshot(t *testing.T) {
	now := time.Unix(1000, 0).UTC()
	manager := state.NewManager()
	if _, err := manager.Publish(state.CompileInput{
		AccessKeys: []state.AccessKeyConfig{
			{ID: 1, Name: "blocked", KeyHash: "hash-1", KeySuffix: "1111", Status: state.AccessKeyStatusActive},
			{ID: 2, Name: "active", KeyHash: "hash-2", KeySuffix: "2222", Status: state.AccessKeyStatusActive},
			{ID: 3, Name: "disabled", KeyHash: "hash-3", KeySuffix: "3333", Status: state.AccessKeyStatusDisabled},
		},
	}); err != nil {
		t.Fatalf("publish snapshot: %v", err)
	}
	quota := accessquota.NewRuntime()
	if err := quota.Reconcile(map[uint][]accessquota.Rule{
		1: {{ID: 10, Revision: 1, Kind: accessquota.KindTotal, LimitNanoUSD: 100}},
		3: {{ID: 11, Revision: 1, Kind: accessquota.KindTotal, LimitNanoUSD: 100}},
	}); err != nil {
		t.Fatalf("reconcile quota: %v", err)
	}
	ticket1, decision := quota.Admit(1, now)
	if !decision.Allowed {
		t.Fatalf("admit key 1: %+v", decision)
	}
	if res := quota.Complete(ticket1, 100); res.Fault != "" {
		t.Fatalf("complete key 1: %+v", res)
	}
	ticket3, decision := quota.Admit(3, now)
	if !decision.Allowed {
		t.Fatalf("admit key 3: %+v", decision)
	}
	if res := quota.Complete(ticket3, 100); res.Fault != "" {
		t.Fatalf("complete key 3: %+v", res)
	}

	service := &Service{
		manager:     manager,
		accessQuota: quota,
		now:         func() time.Time { return now },
	}
	got, err := service.SystemRuntime()
	if err != nil {
		t.Fatalf("SystemRuntime(): %v", err)
	}
	if got.ObservedAtMS != 1_000_000 {
		t.Fatalf("observed_at_ms = %d, want 1000000", got.ObservedAtMS)
	}
	// Disabled key #3 must not be counted.
	if got.BlockedAccessKeysCount != 1 {
		t.Fatalf("blocked_access_keys_count = %d, want 1", got.BlockedAccessKeysCount)
	}
}

func TestSystemRuntimeHTTPContract(t *testing.T) {
	initControlI18n(t)
	fixture := newServiceFixture(t)
	now := time.Unix(2000, 0).UTC()
	cfg := &config.Config{AuthKey: "runtime-admin-secret"}
	key, err := fixture.service.CreateAccessKey(t.Context(), AccessKeyCreateRequest{
		Name: "client-key",
	})
	if err != nil {
		t.Fatalf("CreateAccessKey() error = %v", err)
	}

	engine := gin.New()
	server := NewServer(cfg, fixture.service)
	server.startedAt = now.Add(-45 * time.Second)
	server.now = func() time.Time { return now }
	server.RegisterRoutes(engine)

	for _, tc := range []struct {
		name       string
		method     string
		auth       string
		wantStatus int
	}{
		{name: "admin get", method: http.MethodGet, auth: "Bearer runtime-admin-secret", wantStatus: http.StatusOK},
		{name: "unauthorized", method: http.MethodGet, wantStatus: http.StatusUnauthorized},
		{name: "access key forbidden", method: http.MethodGet, auth: "Bearer " + key.Key, wantStatus: http.StatusForbidden},
		{name: "put method not allowed", method: http.MethodPut, auth: "Bearer runtime-admin-secret", wantStatus: http.StatusMethodNotAllowed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(tc.method, "/api/system/runtime", nil)
			if tc.auth != "" {
				req.Header.Set("Authorization", tc.auth)
			}
			engine.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d %s, want %d", rec.Code, rec.Body.String(), tc.wantStatus)
			}
			if tc.name != "admin get" {
				return
			}
			var env struct {
				Data systemRuntimeResponse `json:"data"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
				t.Fatalf("decode envelope: %v", err)
			}
			if env.Data.ObservedAtMS != now.UnixMilli() || env.Data.UptimeSeconds != 45 {
				t.Fatalf("runtime timestamps = %+v, want observed=%d uptime=45", env.Data, now.UnixMilli())
			}
		})
	}
}
