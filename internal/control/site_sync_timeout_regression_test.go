package control

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/platform/httpclient"
	"gpt-load/internal/storage/models"
)

func TestSiteAccessTokenConfiguredJSONTag(t *testing.T) {
	encoded, err := json.Marshal(GroupSiteAccessResponse{TokenConfigured: true})
	if err != nil || !strings.Contains(string(encoded), `"token_configured":true`) {
		t.Fatalf("JSON = %s, error = %v", encoded, err)
	}
}

func TestSiteSyncRecordsTimeoutDuringGroupQuery(t *testing.T) {
	f := newServiceFixture(t)
	id := createGroupWithCredentials(t, f, "sk-timeout-query")
	cfg := models.GroupSiteConfig{GroupID: id, ConfigVersion: 1, Status: "pending"}
	if err := f.db.Create(&cfg).Error; err != nil {
		t.Fatal(err)
	}
	const callback = "test:site-sync-group-timeout"
	if err := f.db.Callback().Query().Before("gorm:query").Register(callback, func(db *gorm.DB) {
		if db.Statement.Table == "groups" {
			<-db.Statement.Context.Done()
			_ = db.AddError(db.Statement.Context.Err())
		}
	}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.db.Callback().Query().Remove(callback) }()
	c := NewSiteInfoSyncCoordinator(f.service, httpclient.NewHTTPClientManager())
	c.timeout = 20 * time.Millisecond
	_ = c.syncGroup(context.Background(), id)
	if err := f.db.Where("group_id = ?", id).Take(&cfg).Error; err != nil {
		t.Fatal(err)
	}
	if cfg.LastError != "site sync timed out" || cfg.LastAttemptAtMS == nil {
		t.Fatalf("timeout not recorded: %+v", cfg)
	}
}
