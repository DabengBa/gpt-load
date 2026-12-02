package storage

import (
	"bytes"
	"reflect"
	"strings"
	"testing"

	"gorm.io/gorm"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestMigrationRegistryContainsOrderedMigrations(t *testing.T) {
	wantIDs := []string{
		migrationfiles.ID0001,
		migrationfiles.ID0002,

		migrationfiles.ID0004,
		migrationfiles.ID0005,
		migrationfiles.ID0006,
		migrationfiles.ID0007,
		migrationfiles.ID0008,

		migrationfiles.ID0010,
		migrationfiles.ID0011,
		migrationfiles.ID0012,
		migrationfiles.ID0013,
		migrationfiles.ID0014,
		migrationfiles.ID0015,
		migrationfiles.ID0016,
		migrationfiles.ID0017,
		migrationfiles.ID0018,
		migrationfiles.ID0019,
		migrationfiles.ID0020,
		migrationfiles.ID0021,
		migrationfiles.ID0022,
		migrationfiles.ID0023,
		migrationfiles.ID0024,
		migrationfiles.ID0025,
		migrationfiles.ID0026,
		migrationfiles.ID0027,
		migrationfiles.ID0028,
		migrationfiles.ID0029,
		migrationfiles.ID0030,
		migrationfiles.ID0031,
		migrationfiles.ID0032,
	}
	if len(migrations) != len(wantIDs) {
		t.Fatalf("migration registry length = %d, want %d", len(migrations), len(wantIDs))
	}
	for index, entry := range migrations {
		if entry.ID != wantIDs[index] || entry.Up == nil || entry.Validate == nil {
			t.Fatalf("migration registry entry %d = %#v", index, entry)
		}
	}
}

func TestUsageClientModelMigrationPreservesHistoryAndRestarts(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations[:len(migrations)-2]); err != nil {
		t.Fatal(err)
	}
	if err := db.Exec(`INSERT INTO usage_stats (bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model, request_count, success_count) VALUES (3600000, 1, '', 1, 1, 'upstream', 3, 3)`).Error; err != nil {
		t.Fatal(err)
	}
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatal(err)
	}
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("repeat startup: %v", err)
	}
	var old models.UsageStat
	if err := db.Where("model = ?", "upstream").First(&old).Error; err != nil || old.ClientModel != "" || old.RequestCount != 3 {
		t.Fatalf("historical row = %#v, error %v", old, err)
	}
	newRow := old
	newRow.ID = 0
	newRow.ClientModel = "alias"
	if err := db.Create(&newRow).Error; err != nil {
		t.Fatalf("distinct client model: %v", err)
	}
	newRow.ID = 0
	if err := db.Create(&newRow).Error; err == nil {
		t.Fatal("duplicate identity accepted")
	}
}

func TestFeedbackMigrationUpgrades0023FreshDatabaseAndRepeatStart(t *testing.T) {
	upgrade := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(upgrade, migrations[:len(migrations)-2]); err != nil {
		t.Fatalf("apply migrations through 0023: %v", err)
	}
	request := models.RequestLog{
		ID: "11111111-1111-4111-8111-111111111111", CompletedAtMS: 1_000,
		AccessKeyID: 1, Protocol: "openai-completions", ClientModel: "model",
		UpstreamModel: "model", ModelConsistency: "not_applicable",
		Status: "success", StatusCode: 200, DurationMs: 10,
		UsageState: "not_applicable", CostState: "not_applicable",
		PricingCompleteness: "not_applicable",
	}
	if err := upgrade.Omit("ResolvedAffinityCredentialID", "FirstAttemptCredentialID", "AffinityHitAssignmentReached", "ThinkingTokens").Create(&request).Error; err != nil {
		t.Fatalf("create pre-feedback request: %v", err)
	}
	attempt := models.RequestLogAttempt{
		RequestID: request.ID, Sequence: 1, CompletedAtMS: 1_000,
		GroupID: 1, GroupName: "group", ChannelID: "openai", CredentialID: 1,
		StatusCode: 502, DurationMs: 5, FailureCategory: "upstream_host_error",
		Action: "retry", ErrorSummary: "provider failed",
	}
	if err := upgrade.Omit(
		"FeedbackStatus", "FeedbackReason", "ProviderFirstResponseMs", "ProviderTokensPerSecond",
	).Create(&attempt).Error; err != nil {
		t.Fatalf("create pre-feedback attempt: %v", err)
	}
	if err := upgrade.Exec(`INSERT INTO usage_attempt_stats (
		bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model,
		attempt_count, failure_count
	) VALUES (0, 1, 'openai', 1, 1, 'model', 1, 1)`).Error; err != nil {
		t.Fatalf("create pre-feedback usage attempt stat: %v", err)
	}
	if err := applyMigrations(upgrade); err != nil {
		t.Fatalf("upgrade database through 0024: %v", err)
	}
	assertFeedbackSchema0024(t, upgrade)
	var preserved models.RequestLogAttempt
	if err := upgrade.First(&preserved, "request_id = ? AND sequence = 1", request.ID).Error; err != nil {
		t.Fatalf("read upgraded attempt: %v", err)
	}
	if preserved.FailureCategory != "upstream_host_error" || preserved.FeedbackStatus != "" ||
		preserved.FeedbackReason != "" || preserved.ProviderFirstResponseMs != nil ||
		preserved.ProviderTokensPerSecond != nil {
		t.Fatalf("upgraded historical attempt = %+v, want unchanged failure and unassessed feedback", preserved)
	}
	var preservedStat models.UsageAttemptStat
	if err := upgrade.Where("model = ?", "model").Take(&preservedStat).Error; err != nil {
		t.Fatalf("read upgraded attempt stat: %v", err)
	}
	if preservedStat.AttemptCount != 1 || preservedStat.FailureCount != 1 ||
		preservedStat.NormalAttemptCount != 0 || preservedStat.SlowAttemptCount != 0 ||
		preservedStat.FaultyAttemptCount != 0 {
		t.Fatalf("upgraded historical attempt stat = %+v, want existing failure and zero feedback counts", preservedStat)
	}
	if err := applyMigrations(upgrade); err != nil {
		t.Fatalf("repeat upgraded migrations: %v", err)
	}

	fresh := openInternalMigrationTestDatabase(t)
	if err := AutoMigrate(fresh); err != nil {
		t.Fatalf("migrate fresh database: %v", err)
	}
	assertFeedbackSchema0024(t, fresh)
	if err := AutoMigrate(fresh); err != nil {
		t.Fatalf("repeat fresh migrations: %v", err)
	}
	validStat := models.UsageAttemptStat{
		BucketStartMS: 0, AccessKeyID: 1, ChannelID: "openai", GroupID: 1,
		CredentialID: 1, Model: "feedback-model", AttemptCount: 2,
		NormalAttemptCount: 1, FaultyAttemptCount: 1,
	}
	if err := fresh.Create(&validStat).Error; err != nil {
		t.Fatalf("create feedback usage attempt stat: %v", err)
	}
	invalidStat := validStat
	invalidStat.ID = 0
	invalidStat.Model = "invalid-feedback-model"
	invalidStat.AttemptCount = 2
	invalidStat.NormalAttemptCount = 1
	invalidStat.SlowAttemptCount = 1
	invalidStat.FaultyAttemptCount = 1
	if err := fresh.Create(&invalidStat).Error; err == nil {
		t.Fatal("usage attempt stat accepted feedback counts greater than attempt_count")
	}
}

func assertFeedbackSchema0024(t *testing.T, db *gorm.DB) {
	t.Helper()
	for _, column := range []string{
		"feedback_status", "feedback_reason", "provider_first_response_ms", "provider_tokens_per_second",
	} {
		if !db.Migrator().HasColumn("request_log_attempts", column) {
			t.Fatalf("request_log_attempts.%s is missing", column)
		}
	}
	for _, table := range []string{"usage_attempt_aggregation_journals", "usage_attempt_stats"} {
		for _, column := range []string{
			"normal_attempt_count", "slow_attempt_count", "faulty_attempt_count",
		} {
			if !db.Migrator().HasColumn(table, column) {
				t.Fatalf("%s.%s is missing", table, column)
			}
		}
	}
}

func TestAgentChangeProposalMigrationSurvivesRealFreshUpgradeAndRepeatStart(t *testing.T) {
	fresh := openInternalMigrationTestDatabase(t)
	if err := AutoMigrate(fresh); err != nil {
		t.Fatalf("fresh AutoMigrate() error = %v", err)
	}
	assertAgentChangeProposalBindingSchema(t, fresh)
	insertAgentChangeProposalBinding(t, fresh, "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222")
	if err := AutoMigrate(fresh); err != nil {
		t.Fatalf("repeat AutoMigrate() error = %v", err)
	}
	assertAgentChangeProposalBindingSchema(t, fresh)
	assertAgentChangeProposalBinding(t, fresh, "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222")

	upgrade := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(upgrade, migrations[:len(migrations)-1]); err != nil {
		t.Fatalf("pre-0021 migration registry error = %v", err)
	}
	if err := applyMigrations(upgrade); err != nil {
		t.Fatalf("upgrade through 0021 error = %v", err)
	}
	assertAgentChangeProposalBindingSchema(t, upgrade)
	insertAgentChangeProposalBinding(t, upgrade, "33333333-3333-4333-8333-333333333333", "44444444-4444-4444-8444-444444444444")
	if err := applyMigrations(upgrade); err != nil {
		t.Fatalf("repeat upgraded migration registry error = %v", err)
	}
	assertAgentChangeProposalBinding(t, upgrade, "33333333-3333-4333-8333-333333333333", "44444444-4444-4444-8444-444444444444")
}

func assertAgentChangeProposalBindingSchema(t *testing.T, db *gorm.DB) {
	t.Helper()
	if !db.Migrator().HasTable("agent_change_proposals") {
		t.Fatal("agent_change_proposals table is missing")
	}
	if !db.Migrator().HasColumn("control_operations", "proposal_id") {
		t.Fatal("control_operations.proposal_id is missing")
	}
	if !db.Migrator().HasIndex("control_operations", "idx_control_operations_proposal_id") {
		t.Fatal("proposal_id unique binding index is missing")
	}
}

func insertAgentChangeProposalBinding(t *testing.T, db *gorm.DB, proposalID, operationID string) {
	t.Helper()
	row := models.ControlOperation{
		OperationID:        operationID,
		IdempotencyKey:     "55555555-5555-4555-8555-555555555555",
		DigestVersion:      1,
		RequestDigest:      bytes.Repeat([]byte{1}, 32),
		OperationKind:      "model_route_schedule_apply",
		ResourceIdentity:   "proposal:" + proposalID,
		ProposalID:         &proposalID,
		CanonicalResult:    []byte(`{"proposal_id":"` + proposalID + `"}`),
		RequiredStages:     models.JSON([]byte(`["db_committed","snapshot_published","completed"]`)),
		LastCompletedStage: "db_committed",
		CreatedAtMS:        1,
		UpdatedAtMS:        1,
	}
	if err := db.Create(&row).Error; err != nil {
		t.Fatalf("insert proposal binding: %v", err)
	}
}

func assertAgentChangeProposalBinding(t *testing.T, db *gorm.DB, proposalID, operationID string) {
	t.Helper()
	var row models.ControlOperation
	if err := db.Where("proposal_id = ?", proposalID).First(&row).Error; err != nil {
		t.Fatalf("load proposal binding: %v", err)
	}
	if row.OperationID != operationID {
		t.Fatalf("proposal binding operation = %q, want %q", row.OperationID, operationID)
	}
}

func TestMigrationRegistryUsesOneOrderedChainForFreshAndExistingDatabases(t *testing.T) {
	entries, calls := testMigrationRegistry()

	fresh := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(fresh, entries); err != nil {
		t.Fatalf("migrate fresh database: %v", err)
	}
	if !reflect.DeepEqual(*calls, []string{"0001_test", "0002_test"}) {
		t.Fatalf("fresh migration calls = %v, want [0001_test 0002_test]", *calls)
	}

	existing := openInternalMigrationTestDatabase(t)
	if err := existing.AutoMigrate(&schemaMigration{}); err != nil {
		t.Fatalf("create existing migration ledger: %v", err)
	}
	if err := existing.Create(&schemaMigration{ID: entries[0].ID}).Error; err != nil {
		t.Fatalf("record existing migration: %v", err)
	}
	*calls = nil
	if err := applyMigrationRegistry(existing, entries); err != nil {
		t.Fatalf("migrate existing database: %v", err)
	}
	if !reflect.DeepEqual(*calls, []string{"0002_test"}) {
		t.Fatalf("existing migration calls = %v, want [0002_test]", *calls)
	}
}

func TestApplyMigrationRegistryRejectsOutOfOrderEntries(t *testing.T) {
	entries, _ := testMigrationRegistry()
	entries[0], entries[1] = entries[1], entries[0]

	err := applyMigrationRegistry(openInternalMigrationTestDatabase(t), entries)
	if err == nil || !strings.Contains(err.Error(), "migration registry entry 1") {
		t.Fatalf("applyMigrationRegistry() error = %v, want out-of-order registry rejection", err)
	}
}

func testMigrationRegistry() ([]migration, *[]string) {
	calls := make([]string, 0, 2)
	entry := func(id string) migration {
		return migration{
			ID: id,
			Up: func(*gorm.DB) error {
				calls = append(calls, id)
				return nil
			},
			Validate: func(*gorm.DB) error { return nil },
		}
	}
	return []migration{entry("0001_test"), entry("0002_test")}, &calls
}

func TestApplyMigrationRegistrySkipsForeignKeyCheckWithoutPendingMigrations(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("applyMigrationRegistry() fresh error = %v", err)
	}
	insertOrphanCredential(t, db)
	if err := validateMigrationForeignKeys(db); err == nil || !strings.Contains(err.Error(), "1 violation(s)") {
		t.Fatalf("validateMigrationForeignKeys() error = %v, want the orphan credential reported as one violation", err)
	}
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("applyMigrationRegistry() repeat error = %v, want no foreign key scan without pending migrations", err)
	}
	var orphans int64
	if err := db.Raw("SELECT COUNT(*) FROM credentials WHERE group_id = ?", 9999).Scan(&orphans).Error; err != nil {
		t.Fatalf("count orphan credentials: %v", err)
	}
	if orphans != 1 {
		t.Fatalf("orphan credential count = %d, want 1", orphans)
	}
}

func TestApplyMigrationRegistryChecksForeignKeysWhenMigrationsArePending(t *testing.T) {
	pending := migrations[len(migrations)-1]
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations[:len(migrations)-1]); err != nil {
		t.Fatalf("applyMigrationRegistry() baseline error = %v", err)
	}
	insertOrphanCredential(t, db)
	err := applyMigrationRegistry(db, migrations)
	if err == nil || !strings.Contains(err.Error(), "validate migration foreign keys: 1 violation(s)") {
		t.Fatalf("applyMigrationRegistry() error = %v, want a foreign key violation before committing %s", err, pending.ID)
	}
	var recorded int64
	if err := db.Table(migrationLedgerTable).Where("id = ?", pending.ID).Count(&recorded).Error; err != nil {
		t.Fatalf("count pending migration ledger row: %v", err)
	}
	if recorded != 0 {
		t.Fatalf("ledger rows for %s = %d, want 0 after the foreign key check aborted the transaction", pending.ID, recorded)
	}
}

func insertOrphanCredential(t *testing.T, db *gorm.DB) {
	t.Helper()
	if err := db.Exec("PRAGMA foreign_keys = OFF").Error; err != nil {
		t.Fatalf("disable foreign keys: %v", err)
	}
	if err := db.Exec(`INSERT INTO credentials (
		group_id, data, fingerprint, identity_fingerprint, secret_version, status, created_at_ms, updated_at_ms
	) VALUES (9999, '{}', 'orphan-fingerprint', '', 1, 'active', 1, 1)`).Error; err != nil {
		t.Fatalf("insert orphan credential: %v", err)
	}
}

func TestGroupSiteInfoMigrationSchema(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	for _, table := range []string{"group_site_configs", "site_announcements"} {
		if !db.Migrator().HasTable(table) {
			t.Errorf("missing %s", table)
		}
		var keys []struct {
			Table    string
			From     string
			To       string
			OnDelete string `gorm:"column:on_delete"`
		}
		if err := db.Raw("PRAGMA foreign_key_list('" + table + "')").Scan(&keys).Error; err != nil {
			t.Fatal(err)
		}
		found := false
		for _, k := range keys {
			if k.Table == "groups" && k.From == "group_id" && k.To == "id" && k.OnDelete == "CASCADE" {
				found = true
			}
		}
		if !found {
			t.Errorf("%s lacks cascade group foreign key: %+v", table, keys)
		}
	}
}
