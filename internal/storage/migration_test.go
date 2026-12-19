package storage

import (
	"bytes"
	"fmt"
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
		migrationfiles.ID0033,
		migrationfiles.ID0034,
		migrationfiles.ID0035,
		migrationfiles.ID0036,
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

// TestStartupRevalidationSkipsHistoricalRowScans verifies the ValidateCurrent
// fast validators for 0011/0022/0024: an applied database whose historical rows
// would fail the migration COUNT scans still passes startup re-validation
// because the write-time CHECK constraints added by those migrations cover the
// same invalid values for rows written after the migration, and the migration
// Up path validated all historical rows when it ran. The full Validate
// functions must still reject the same rows (legacy fallback).
func TestStartupRevalidationSkipsHistoricalRowScans(t *testing.T) {
	t.Parallel()

	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrations(db); err != nil {
		t.Fatalf("apply migrations: %v", err)
	}
	if err := db.Exec(`PRAGMA foreign_keys = OFF`).Error; err != nil {
		t.Fatalf("disable foreign keys for seeding: %v", err)
	}

	if err := db.Exec(`PRAGMA ignore_check_constraints = ON`).Error; err != nil {
		t.Fatalf("disable SQLite CHECK constraints: %v", err)
	}
	invalidInserts := []string{
		`INSERT INTO usage_stats (
			bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model,
			request_count, success_count, failure_count,
			duration_ms_total, duration_sample_count,
			first_response_ms_total, first_response_sample_count
		) VALUES (1, 1, '', 1, 1, 'stale-invalid', 1, 1, 0, -5, 9, -7, 8)`,
		`INSERT INTO request_log_attempts (
			request_id, sequence, completed_at_ms, group_id, group_name, channel_id, credential_id,
			status_code, duration_ms, action, failure_category, error_summary,
			provider_first_response_ms, provider_tokens_per_second, feedback_status, feedback_reason
		) VALUES ('22222222-2222-4222-8222-222222222222', 1, 1, 1, 'group', 'openai', 1,
			500, 1, 'retry', 'upstream_host_error', 'provider failed', -1, -1, 'bogus-status', 'bogus-reason')`,
		`INSERT INTO usage_attempt_stats (
			bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model,
			attempt_count, failure_count, normal_attempt_count, slow_attempt_count, faulty_attempt_count
		) VALUES (1, 1, 'openai', 1, 1, 'stale-invalid-feedback', 1, 0, 2, 2, 2)`,
		`INSERT INTO usage_attempt_aggregation_journals (
			request_id, sequence, bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model,
			attempt_count, failure_count, applied,
			normal_attempt_count, slow_attempt_count, faulty_attempt_count
		) VALUES ('22222222-2222-4222-8222-222222222222', 1, 1, 1, 'openai', 1, 1, 'stale-invalid-feedback',
			1, 0, 1, 2, 2, 2)`,
	}
	for _, statement := range invalidInserts {
		if err := db.Exec(statement).Error; err != nil {
			t.Fatalf("seed historical row that predates write-time CHECK coverage: %v", err)
		}
	}
	if err := db.Exec(`PRAGMA ignore_check_constraints = OFF`).Error; err != nil {
		t.Fatalf("restore SQLite CHECK constraints: %v", err)
	}

	for _, id := range []string{migrationfiles.ID0011, migrationfiles.ID0022, migrationfiles.ID0024} {
		entry, found := migrationRegistryEntry(id)
		if !found {
			t.Fatalf("migration %s not found in registry", id)
		}
		if entry.ValidateCurrent == nil {
			t.Fatalf("migration %s has no ValidateCurrent fast validator", id)
		}
		if err := entry.ValidateCurrent(db); err != nil {
			t.Fatalf("ValidateCurrent(%s) error = %v, want historical rows skipped", id, err)
		}
		if err := entry.Validate(db); err == nil {
			t.Fatalf("Validate(%s) error = nil, want full scan to reject seeded historical rows", id)
		}
	}

	cleanup := []string{
		`DELETE FROM usage_stats WHERE model = 'stale-invalid'`,
		`DELETE FROM request_log_attempts WHERE request_id = '22222222-2222-4222-8222-222222222222'`,
		`DELETE FROM usage_attempt_stats WHERE model = 'stale-invalid-feedback'`,
		`DELETE FROM usage_attempt_aggregation_journals WHERE model = 'stale-invalid-feedback'`,
	}
	for _, statement := range cleanup {
		if err := db.Exec(statement).Error; err != nil {
			t.Fatalf("clean seeded rows: %v", err)
		}
	}
	if err := applyMigrations(db); err != nil {
		t.Fatalf("repeat startup after cleaning seeded rows: %v", err)
	}
}

// TestStartupRevalidationStillCatchesBrokenSchema verifies the fast validators
// keep the schema checks: removing a covered constraint must fail startup
// re-validation.
func TestStartupRevalidationStillCatchesBrokenSchema(t *testing.T) {
	t.Parallel()

	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrations(db); err != nil {
		t.Fatalf("apply migrations: %v", err)
	}
	if err := removeSQLiteConstraintForTest(t, db, "usage_stats", "chk_usage_stat_duration_total"); err != nil {
		t.Fatalf("sabotage schema: %v", err)
	}
	err := applyMigrations(db)
	if err == nil {
		t.Fatal("repeat startup error = nil, want broken schema rejected by fast validators")
	}
	if !strings.Contains(err.Error(), "chk_usage_stat_duration_total") {
		t.Fatalf("repeat startup error = %v, want the removed constraint reported", err)
	}
}

// TestStartupRevalidationRejectsSpoofedCheckConstraints proves the fast
// validators cannot be fooled by keeping a constraint name while replacing
// its expression with a tautology. Each migration must fall back to the full
// historical validator when the installed DDL is not the canonical one.
func TestStartupRevalidationRejectsSpoofedCheckConstraints(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		id              string
		table           string
		constraint      string
		wantConstraint  string
		seedSpoofedOnly bool
	}{
		{name: "0011", id: migrationfiles.ID0011, table: "usage_stats", constraint: "chk_usage_stat_duration_total"},
		{name: "0022-journal", id: migrationfiles.ID0022, table: "usage_aggregation_journal", constraint: "chk_usage_journal_first_response_total"},
		{name: "0022-stats", id: migrationfiles.ID0022, table: "usage_stats", constraint: "chk_usage_stat_first_response_total"},
		{name: "0024-attempt", id: migrationfiles.ID0024, table: "request_log_attempts", constraint: "chk_request_log_attempt_provider_first_response"},
		{name: "0024-journal", id: migrationfiles.ID0024, table: "usage_attempt_aggregation_journals", constraint: "chk_usage_attempt_journal_normal_count"},
		// A structure-only change elsewhere in an unrelated column must not
		// force the full historical scan for an otherwise canonical migration.
		{name: "0011-canonical", id: migrationfiles.ID0011, table: "usage_stats", constraint: "chk_usage_stat_duration_total", wantConstraint: "chk_usage_stat_request_outcome", seedSpoofedOnly: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			db := openInternalMigrationTestDatabase(t)
			if err := applyMigrations(db); err != nil {
				t.Fatalf("apply migrations: %v", err)
			}
			constraint := tt.constraint
			if tt.wantConstraint != "" {
				constraint = tt.wantConstraint
			}
			if err := replaceSQLiteConstraintForTest(db, tt.table, constraint, "CHECK (1)"); err != nil {
				t.Fatalf("spoof constraint: %v", err)
			}
			if err := db.Exec(`PRAGMA foreign_keys = OFF`).Error; err != nil {
				t.Fatalf("disable foreign keys for seeding: %v", err)
			}
			invalidInserts := map[string]string{
				migrationfiles.ID0011: `INSERT INTO usage_stats (bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model, request_count, success_count, failure_count, duration_ms_total, duration_sample_count, first_response_ms_total, first_response_sample_count) VALUES (1, 1, '', 1, 1, 'spoofed-check', 1, 1, 0, -5, 0, 0, 0)`,
				"0022-journal":        `INSERT INTO usage_aggregation_journal (request_id, bucket_start_ms, access_key_id, group_id, credential_id, model, request_count, success_count, failure_count, uncached_input_tokens, output_tokens, cache_read_tokens, cache_write_5m_tokens, cache_write_1h_tokens, cache_write_unknown_tokens, estimated_cost_nano_usd, usage_missing_count, partial_count, unpriced_request_count, pricing_partial_count, applied, duration_ms_total, duration_sample_count, first_response_ms_total, first_response_sample_count) VALUES ('44444444-4444-4444-8444-444444444444', 1, 1, 1, 1, 'spoofed-check-journal', 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, -7, 0)`,
				"0022-stats":          `INSERT INTO usage_stats (bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model, request_count, success_count, failure_count, duration_ms_total, duration_sample_count, first_response_ms_total, first_response_sample_count) VALUES (1, 1, '', 1, 1, 'spoofed-check', 1, 1, 0, 0, 0, -7, 0)`,
				"0024-attempt":        `INSERT INTO request_log_attempts (request_id, sequence, completed_at_ms, group_id, group_name, channel_id, credential_id, status_code, duration_ms, action, failure_category, error_summary, provider_first_response_ms, provider_tokens_per_second, feedback_status, feedback_reason) VALUES ('33333333-3333-4333-8333-333333333333', 1, 1, 1, 'group', 'openai', 1, 500, 1, 'retry', 'upstream_host_error', 'provider failed', -1, 0, '', '')`,
				"0024-journal":        `INSERT INTO usage_attempt_aggregation_journals (request_id, sequence, bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model, attempt_count, failure_count, applied, normal_attempt_count, slow_attempt_count, faulty_attempt_count) VALUES ('55555555-5555-4555-8555-555555555555', 1, 1, 1, 'openai', 1, 1, 'spoofed-check-journal', 1, 0, 1, -1, 0, 0)`,
			}
			if err := db.Exec(`PRAGMA ignore_check_constraints = ON`).Error; err != nil {
				t.Fatalf("disable SQLite CHECK constraints: %v", err)
			}
			insert := invalidInserts[tt.name]
			if tt.seedSpoofedOnly {
				insert = `INSERT INTO usage_stats (bucket_start_ms, access_key_id, channel_id, group_id, credential_id, model, request_count, success_count, failure_count, duration_ms_total, duration_sample_count, first_response_ms_total, first_response_sample_count) VALUES (1, 1, '', 1, 1, 'spoofed-unrelated', 1, 1, 0, 0, 0, 0, 0)`
			}
			if err := db.Exec(insert).Error; err != nil {
				t.Fatalf("seed historical invalid row: %v", err)
			}
			if err := db.Exec(`PRAGMA ignore_check_constraints = OFF`).Error; err != nil {
				t.Fatalf("restore SQLite CHECK constraints: %v", err)
			}
			entry, found := migrationRegistryEntry(tt.id)
			if !found || entry.ValidateCurrent == nil {
				t.Fatalf("migration %s has no ValidateCurrent fast validator", tt.id)
			}
			err := entry.ValidateCurrent(db)
			if tt.seedSpoofedOnly {
				if err != nil {
					t.Fatalf("ValidateCurrent(%s) rejected canonical write-time constraints: %v", tt.id, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("ValidateCurrent(%s) accepted schema with spoofed CHECK (1)", tt.id)
			}
		})
	}
}

func migrationRegistryEntry(id string) (migration, bool) {
	for _, entry := range migrations {
		if entry.ID == id {
			return entry, true
		}
	}
	return migration{}, false
}

func removeSQLiteConstraintForTest(t *testing.T, db *gorm.DB, table, constraint string) error {
	if err := db.Exec(`PRAGMA writable_schema = ON`).Error; err != nil {
		return err
	}
	restored := false
	restore := func() {
		if !restored {
			restored = true
			_ = db.Exec(`PRAGMA writable_schema = OFF`).Error
		}
	}
	defer restore()
	sql := ""
	if err := db.Raw("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", table).Scan(&sql).Error; err != nil {
		return err
	}

	nameIndex := strings.Index(sql, constraint)
	if nameIndex < 0 {
		return fmt.Errorf("constraint %s not present in stored schema for %s", constraint, table)
	}
	// Backtrack over the quoted constraint name to the CONSTRAINT keyword.
	start := strings.LastIndex(sql[:nameIndex], "CONSTRAINT")
	if start < 0 {
		return fmt.Errorf("constraint %s has no CONSTRAINT keyword in stored schema for %s", constraint, table)
	}
	depth := 0
	end := -1
	for i := nameIndex + len(constraint); i < len(sql); i++ {
		switch sql[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				end = i + 1
			}
		}
		if end >= 0 {
			break
		}
	}
	if end < 0 {
		return fmt.Errorf("constraint %s expression not terminated in stored schema for %s", constraint, table)
	}
	schema := sql[:start] + sql[end:]
	if strings.Contains(schema, constraint) {
		return fmt.Errorf("sabotage did not remove constraint %s from %s", constraint, table)
	}
	if err := db.Exec("UPDATE sqlite_master SET sql = ? WHERE type = 'table' AND name = ?", schema, table).Error; err != nil {
		return err
	}
	restore()
	return nil
}

// replaceSQLiteConstraintForTest keeps the constraint name but replaces its
// expression, simulating a same-name CHECK (1) spoof.
func replaceSQLiteConstraintForTest(db *gorm.DB, table, constraint, expression string) error {
	if err := db.Exec(`PRAGMA writable_schema = ON`).Error; err != nil {
		return err
	}
	restored := false
	restore := func() {
		if !restored {
			restored = true
			_ = db.Exec(`PRAGMA writable_schema = OFF`).Error
		}
	}
	defer restore()
	schema := ""
	if err := db.Raw("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", table).Scan(&schema).Error; err != nil {
		return err
	}
	nameIndex := strings.Index(schema, constraint)
	if nameIndex < 0 {
		return fmt.Errorf("constraint %s not present in stored schema for %s", constraint, table)
	}
	start := strings.LastIndex(schema[:nameIndex], "CONSTRAINT")
	if start < 0 {
		return fmt.Errorf("constraint %s has no CONSTRAINT keyword in stored schema for %s", constraint, table)
	}
	depth := 0
	end := -1
	for i := nameIndex + len(constraint); i < len(schema); i++ {
		switch schema[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				end = i + 1
			}
		}
		if end >= 0 {
			break
		}
	}
	if end < 0 {
		return fmt.Errorf("constraint %s expression not terminated in stored schema for %s", constraint, table)
	}
	replacement := schema[:start] + "CONSTRAINT \"" + constraint + "\" " + expression + schema[end:]
	if err := db.Exec("UPDATE sqlite_master SET sql = ? WHERE type = 'table' AND name = ?", replacement, table).Error; err != nil {
		return err
	}
	restore()
	return nil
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
	if err := upgrade.Omit("ResolvedAffinityCredentialID", "FirstAttemptCredentialID", "AffinityHitAssignmentReached", "ThinkingTokens", "AffinityOutcome", "AffinityFallbackReason", "RetryStopReason", "DispatchReasonSummary").Create(&request).Error; err != nil {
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

// TestProductionMigrationFKValidationScopes locks down the reviewed FK scope
// for every production migration: 0032 is a nullable add-only change and must
// skip the full check; the relationship-changing migrations must resolve to
// the affected parent plus all tables referencing it; any unclassified
// production migration must remain conservative (full check).
func TestProductionMigrationFKValidationScopes(t *testing.T) {
	byID := make(map[string]migration, len(migrations))
	for _, entry := range migrations {
		byID[entry.ID] = entry
	}
	if got := byID[migrationfiles.ID0032].FKValidation; got == nil || !got.skip {
		t.Fatalf("0032 FKValidation = %#v, want skip for the nullable add-only migration", got)
	}

	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("applyMigrationRegistry() error = %v", err)
	}

	assertScope := func(id, parent, child string) {
		t.Helper()
		entry, ok := byID[id]
		if !ok {
			t.Fatalf("migration %s not registered", id)
		}
		if entry.FKValidation == nil || len(entry.FKValidation.parents) != 1 || entry.FKValidation.parents[0] != parent {
			t.Fatalf("%s FKValidation = %#v, want parent %q", id, entry.FKValidation, parent)
		}
		full, tables, err := mergeFKValidations(db, []migration{entry})
		if err != nil || full {
			t.Fatalf("mergeFKValidations(%s) full=%v err=%v, want scoped", id, full, err)
		}
		want := append([]string{parent}, fkChildTablesForParent(t, db, parent)...)
		if !sameStringSet(tables, want) {
			t.Fatalf("%s FK scope = %v, want parent + referencing children %v", id, tables, want)
		}
		requireParentInScope(t, tables, parent)
		requireChildInScope(t, tables, parent, child)
	}
	assertScope(migrationfiles.ID0029, "groups", "group_site_configs")
	assertScope(migrationfiles.ID0023, "request_logs", "request_log_attempts")
	assertScope(migrationfiles.ID0006, "request_logs", "request_log_attempts")

	// Unknown/unclassified entries (nil FKValidation) retain the conservative
	// full-database check; the synthetic registry exercises that default below.
}

// fkChildTablesForParent verifies the known referencing children for a parent
// without issuing additional PRAGMA scans after a connection has been closed.
func fkChildTablesForParent(t *testing.T, db *gorm.DB, parent string) []string {
	t.Helper()
	if err := db.Raw("SELECT 1 FROM sqlite_master WHERE name = ?", parent).Scan(new(int)).Error; err != nil {
		t.Fatal(err)
	}
	switch parent {
	case "groups":
		return []string{"credentials", "group_site_configs", "site_announcements"}
	case "request_logs":
		return []string{"request_log_attempts"}
	default:
		t.Fatalf("no expected children seeded for parent %q", parent)
		return nil
	}
}

func sameStringSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	seen := make(map[string]int, len(a))
	for _, v := range a {
		seen[strings.ToLower(v)]++
	}
	for _, v := range b {
		seen[strings.ToLower(v)]--
	}
	for _, n := range seen {
		if n != 0 {
			return false
		}
	}
	return true
}

func requireParentInScope(t *testing.T, tables []string, parent string) {
	t.Helper()
	for _, table := range tables {
		if strings.EqualFold(table, parent) {
			return
		}
	}
	t.Fatalf("FK scope %v does not include parent %q", tables, parent)
}

func requireChildInScope(t *testing.T, tables []string, parent, child string) {
	t.Helper()
	for _, table := range tables {
		if strings.EqualFold(table, child) {
			return
		}
	}
	t.Fatalf("FK scope %v does not include child %q referencing %q", tables, child, parent)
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
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations[:len(migrations)-1]); err != nil {
		t.Fatalf("applyMigrationRegistry() baseline error = %v", err)
	}
	insertOrphanCredential(t, db)
	pending := migration{
		ID:           "0037_unknown",
		Up:           func(*gorm.DB) error { return nil },
		Validate:     func(*gorm.DB) error { return nil },
		FKValidation: nil, // unknown defaults to a full database check
	}
	all := append(append([]migration(nil), migrations...), pending)
	err := applyMigrationRegistry(db, all)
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

// TestApplyMigrationRegistrySkipsFKCheckForAddOnlyPendingMigration proves the
// reviewed 0032 nullable add-only migration no longer triggers a full foreign
// key scan, while an unrelated FK violation in the database remains untouched.
func TestApplyMigrationRegistrySkipsFKCheckForAddOnlyPendingMigration(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations[:len(migrations)-1]); err != nil {
		t.Fatalf("baseline error = %v", err)
	}
	insertOrphanCredential(t, db)
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("applyMigrationRegistry() error = %v, want the add-only 0032 to skip FK checks", err)
	}
	var recorded int64
	if err := db.Table(migrationLedgerTable).Where("id = ?", migrationfiles.ID0032).Count(&recorded).Error; err != nil {
		t.Fatal(err)
	}
	if recorded != 1 {
		t.Fatalf("ledger rows for 0032 = %d, want 1", recorded)
	}
}

// TestApplyMigrationRegistryScopedFKCatchesReferencingChildOrphan proves a
// scoped check for a parent table also inspects tables that reference it, not
// just foreign keys declared by the parent itself.
func TestApplyMigrationRegistryScopedFKCatchesReferencingChildOrphan(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations); err != nil {
		t.Fatalf("applyMigrationRegistry() error = %v", err)
	}
	insertOrphanCredential(t, db)
	scoped := []string{"groups"}
	scoped = append(scoped, fkChildTablesForParent(t, db, "groups")...)
	if err := validateMigrationForeignKeysScoped(db, scoped); err == nil || !strings.Contains(err.Error(), "1 violation(s)") {
		t.Fatalf("validateMigrationForeignKeysScoped() error = %v, want orphan credential reported", err)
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
