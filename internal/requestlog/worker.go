package requestlog

import (
	"context"
	"fmt"
	"sort"
	"time"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/pricing"
	"gpt-load/internal/storage/dbtx"
	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

const requestLogTransactionCleanupTimeout = time.Second

type realWorkerTimer struct {
	timer *time.Timer
}

func (timer *realWorkerTimer) C() <-chan time.Time {
	return timer.timer.C
}

func (timer *realWorkerTimer) Stop() bool {
	return timer.timer.Stop()
}

type gormBatchWriter struct {
	db *gorm.DB
}

func (writer *gormBatchWriter) WriteBatch(ctx context.Context, rows []models.RequestLog) error {
	if writer == nil || writer.db == nil {
		return fmt.Errorf("write request log batch: database is nil")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	newRows, err := writer.prepareNewRequestLogRows(ctx, rows)
	if err != nil {
		return err
	}
	if len(newRows) == 0 {
		return dbtx.Run(ctx, writer.db, dbtx.Options{
			Mode:           dbtx.Write,
			CleanupTimeout: requestLogTransactionCleanupTimeout,
			Operation:      "recover usage journals",
		}, func(transaction *gorm.DB) error {
			return recoverPendingUsageJournals(transaction, rows)
		})
	}
	journals, err := buildUsageAggregationJournals(newRows)
	if err != nil {
		return err
	}
	attemptJournals, err := buildUsageAttemptAggregationJournals(newRows)
	if err != nil {
		return err
	}
	return dbtx.Run(ctx, writer.db, dbtx.Options{
		Mode:           dbtx.Write,
		CleanupTimeout: requestLogTransactionCleanupTimeout,
		Operation:      "request log transaction",
	}, func(transaction *gorm.DB) error {
		if err := stageUsageAggregationJournals(transaction, journals); err != nil {
			return err
		}
		if err := stageUsageAttemptAggregationJournals(transaction, attemptJournals); err != nil {
			return err
		}
		if err := writeRequestLogBatch(transaction, newRows); err != nil {
			return err
		}
		return recoverPendingUsageJournals(transaction, rows)
	})
}

func (writer *gormBatchWriter) prepareNewRequestLogRows(
	ctx context.Context,
	rows []models.RequestLog,
) ([]models.RequestLog, error) {
	uniqueRows, ids := uniqueRequestLogRows(rows)
	if len(uniqueRows) == 0 {
		return nil, nil
	}

	var existingIDs []string
	if err := writer.db.WithContext(ctx).
		Model(&models.RequestLog{}).
		Where("id IN ?", ids).
		Pluck("id", &existingIDs).Error; err != nil {
		return nil, fmt.Errorf("query existing request log IDs: %w", err)
	}
	existingSet := make(map[string]struct{}, len(existingIDs))
	for _, id := range existingIDs {
		existingSet[id] = struct{}{}
	}
	newRows := make([]models.RequestLog, 0, len(uniqueRows)-len(existingIDs))
	for _, row := range uniqueRows {
		if _, exists := existingSet[row.ID]; !exists {
			newRows = append(newRows, row)
		}
	}
	return newRows, nil
}

func recoverPendingUsageJournals(tx *gorm.DB, rows []models.RequestLog) error {
	ids := uniqueRequestLogIDs(rows)
	if len(ids) == 0 {
		return nil
	}
	var journals []models.UsageAggregationJournal
	if err := tx.Where("request_id IN ? AND applied = ?", ids, false).Find(&journals).Error; err != nil {
		return fmt.Errorf("query pending usage journals for recovery: %w", err)
	}
	if err := applyUsageJournalBatch(tx, journals); err != nil {
		return err
	}
	var attemptJournals []models.UsageAttemptAggregationJournal
	if err := tx.Where("request_id IN ? AND applied = ?", ids, false).
		Find(&attemptJournals).Error; err != nil {
		return fmt.Errorf("query pending usage attempt journals for recovery: %w", err)
	}
	return applyUsageAttemptJournalBatch(tx, attemptJournals)
}

func uniqueRequestLogRows(rows []models.RequestLog) ([]models.RequestLog, []string) {
	uniqueRows := make([]models.RequestLog, 0, len(rows))
	ids := make([]string, 0, len(rows))
	seen := make(map[string]struct{}, len(rows))
	for _, row := range rows {
		if _, exists := seen[row.ID]; exists {
			continue
		}
		seen[row.ID] = struct{}{}
		uniqueRows = append(uniqueRows, row)
		ids = append(ids, row.ID)
	}
	return uniqueRows, ids
}

func uniqueRequestLogIDs(rows []models.RequestLog) []string {
	ids := make([]string, 0, len(rows))
	seen := make(map[string]struct{}, len(rows))
	for i := range rows {
		id := rows[i].ID
		if _, exists := seen[id]; exists {
			continue
		}
		seen[id] = struct{}{}
		ids = append(ids, id)
	}
	return ids
}

func stageUsageAggregationJournals(
	tx *gorm.DB,
	journals []models.UsageAggregationJournal,
) error {
	if len(journals) == 0 {
		return nil
	}
	if err := tx.Clauses(clause.OnConflict{DoNothing: true}).
		CreateInBatches(journals, batchSize).Error; err != nil {
		return fmt.Errorf("stage usage aggregation journals: %w", err)
	}
	return nil
}

func stageUsageAttemptAggregationJournals(
	tx *gorm.DB,
	journals []models.UsageAttemptAggregationJournal,
) error {
	if len(journals) == 0 {
		return nil
	}
	if err := tx.Clauses(clause.OnConflict{DoNothing: true}).
		CreateInBatches(journals, batchSize).Error; err != nil {
		return fmt.Errorf("stage usage attempt aggregation journals: %w", err)
	}
	return nil
}

type usageStatKey struct {
	BucketStartMS int64
	AccessKeyID   uint
	ChannelID     string
	GroupID       uint
	CredentialID  uint
	Model         string
	ClientModel   string
}

type usageStatDelta struct {
	RequestCount                 int64
	SuccessCount                 int64
	FailureCount                 int64
	UncachedInputTokens          int64
	OutputTokens                 int64
	ThinkingTokens               *int64
	SuccessOutputTokens          int64
	SuccessDurationMsTotal       int64
	SuccessEfficiencySampleCount int64
	CacheReadTokens              int64
	CacheWrite5MTokens           int64
	CacheWrite1HTokens           int64
	CacheWriteUnknownTokens      int64
	EstimatedCostNanoUSD         int64
	DurationMsTotal              int64
	DurationSampleCount          int64
	FirstResponseMsTotal         int64
	FirstResponseSampleCount     int64
	UsageMissingCount            int64
	PartialCount                 int64
	UnpricedRequestCount         int64
	PricingPartialCount          int64
}

func writeRequestLogBatch(tx *gorm.DB, rows []models.RequestLog) error {
	if len(rows) == 0 {
		return nil
	}
	if err := tx.CreateInBatches(rows, batchSize).Error; err != nil {
		return fmt.Errorf("insert request logs: %w", err)
	}
	attemptRows := make([]models.RequestLogAttempt, 0)
	ids := make([]string, 0, len(rows))
	for _, row := range rows {
		ids = append(ids, row.ID)
		attemptRows = append(attemptRows, row.AttemptRows...)
	}
	if len(attemptRows) > 0 {
		if err := tx.CreateInBatches(attemptRows, batchSize).Error; err != nil {
			return fmt.Errorf("insert request log attempts: %w", err)
		}
	}

	var journals []models.UsageAggregationJournal
	if err := tx.Where("request_id IN ? AND applied = ?", ids, false).
		Order("request_id ASC").Find(&journals).Error; err != nil {
		return fmt.Errorf("query current usage journals: %w", err)
	}
	var attemptJournals []models.UsageAttemptAggregationJournal
	if err := tx.Where("request_id IN ? AND applied = ?", ids, false).
		Order("request_id ASC").Order("sequence ASC").Find(&attemptJournals).Error; err != nil {
		return fmt.Errorf("query current usage attempt journals: %w", err)
	}
	if len(attemptRows) > 0 && len(journals) > 0 {
		pendingRequestIDs := make(map[string]struct{}, len(journals))
		for _, journal := range journals {
			pendingRequestIDs[journal.RequestID] = struct{}{}
		}
		pendingAttempts := make([]models.RequestLogAttempt, 0, len(attemptRows))
		for _, attempt := range attemptRows {
			if _, pending := pendingRequestIDs[attempt.RequestID]; pending {
				pendingAttempts = append(pendingAttempts, attempt)
			}
		}
		if err := applyCredentialAttemptStats(tx, pendingAttempts); err != nil {
			return err
		}
	}
	if err := applyUsageJournalBatch(tx, journals); err != nil {
		return err
	}
	return applyUsageAttemptJournalBatch(tx, attemptJournals)
}

type credentialAttemptStatKey struct {
	CredentialID  uint
	BucketStartMS int64
}

type credentialAttemptStatDelta struct {
	SuccessCount int64
	FailureCount int64
}

func applyCredentialAttemptStats(tx *gorm.DB, attempts []models.RequestLogAttempt) error {
	deltas, err := buildCredentialAttemptStatDeltas(attempts)
	if err != nil {
		return err
	}
	if len(deltas) == 0 {
		return nil
	}
	keys := make([]credentialAttemptStatKey, 0, len(deltas))
	credentialSet := make(map[uint]struct{})
	bucketSet := make(map[int64]struct{})
	for key := range deltas {
		keys = append(keys, key)
		credentialSet[key.CredentialID] = struct{}{}
		bucketSet[key.BucketStartMS] = struct{}{}
	}
	sort.Slice(keys, func(left, right int) bool {
		if keys[left].CredentialID != keys[right].CredentialID {
			return keys[left].CredentialID < keys[right].CredentialID
		}
		return keys[left].BucketStartMS < keys[right].BucketStartMS
	})
	credentialIDs := make([]uint, 0, len(credentialSet))
	for credentialID := range credentialSet {
		credentialIDs = append(credentialIDs, credentialID)
	}
	bucketStarts := make([]int64, 0, len(bucketSet))
	for bucketStartMS := range bucketSet {
		bucketStarts = append(bucketStarts, bucketStartMS)
	}

	var existingRows []models.CredentialAttemptStat
	if err := tx.Where("credential_id IN ? AND bucket_start_ms IN ?", credentialIDs, bucketStarts).
		Find(&existingRows).Error; err != nil {
		return fmt.Errorf("query credential attempt stats: %w", err)
	}
	existing := make(map[credentialAttemptStatKey]models.CredentialAttemptStat, len(existingRows))
	for _, row := range existingRows {
		if row.SuccessCount < 0 || row.FailureCount < 0 {
			return fmt.Errorf("query credential attempt stats: corrupt row")
		}
		existing[credentialAttemptStatKey{
			CredentialID: row.CredentialID, BucketStartMS: row.BucketStartMS,
		}] = row
	}

	for _, key := range keys {
		row := existing[key]
		row.CredentialID = key.CredentialID
		row.BucketStartMS = key.BucketStartMS
		delta := deltas[key]
		if err := checkedInt64Add(&row.SuccessCount, delta.SuccessCount, "credential attempt success_count"); err != nil {
			return err
		}
		if err := checkedInt64Add(&row.FailureCount, delta.FailureCount, "credential attempt failure_count"); err != nil {
			return err
		}
		if err := tx.Clauses(clause.OnConflict{
			Columns: []clause.Column{{Name: "credential_id"}, {Name: "bucket_start_ms"}},
			DoUpdates: clause.AssignmentColumns([]string{
				"success_count", "failure_count",
			}),
		}).Create(&row).Error; err != nil {
			return fmt.Errorf("upsert credential attempt stat: %w", err)
		}
	}
	return nil
}

func buildCredentialAttemptStatDeltas(
	attempts []models.RequestLogAttempt,
) (map[credentialAttemptStatKey]credentialAttemptStatDelta, error) {
	deltas := make(map[credentialAttemptStatKey]credentialAttemptStatDelta)
	for _, attempt := range attempts {
		if attempt.CredentialID == 0 {
			return nil, fmt.Errorf("aggregate credential attempt: credential ID is zero")
		}
		if attempt.DispatchState == string(execution.DispatchLocal) {
			continue
		}
		if attempt.FailureCategory == string(telemetry.FailureCategoryDownstreamCancel) {
			continue
		}
		bucketStartMS, err := epochms.AlignDown(
			attempt.CompletedAtMS,
			epochms.MillisecondsPerHour,
		)
		if err != nil {
			return nil, fmt.Errorf("aggregate credential attempt completion time: %w", err)
		}
		key := credentialAttemptStatKey{
			CredentialID: attempt.CredentialID, BucketStartMS: bucketStartMS,
		}
		delta := deltas[key]
		switch telemetry.FailureCategory(attempt.FailureCategory) {
		case telemetry.FailureCategoryOK:
			if err := checkedInt64Add(&delta.SuccessCount, 1, "credential attempt success_count"); err != nil {
				return nil, err
			}
		case telemetry.FailureCategoryRateLimited,
			telemetry.FailureCategoryModelUnavailable,
			telemetry.FailureCategoryInvalidKey,
			telemetry.FailureCategoryAuthenticationRequired,
			telemetry.FailureCategoryBilling,
			telemetry.FailureCategoryUpstreamHost,
			telemetry.FailureCategoryClientError,
			telemetry.FailureCategoryConversionUnsupported,
			telemetry.FailureCategoryAmbiguous:
			if err := checkedInt64Add(&delta.FailureCount, 1, "credential attempt failure_count"); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf(
				"aggregate credential attempt: invalid failure category %q",
				attempt.FailureCategory,
			)
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func applyUsageJournalBatch(
	tx *gorm.DB,
	journals []models.UsageAggregationJournal,
) error {
	if len(journals) == 0 {
		return nil
	}
	deltas, err := buildUsageJournalDeltas(journals)
	if err != nil {
		return err
	}
	keys := sortedUsageStatKeys(deltas)
	existingStats, err := queryExistingUsageStats(tx, keys)
	if err != nil {
		return err
	}

	absolute := make([]models.UsageStat, 0, len(keys))
	for _, key := range keys {
		stat := existingStats[key]
		stat.BucketStartMS = key.BucketStartMS
		stat.AccessKeyID = key.AccessKeyID
		stat.ChannelID = key.ChannelID
		stat.GroupID = key.GroupID
		stat.CredentialID = key.CredentialID
		stat.Model = key.Model
		stat.ClientModel = key.ClientModel
		total, err := checkedUsageStatTotal(stat, deltas[key])
		if err != nil {
			return err
		}
		absolute = append(absolute, total)
	}

	for _, stat := range absolute {
		if err := tx.Clauses(usageStatUpsertClause()).Create(&stat).Error; err != nil {
			return fmt.Errorf("upsert usage stat: %w", err)
		}
	}
	ids := make([]string, 0, len(journals))
	for _, journal := range journals {
		ids = append(ids, journal.RequestID)
	}
	result := tx.Model(&models.UsageAggregationJournal{}).
		Where("request_id IN ? AND applied = ?", ids, false).
		Update("applied", true)
	if result.Error != nil {
		return fmt.Errorf("mark usage journals applied: %w", result.Error)
	}
	if result.RowsAffected != int64(len(ids)) {
		return fmt.Errorf(
			"mark usage journals applied: updated %d of %d rows",
			result.RowsAffected,
			len(ids),
		)
	}
	return nil
}

type usageAttemptStatKey struct {
	BucketStartMS int64
	AccessKeyID   uint
	ChannelID     string
	GroupID       uint
	CredentialID  uint
	Model         string
	ClientModel   string
}

type usageAttemptStatDelta struct {
	AttemptCount       int64
	FailureCount       int64
	NormalAttemptCount int64
	SlowAttemptCount   int64
	FaultyAttemptCount int64
}

func buildUsageAttemptJournalDeltas(
	journals []models.UsageAttemptAggregationJournal,
) (map[usageAttemptStatKey]usageAttemptStatDelta, error) {
	deltas := make(map[usageAttemptStatKey]usageAttemptStatDelta)
	for _, journal := range journals {
		key := usageAttemptStatKey{
			BucketStartMS: journal.BucketStartMS,
			AccessKeyID:   journal.AccessKeyID,
			ChannelID:     journal.ChannelID,
			GroupID:       journal.GroupID,
			CredentialID:  journal.CredentialID,
			Model:         journal.Model,
			ClientModel:   journal.ClientModel,
		}
		delta := deltas[key]
		if err := checkedInt64Add(&delta.AttemptCount, journal.AttemptCount, "attempt_count"); err != nil {
			return nil, err
		}
		if err := checkedInt64Add(&delta.FailureCount, journal.FailureCount, "attempt_failure_count"); err != nil {
			return nil, err
		}
		if err := checkedInt64Add(&delta.NormalAttemptCount, journal.NormalAttemptCount, "normal_attempt_count"); err != nil {
			return nil, err
		}
		if err := checkedInt64Add(&delta.SlowAttemptCount, journal.SlowAttemptCount, "slow_attempt_count"); err != nil {
			return nil, err
		}
		if err := checkedInt64Add(&delta.FaultyAttemptCount, journal.FaultyAttemptCount, "faulty_attempt_count"); err != nil {
			return nil, err
		}
		if err := validateUsageAttemptAggregate(UsageAttemptAggregate{
			AttemptCount: delta.AttemptCount, AttemptFailureCount: delta.FailureCount,
			NormalAttemptCount: delta.NormalAttemptCount, SlowAttemptCount: delta.SlowAttemptCount,
			FaultyAttemptCount: delta.FaultyAttemptCount,
		}); err != nil {
			return nil, fmt.Errorf("aggregate usage attempt journal: %w", err)
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func applyUsageAttemptJournalBatch(
	tx *gorm.DB,
	journals []models.UsageAttemptAggregationJournal,
) error {
	if len(journals) == 0 {
		return nil
	}
	deltas, err := buildUsageAttemptJournalDeltas(journals)
	if err != nil {
		return err
	}
	keys := sortedUsageAttemptStatKeys(deltas)
	existing, err := queryExistingUsageAttemptStats(tx, keys)
	if err != nil {
		return err
	}
	absolute := make([]models.UsageAttemptStat, 0, len(keys))
	for _, key := range keys {
		stat := existing[key]
		stat.BucketStartMS = key.BucketStartMS
		stat.AccessKeyID = key.AccessKeyID
		stat.ChannelID = key.ChannelID
		stat.GroupID = key.GroupID
		stat.CredentialID = key.CredentialID
		stat.Model = key.Model
		stat.ClientModel = key.ClientModel
		var ok bool
		stat.AttemptCount, ok = usage.CheckedAdd(stat.AttemptCount, deltas[key].AttemptCount)
		if !ok {
			return fmt.Errorf("aggregate usage attempt count: checked addition failed")
		}
		stat.FailureCount, ok = usage.CheckedAdd(stat.FailureCount, deltas[key].FailureCount)
		if !ok {
			return fmt.Errorf("aggregate usage attempt failure count: checked addition failed")
		}
		if err := checkedInt64Add(&stat.NormalAttemptCount, deltas[key].NormalAttemptCount, "normal_attempt_count"); err != nil {
			return err
		}
		if err := checkedInt64Add(&stat.SlowAttemptCount, deltas[key].SlowAttemptCount, "slow_attempt_count"); err != nil {
			return err
		}
		if err := checkedInt64Add(&stat.FaultyAttemptCount, deltas[key].FaultyAttemptCount, "faulty_attempt_count"); err != nil {
			return err
		}
		if err := validateUsageAttemptAggregate(UsageAttemptAggregate{
			AttemptCount: stat.AttemptCount, AttemptFailureCount: stat.FailureCount,
			NormalAttemptCount: stat.NormalAttemptCount, SlowAttemptCount: stat.SlowAttemptCount,
			FaultyAttemptCount: stat.FaultyAttemptCount,
		}); err != nil {
			return fmt.Errorf("aggregate usage attempt stat: %w", err)
		}
		absolute = append(absolute, stat)
	}
	for _, stat := range absolute {
		if err := tx.Clauses(usageAttemptStatUpsertClause()).Create(&stat).Error; err != nil {
			return fmt.Errorf("upsert usage attempt stat: %w", err)
		}
	}
	ids := make([]string, 0, len(journals))
	seen := make(map[string]struct{}, len(journals))
	for _, journal := range journals {
		if _, ok := seen[journal.RequestID]; ok {
			continue
		}
		seen[journal.RequestID] = struct{}{}
		ids = append(ids, journal.RequestID)
	}
	result := tx.Model(&models.UsageAttemptAggregationJournal{}).
		Where("request_id IN ? AND applied = ?", ids, false).
		Update("applied", true)
	if result.Error != nil {
		return fmt.Errorf("mark usage attempt journals applied: %w", result.Error)
	}
	if result.RowsAffected != int64(len(journals)) {
		return fmt.Errorf("mark usage attempt journals applied: updated %d of %d rows", result.RowsAffected, len(journals))
	}
	return nil
}

func usageAttemptStatUpsertClause() clause.OnConflict {
	return clause.OnConflict{
		Columns: []clause.Column{
			{Name: "bucket_start_ms"},
			{Name: "access_key_id"},
			{Name: "channel_id"},
			{Name: "group_id"},
			{Name: "credential_id"},
			{Name: "model"},
			{Name: "client_model"},
		},
		DoUpdates: clause.AssignmentColumns([]string{
			"attempt_count", "failure_count", "normal_attempt_count", "slow_attempt_count", "faulty_attempt_count",
		}),
	}
}

func sortedUsageAttemptStatKeys(deltas map[usageAttemptStatKey]usageAttemptStatDelta) []usageAttemptStatKey {
	keys := make([]usageAttemptStatKey, 0, len(deltas))
	for key := range deltas {
		keys = append(keys, key)
	}
	sort.Slice(keys, func(left, right int) bool {
		if keys[left].BucketStartMS != keys[right].BucketStartMS {
			return keys[left].BucketStartMS < keys[right].BucketStartMS
		}
		if keys[left].AccessKeyID != keys[right].AccessKeyID {
			return keys[left].AccessKeyID < keys[right].AccessKeyID
		}
		if keys[left].ChannelID != keys[right].ChannelID {
			return keys[left].ChannelID < keys[right].ChannelID
		}
		if keys[left].GroupID != keys[right].GroupID {
			return keys[left].GroupID < keys[right].GroupID
		}
		if keys[left].CredentialID != keys[right].CredentialID {
			return keys[left].CredentialID < keys[right].CredentialID
		}
		if keys[left].Model != keys[right].Model {
			return keys[left].Model < keys[right].Model
		}
		return keys[left].ClientModel < keys[right].ClientModel
	})
	return keys
}

func queryExistingUsageAttemptStats(
	tx *gorm.DB,
	keys []usageAttemptStatKey,
) (map[usageAttemptStatKey]models.UsageAttemptStat, error) {
	query := tx.Model(&models.UsageAttemptStat{})
	for index, key := range keys {
		condition := "bucket_start_ms = ? AND access_key_id = ? AND channel_id = ? AND group_id = ? AND credential_id = ? AND model = ? AND client_model = ?"
		args := []any{key.BucketStartMS, key.AccessKeyID, key.ChannelID, key.GroupID, key.CredentialID, key.Model, key.ClientModel}
		if index == 0 {
			query = query.Where(condition, args...)
		} else {
			query = query.Or(condition, args...)
		}
	}
	var rows []models.UsageAttemptStat
	if err := query.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query existing usage attempt stats: %w", err)
	}
	existing := make(map[usageAttemptStatKey]models.UsageAttemptStat, len(rows))
	for _, row := range rows {
		existing[usageAttemptStatKey{
			BucketStartMS: row.BucketStartMS,
			AccessKeyID:   row.AccessKeyID,
			ChannelID:     row.ChannelID,
			GroupID:       row.GroupID,
			CredentialID:  row.CredentialID,
			Model:         row.Model,
			ClientModel:   row.ClientModel,
		}] = row
	}
	return existing, nil
}

func usageStatUpsertClause() clause.OnConflict {
	return clause.OnConflict{
		Columns: []clause.Column{
			{Name: "bucket_start_ms"},
			{Name: "access_key_id"},
			{Name: "channel_id"},
			{Name: "group_id"},
			{Name: "credential_id"},
			{Name: "model"},
			{Name: "client_model"},
		},
		DoUpdates: clause.AssignmentColumns([]string{
			"request_count",
			"success_count",
			"failure_count",
			"uncached_input_tokens",
			"output_tokens",
			"thinking_tokens",
			"success_output_tokens",
			"success_duration_ms_total",
			"success_efficiency_sample_count",
			"cache_read_tokens",
			"cache_write_5m_tokens",
			"cache_write_1h_tokens",
			"cache_write_unknown_tokens",
			"estimated_cost_nano_usd",
			"duration_ms_total",
			"duration_sample_count",
			"first_response_ms_total",
			"first_response_sample_count",
			"usage_missing_count",
			"partial_count",
			"unpriced_request_count",
			"pricing_partial_count",
		}),
	}
}

// usageAggregationExcluded excludes local-only rows and legacy control-plane
// probes. ModelTrace challenges are real model requests and therefore remain in
// usage aggregation even though their attribution result is control-plane data.
func usageAggregationExcluded(row models.RequestLog) bool {
	return row.AttemptCount == 0 || row.Operation == string(execution.OperationProbe)
}

func buildUsageAggregationJournals(
	rows []models.RequestLog,
) ([]models.UsageAggregationJournal, error) {
	journals := make([]models.UsageAggregationJournal, 0, len(rows))
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		deltas, err := buildUsageStatDeltas([]models.RequestLog{row})
		if err != nil {
			return nil, err
		}
		if len(deltas) != 1 {
			return nil, fmt.Errorf("build usage journal %q: unexpected delta count", row.ID)
		}
		for key, delta := range deltas {
			journals = append(journals, models.UsageAggregationJournal{
				RequestID:                    row.ID,
				BucketStartMS:                key.BucketStartMS,
				AccessKeyID:                  key.AccessKeyID,
				ChannelID:                    key.ChannelID,
				GroupID:                      key.GroupID,
				CredentialID:                 key.CredentialID,
				Model:                        key.Model,
				ClientModel:                  key.ClientModel,
				RequestCount:                 delta.RequestCount,
				SuccessCount:                 delta.SuccessCount,
				FailureCount:                 delta.FailureCount,
				UncachedInputTokens:          delta.UncachedInputTokens,
				OutputTokens:                 delta.OutputTokens,
				ThinkingTokens:               delta.ThinkingTokens,
				SuccessOutputTokens:          delta.SuccessOutputTokens,
				SuccessDurationMsTotal:       delta.SuccessDurationMsTotal,
				SuccessEfficiencySampleCount: delta.SuccessEfficiencySampleCount,
				CacheReadTokens:              delta.CacheReadTokens,
				CacheWrite5MTokens:           delta.CacheWrite5MTokens,
				CacheWrite1HTokens:           delta.CacheWrite1HTokens,
				CacheWriteUnknownTokens:      delta.CacheWriteUnknownTokens,
				EstimatedCostNanoUSD:         delta.EstimatedCostNanoUSD,
				DurationMsTotal:              delta.DurationMsTotal,
				DurationSampleCount:          delta.DurationSampleCount,
				FirstResponseMsTotal:         delta.FirstResponseMsTotal,
				FirstResponseSampleCount:     delta.FirstResponseSampleCount,
				UsageMissingCount:            delta.UsageMissingCount,
				PartialCount:                 delta.PartialCount,
				UnpricedRequestCount:         delta.UnpricedRequestCount,
				PricingPartialCount:          delta.PricingPartialCount,
			})
		}
	}
	return journals, nil
}

func buildUsageAttemptAggregationJournals(
	rows []models.RequestLog,
) ([]models.UsageAttemptAggregationJournal, error) {
	journals := make([]models.UsageAttemptAggregationJournal, 0)
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		bucketStartMS, err := epochms.AlignDown(
			row.CompletedAtMS,
			epochms.MillisecondsPerHour,
		)
		if err != nil {
			return nil, fmt.Errorf("aggregate request attempt %q completion time: %w", row.ID, err)
		}
		for _, attempt := range row.AttemptRows {
			if attempt.DispatchState == string(execution.DispatchLocal) {
				continue
			}
			if attempt.GroupID == 0 || attempt.CredentialID == 0 {
				return nil, fmt.Errorf("aggregate request attempt %q: route identity is incomplete", row.ID)
			}
			failureCount := int64(0)
			if attempt.FailureCategory != string(telemetry.FailureCategoryOK) {
				failureCount = 1
			}
			feedbackCounts := UsageAttemptAggregate{AttemptCount: 1}
			switch health.FeedbackStatus(attempt.FeedbackStatus) {
			case health.FeedbackStatusUnassessed:
			case health.FeedbackStatusNormal:
				feedbackCounts.NormalAttemptCount = 1
			case health.FeedbackStatusSlow:
				feedbackCounts.SlowAttemptCount = 1
			case health.FeedbackStatusFaulty:
				feedbackCounts.FaultyAttemptCount = 1
			default:
				return nil, fmt.Errorf(
					"aggregate request attempt %q sequence %d: invalid feedback status %q",
					row.ID,
					attempt.Sequence,
					attempt.FeedbackStatus,
				)
			}
			journals = append(journals, models.UsageAttemptAggregationJournal{
				RequestID:          row.ID,
				Sequence:           attempt.Sequence,
				BucketStartMS:      bucketStartMS,
				AccessKeyID:        row.AccessKeyID,
				GroupID:            attempt.GroupID,
				ChannelID:          attempt.ChannelID,
				CredentialID:       attempt.CredentialID,
				Model:              attempt.UpstreamModel,
				ClientModel:        row.ClientModel,
				AttemptCount:       1,
				FailureCount:       failureCount,
				NormalAttemptCount: feedbackCounts.NormalAttemptCount,
				SlowAttemptCount:   feedbackCounts.SlowAttemptCount,
				FaultyAttemptCount: feedbackCounts.FaultyAttemptCount,
			})
		}
	}
	return journals, nil
}

func buildUsageJournalDeltas(
	journals []models.UsageAggregationJournal,
) (map[usageStatKey]usageStatDelta, error) {
	deltas := make(map[usageStatKey]usageStatDelta)
	for _, journal := range journals {
		key := usageStatKey{
			BucketStartMS: journal.BucketStartMS,
			AccessKeyID:   journal.AccessKeyID,
			ChannelID:     journal.ChannelID,
			GroupID:       journal.GroupID,
			CredentialID:  journal.CredentialID,
			Model:         journal.Model,
			ClientModel:   journal.ClientModel,
		}
		delta := deltas[key]
		for _, field := range []struct {
			name   string
			target *int64
			value  int64
		}{
			{name: "request_count", target: &delta.RequestCount, value: journal.RequestCount},
			{name: "success_count", target: &delta.SuccessCount, value: journal.SuccessCount},
			{name: "failure_count", target: &delta.FailureCount, value: journal.FailureCount},
			{name: "uncached_input_tokens", target: &delta.UncachedInputTokens, value: journal.UncachedInputTokens},
			{name: "output_tokens", target: &delta.OutputTokens, value: journal.OutputTokens},
			{name: "success_output_tokens", target: &delta.SuccessOutputTokens, value: journal.SuccessOutputTokens},
			{name: "success_duration_ms_total", target: &delta.SuccessDurationMsTotal, value: journal.SuccessDurationMsTotal},
			{name: "success_efficiency_sample_count", target: &delta.SuccessEfficiencySampleCount, value: journal.SuccessEfficiencySampleCount},
			{name: "cache_read_tokens", target: &delta.CacheReadTokens, value: journal.CacheReadTokens},
			{name: "cache_write_5m_tokens", target: &delta.CacheWrite5MTokens, value: journal.CacheWrite5MTokens},
			{name: "cache_write_1h_tokens", target: &delta.CacheWrite1HTokens, value: journal.CacheWrite1HTokens},
			{name: "cache_write_unknown_tokens", target: &delta.CacheWriteUnknownTokens, value: journal.CacheWriteUnknownTokens},
			{name: "usage_missing_count", target: &delta.UsageMissingCount, value: journal.UsageMissingCount},
			{name: "partial_count", target: &delta.PartialCount, value: journal.PartialCount},
			{name: "unpriced_request_count", target: &delta.UnpricedRequestCount, value: journal.UnpricedRequestCount},
			{name: "pricing_partial_count", target: &delta.PricingPartialCount, value: journal.PricingPartialCount},
			{name: "duration_ms_total", target: &delta.DurationMsTotal, value: journal.DurationMsTotal},
			{name: "duration_sample_count", target: &delta.DurationSampleCount, value: journal.DurationSampleCount},
			{name: "first_response_ms_total", target: &delta.FirstResponseMsTotal, value: journal.FirstResponseMsTotal},
			{name: "first_response_sample_count", target: &delta.FirstResponseSampleCount, value: journal.FirstResponseSampleCount},
		} {
			if err := checkedInt64Add(field.target, field.value, field.name); err != nil {
				return nil, err
			}
		}
		if delta.DurationSampleCount > delta.RequestCount || delta.SuccessEfficiencySampleCount > delta.SuccessCount {
			return nil, fmt.Errorf("aggregate usage journal duration_sample_count exceeds request_count")
		}
		if delta.FirstResponseSampleCount > delta.RequestCount {
			return nil, fmt.Errorf("aggregate usage journal first_response_sample_count exceeds request_count")
		}
		cost, ok := pricing.CheckedAddNanoUSD(
			pricing.NanoUSD(delta.EstimatedCostNanoUSD),
			pricing.NanoUSD(journal.EstimatedCostNanoUSD),
		)
		if !ok {
			return nil, fmt.Errorf(
				"aggregate usage journal estimated_cost_nano_usd: checked addition failed",
			)
		}
		delta.EstimatedCostNanoUSD = int64(cost)
		if err := delta.addThinkingTokens(journal.ThinkingTokens); err != nil {
			return nil, err
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func buildUsageStatDeltas(rows []models.RequestLog) (map[usageStatKey]usageStatDelta, error) {
	deltas := make(map[usageStatKey]usageStatDelta)
	for _, row := range rows {
		if usageAggregationExcluded(row) {
			continue
		}
		bucketStartMS, err := epochms.AlignDown(
			row.CompletedAtMS,
			epochms.MillisecondsPerHour,
		)
		if err != nil {
			return nil, fmt.Errorf("aggregate request log %q completion time: %w", row.ID, err)
		}
		key := usageStatKey{
			BucketStartMS: bucketStartMS,
			AccessKeyID:   row.AccessKeyID,
			ChannelID:     row.ChannelID,
			GroupID:       row.GroupID,
			CredentialID:  row.CredentialID,
			Model:         row.UpstreamModel,
			ClientModel:   row.ClientModel,
		}
		delta := deltas[key]
		if err := delta.addRow(row); err != nil {
			return nil, err
		}
		deltas[key] = delta
	}
	return deltas, nil
}

func (delta *usageStatDelta) addRow(row models.RequestLog) error {
	if err := checkedInt64Add(&delta.RequestCount, 1, "request_count"); err != nil {
		return err
	}
	switch row.Status {
	case string(telemetry.RequestStatusSuccess):
		if err := checkedInt64Add(&delta.SuccessCount, 1, "success_count"); err != nil {
			return err
		}
	case string(telemetry.RequestStatusError),
		string(telemetry.RequestStatusIncomplete),
		string(telemetry.RequestStatusCanceled):
		if err := checkedInt64Add(&delta.FailureCount, 1, "failure_count"); err != nil {
			return err
		}
	default:
		return fmt.Errorf("aggregate request log %q: invalid status %q", row.ID, row.Status)
	}

	if err := checkedInt64Add(&delta.DurationMsTotal, row.DurationMs, "duration_ms_total"); err != nil {
		return err
	}
	if err := checkedInt64Add(&delta.DurationSampleCount, 1, "duration_sample_count"); err != nil {
		return err
	}
	if row.Status == string(telemetry.RequestStatusSuccess) &&
		row.UsageState == string(usage.StateComplete) && row.OutputTokens > 0 && row.DurationMs > 0 {
		if err := checkedInt64Add(&delta.SuccessOutputTokens, row.OutputTokens, "success_output_tokens"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.SuccessDurationMsTotal, row.DurationMs, "success_duration_ms_total"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.SuccessEfficiencySampleCount, 1, "success_efficiency_sample_count"); err != nil {
			return err
		}
	}
	if row.FirstResponseMs != nil {
		if err := checkedInt64Add(&delta.FirstResponseMsTotal, *row.FirstResponseMs, "first_response_ms_total"); err != nil {
			return err
		}
		if err := checkedInt64Add(&delta.FirstResponseSampleCount, 1, "first_response_sample_count"); err != nil {
			return err
		}
	}

	switch row.UsageState {
	case string(usage.StateMissing):
		if err := checkedInt64Add(&delta.UsageMissingCount, 1, "usage_missing_count"); err != nil {
			return err
		}
	case string(usage.StatePartial):
		if err := checkedInt64Add(&delta.PartialCount, 1, "partial_count"); err != nil {
			return err
		}
	case string(usage.StateComplete), string(usage.StateNotApplicable):
	default:
		return fmt.Errorf("aggregate request log %q: invalid usage state %q", row.ID, row.UsageState)
	}
	if (row.UsageState == string(usage.StateComplete) ||
		row.UsageState == string(usage.StatePartial)) &&
		row.CostState == string(pricing.CostStateUnpriced) {
		if err := checkedInt64Add(&delta.UnpricedRequestCount, 1, "unpriced_request_count"); err != nil {
			return err
		}
	}
	if row.CostState == string(pricing.CostStatePriced) &&
		row.PricingCompleteness == string(pricing.CompletenessPartial) {
		if err := checkedInt64Add(&delta.PricingPartialCount, 1, "pricing_partial_count"); err != nil {
			return err
		}
	}
	if err := validatePersistedPricingState(row); err != nil {
		return fmt.Errorf("aggregate request log %q: %w", row.ID, err)
	}

	if row.UsageState != string(usage.StateComplete) &&
		row.UsageState != string(usage.StatePartial) {
		return nil
	}
	if err := delta.addUsageTokens(row); err != nil {
		return err
	}
	if row.CostState != string(pricing.CostStatePriced) {
		return nil
	}
	cost, ok := pricing.CheckedAddNanoUSD(
		pricing.NanoUSD(delta.EstimatedCostNanoUSD),
		pricing.NanoUSD(row.EstimatedCostNanoUSD),
	)
	if !ok {
		return fmt.Errorf("aggregate usage stat estimated_cost_nano_usd: checked addition failed")
	}
	delta.EstimatedCostNanoUSD = int64(cost)
	return nil
}

func (delta *usageStatDelta) addUsageTokens(row models.RequestLog) error {
	for _, field := range []struct {
		name   string
		target *int64
		value  int64
	}{
		{name: "uncached_input_tokens", target: &delta.UncachedInputTokens, value: row.UncachedInputTokens},
		{name: "output_tokens", target: &delta.OutputTokens, value: row.OutputTokens},
		{name: "cache_read_tokens", target: &delta.CacheReadTokens, value: row.CacheReadTokens},
		{name: "cache_write_5m_tokens", target: &delta.CacheWrite5MTokens, value: row.CacheWrite5MTokens},
		{name: "cache_write_1h_tokens", target: &delta.CacheWrite1HTokens, value: row.CacheWrite1HTokens},
		{name: "cache_write_unknown_tokens", target: &delta.CacheWriteUnknownTokens, value: row.CacheWriteUnknownTokens},
	} {
		if err := checkedInt64Add(field.target, field.value, field.name); err != nil {
			return err
		}
	}
	if err := delta.addThinkingTokens(row.ThinkingTokens); err != nil {
		return err
	}
	return nil
}

func (delta *usageStatDelta) addThinkingTokens(value *int64) error {
	if value == nil {
		return nil
	}
	if delta.ThinkingTokens == nil {
		copied := *value
		delta.ThinkingTokens = &copied
		return nil
	}
	added, ok := usage.CheckedAdd(*delta.ThinkingTokens, *value)
	if !ok {
		return fmt.Errorf("aggregate thinking tokens: checked addition failed")
	}
	delta.ThinkingTokens = &added
	return nil
}

func validatePersistedPricingState(row models.RequestLog) error {
	for _, value := range [...]int64{
		row.UncachedInputTokens,
		row.OutputTokens,
		row.CacheReadTokens,
		row.CacheWrite5MTokens,
		row.CacheWrite1HTokens,
		row.CacheWriteUnknownTokens,
	} {
		if value < 0 {
			return fmt.Errorf("negative token value")
		}
	}
	if _, ok := usage.CheckedTotal(usage.Tokens{
		UncachedInput:     row.UncachedInputTokens,
		Output:            row.OutputTokens,
		CacheRead:         row.CacheReadTokens,
		CacheWrite5M:      row.CacheWrite5MTokens,
		CacheWrite1H:      row.CacheWrite1HTokens,
		CacheWriteUnknown: row.CacheWriteUnknownTokens,
	}); !ok {
		return fmt.Errorf("token total overflows int64")
	}
	return validateFrozenPricingState(
		usage.State(row.UsageState),
		pricing.CostState(row.CostState),
		pricing.Completeness(row.PricingCompleteness),
		row.EstimatedCostNanoUSD,
	)
}

func checkedInt64Add(target *int64, value int64, field string) error {
	total, ok := usage.CheckedAdd(*target, value)
	if !ok {
		return fmt.Errorf("aggregate usage stat %s: checked addition failed", field)
	}
	*target = total
	return nil
}

func sortedUsageStatKeys(deltas map[usageStatKey]usageStatDelta) []usageStatKey {
	keys := make([]usageStatKey, 0, len(deltas))
	for key := range deltas {
		keys = append(keys, key)
	}
	sort.Slice(keys, func(left, right int) bool {
		if keys[left].BucketStartMS != keys[right].BucketStartMS {
			return keys[left].BucketStartMS < keys[right].BucketStartMS
		}
		if keys[left].AccessKeyID != keys[right].AccessKeyID {
			return keys[left].AccessKeyID < keys[right].AccessKeyID
		}
		if keys[left].ChannelID != keys[right].ChannelID {
			return keys[left].ChannelID < keys[right].ChannelID
		}
		if keys[left].GroupID != keys[right].GroupID {
			return keys[left].GroupID < keys[right].GroupID
		}
		if keys[left].CredentialID != keys[right].CredentialID {
			return keys[left].CredentialID < keys[right].CredentialID
		}
		if keys[left].Model != keys[right].Model {
			return keys[left].Model < keys[right].Model
		}
		return keys[left].ClientModel < keys[right].ClientModel
	})
	return keys
}

func queryExistingUsageStats(
	tx *gorm.DB,
	keys []usageStatKey,
) (map[usageStatKey]models.UsageStat, error) {
	query := tx.Model(&models.UsageStat{})
	for index, key := range keys {
		if index == 0 {
			query = query.Where(
				"bucket_start_ms = ? AND access_key_id = ? AND channel_id = ? AND group_id = ? AND credential_id = ? AND model = ? AND client_model = ?",
				key.BucketStartMS,
				key.AccessKeyID,
				key.ChannelID,
				key.GroupID,
				key.CredentialID,
				key.Model,
				key.ClientModel,
			)
			continue
		}
		query = query.Or(
			"bucket_start_ms = ? AND access_key_id = ? AND channel_id = ? AND group_id = ? AND credential_id = ? AND model = ? AND client_model = ?",
			key.BucketStartMS,
			key.AccessKeyID,
			key.ChannelID,
			key.GroupID,
			key.CredentialID,
			key.Model,
			key.ClientModel,
		)
	}
	var rows []models.UsageStat
	if err := query.Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query existing usage stats: %w", err)
	}
	existing := make(map[usageStatKey]models.UsageStat, len(rows))
	for _, row := range rows {
		key := usageStatKey{
			BucketStartMS: row.BucketStartMS,
			AccessKeyID:   row.AccessKeyID,
			ChannelID:     row.ChannelID,
			GroupID:       row.GroupID,
			CredentialID:  row.CredentialID,
			Model:         row.Model,
			ClientModel:   row.ClientModel,
		}
		existing[key] = row
	}
	return existing, nil
}

func checkedUsageStatTotal(
	existing models.UsageStat,
	delta usageStatDelta,
) (models.UsageStat, error) {
	if existing.DurationSampleCount > existing.RequestCount ||
		delta.DurationSampleCount > delta.RequestCount ||
		existing.FirstResponseSampleCount > existing.RequestCount ||
		delta.FirstResponseSampleCount > delta.RequestCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat sample count exceeds request_count")
	}
	total := existing
	for _, field := range []struct {
		name  string
		left  int64
		right int64
		set   func(int64)
	}{
		{name: "duration_ms_total", left: existing.DurationMsTotal, right: delta.DurationMsTotal, set: func(value int64) { total.DurationMsTotal = value }},
		{name: "duration_sample_count", left: existing.DurationSampleCount, right: delta.DurationSampleCount, set: func(value int64) { total.DurationSampleCount = value }},
		{name: "first_response_ms_total", left: existing.FirstResponseMsTotal, right: delta.FirstResponseMsTotal, set: func(value int64) { total.FirstResponseMsTotal = value }},
		{name: "first_response_sample_count", left: existing.FirstResponseSampleCount, right: delta.FirstResponseSampleCount, set: func(value int64) { total.FirstResponseSampleCount = value }},
		{name: "request_count", left: existing.RequestCount, right: delta.RequestCount, set: func(value int64) { total.RequestCount = value }},
		{name: "success_count", left: existing.SuccessCount, right: delta.SuccessCount, set: func(value int64) { total.SuccessCount = value }},
		{name: "failure_count", left: existing.FailureCount, right: delta.FailureCount, set: func(value int64) { total.FailureCount = value }},
		{name: "uncached_input_tokens", left: existing.UncachedInputTokens, right: delta.UncachedInputTokens, set: func(value int64) { total.UncachedInputTokens = value }},
		{name: "output_tokens", left: existing.OutputTokens, right: delta.OutputTokens, set: func(value int64) { total.OutputTokens = value }},
		{name: "success_output_tokens", left: existing.SuccessOutputTokens, right: delta.SuccessOutputTokens, set: func(value int64) { total.SuccessOutputTokens = value }},
		{name: "success_duration_ms_total", left: existing.SuccessDurationMsTotal, right: delta.SuccessDurationMsTotal, set: func(value int64) { total.SuccessDurationMsTotal = value }},
		{name: "success_efficiency_sample_count", left: existing.SuccessEfficiencySampleCount, right: delta.SuccessEfficiencySampleCount, set: func(value int64) { total.SuccessEfficiencySampleCount = value }},
		{name: "cache_read_tokens", left: existing.CacheReadTokens, right: delta.CacheReadTokens, set: func(value int64) { total.CacheReadTokens = value }},
		{name: "cache_write_5m_tokens", left: existing.CacheWrite5MTokens, right: delta.CacheWrite5MTokens, set: func(value int64) { total.CacheWrite5MTokens = value }},
		{name: "cache_write_1h_tokens", left: existing.CacheWrite1HTokens, right: delta.CacheWrite1HTokens, set: func(value int64) { total.CacheWrite1HTokens = value }},
		{name: "cache_write_unknown_tokens", left: existing.CacheWriteUnknownTokens, right: delta.CacheWriteUnknownTokens, set: func(value int64) { total.CacheWriteUnknownTokens = value }},
		{name: "usage_missing_count", left: existing.UsageMissingCount, right: delta.UsageMissingCount, set: func(value int64) { total.UsageMissingCount = value }},
		{name: "partial_count", left: existing.PartialCount, right: delta.PartialCount, set: func(value int64) { total.PartialCount = value }},
		{name: "unpriced_request_count", left: existing.UnpricedRequestCount, right: delta.UnpricedRequestCount, set: func(value int64) { total.UnpricedRequestCount = value }},
		{name: "pricing_partial_count", left: existing.PricingPartialCount, right: delta.PricingPartialCount, set: func(value int64) { total.PricingPartialCount = value }},
	} {
		value, ok := usage.CheckedAdd(field.left, field.right)
		if !ok {
			return models.UsageStat{}, fmt.Errorf(
				"calculate absolute usage stat %s: checked addition failed",
				field.name,
			)
		}
		field.set(value)
	}
	cost, ok := pricing.CheckedAddNanoUSD(
		pricing.NanoUSD(existing.EstimatedCostNanoUSD),
		pricing.NanoUSD(delta.EstimatedCostNanoUSD),
	)
	if !ok {
		return models.UsageStat{}, fmt.Errorf(
			"calculate absolute usage stat estimated_cost_nano_usd: checked addition failed",
		)
	}
	total.EstimatedCostNanoUSD = int64(cost)
	if existing.ThinkingTokens == nil && delta.ThinkingTokens == nil {
		total.ThinkingTokens = nil
	} else if existing.ThinkingTokens == nil {
		copied := *delta.ThinkingTokens
		total.ThinkingTokens = &copied
	} else if delta.ThinkingTokens == nil {
		copied := *existing.ThinkingTokens
		total.ThinkingTokens = &copied
	} else {
		added, ok := usage.CheckedAdd(*existing.ThinkingTokens, *delta.ThinkingTokens)
		if !ok {
			return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat thinking tokens: checked addition failed")
		}
		total.ThinkingTokens = &added
	}
	if total.ThinkingTokens != nil && *total.ThinkingTokens > total.OutputTokens {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat thinking tokens exceed output")
	}
	if total.DurationSampleCount > total.RequestCount || total.SuccessEfficiencySampleCount > total.SuccessCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat duration_sample_count exceeds request_count")
	}
	if total.FirstResponseSampleCount > total.RequestCount {
		return models.UsageStat{}, fmt.Errorf("calculate absolute usage stat first_response_sample_count exceeds request_count")
	}
	return total, nil
}

func (service *Service) runWorker(ctx context.Context, done chan<- struct{}) {
	defer close(done)

	for {
		select {
		case <-ctx.Done():
			service.dropUnattempted(nil)
			return
		case <-service.stopRequested:
			service.drain(ctx, nil)
			return
		case <-service.quotaWake:
			if !service.collectAndWrite(ctx, queuedEvent{}, false) {
				return
			}
		case event := <-service.queue:
			if !service.collectAndWrite(ctx, event, true) {
				return
			}
		}
	}
}

func (service *Service) collectAndWrite(ctx context.Context, first queuedEvent, hasFirst bool) bool {
	batch := make([]queuedEvent, 0, batchSize)
	if hasFirst {
		batch = append(batch, first)
	}
	timer := service.timerFactory(flushDelay)

	for len(batch) < batchSize {
		select {
		case <-ctx.Done():
			timer.Stop()
			service.dropUnattempted(batch)
			return false
		case <-service.stopRequested:
			timer.Stop()
			service.drain(ctx, batch)
			return false
		case event := <-service.queue:
			batch = append(batch, event)
		case <-service.quotaWake:
		case <-timer.C():
			service.writeBatch(ctx, batch)
			return true
		}
	}

	timer.Stop()
	if ctx.Err() != nil {
		service.dropUnattempted(batch)
		return false
	}
	service.writeBatch(ctx, batch)
	return true
}

func (service *Service) drain(ctx context.Context, batch []queuedEvent) {
	for {
		if ctx.Err() != nil {
			service.dropUnattempted(batch)
			return
		}
		if len(batch) == batchSize {
			service.writeBatch(ctx, batch)
			batch = nil
			continue
		}

		select {
		case event := <-service.queue:
			batch = append(batch, event)
		default:
			if len(batch) > 0 || service.accessQuota != nil {
				if err := service.writeBatch(ctx, batch); err != nil {
					service.recordFinalQuotaCheckpointFailure(err)
					return
				}
			}
			for service.accessQuota != nil && service.quotaWriter != nil &&
				len(service.accessQuota.DirtySnapshots(1)) > 0 {
				if ctx.Err() != nil {
					return
				}
				if err := service.flushAccessQuotaCheckpoints(ctx); err != nil {
					service.recordFinalQuotaCheckpointFailure(err)
					return
				}
			}
			return
		}
	}
}

func (service *Service) writeBatch(ctx context.Context, events []queuedEvent) error {
	rows := make([]models.RequestLog, 0, len(events))
	projectionFailures := 0
	for _, event := range events {
		row, err := mapEvent(service.redactor, event.Event)
		if err != nil {
			projectionFailures++
			continue
		}
		rows = append(rows, row)
	}
	if projectionFailures > 0 {
		service.recordPersistFailure("projection_failure", projectionFailures)
	}
	if len(rows) > 0 {
		if err := service.writer.WriteBatch(ctx, rows); err != nil {
			service.recordPersistFailure("write_failure", len(rows))
		} else {
			service.persistedTotal.Add(uint64(len(rows)))
		}
	}
	err := service.flushAccessQuotaCheckpoints(ctx)
	return err
}

func (service *Service) flushAccessQuotaCheckpoints(ctx context.Context) error {
	if service == nil || service.accessQuota == nil || service.quotaWriter == nil {
		return nil
	}
	snapshots := service.accessQuota.DirtySnapshots(batchSize)
	if len(snapshots) == 0 {
		service.accessQuotaCheckpointDegraded.Store(false)
		return nil
	}
	if err := service.quotaWriter.WriteSnapshots(ctx, snapshots); err != nil {
		service.accessQuotaCheckpointDegraded.Store(true)
		service.recordAccessQuotaCheckpointFailure()
		service.wakeAccessQuotaCheckpoint()
		return err
	}
	for _, snapshot := range snapshots {
		service.accessQuota.Ack(
			snapshot.AccessKeyID,
			snapshot.RuleID,
			snapshot.RuleRevision,
			snapshot.SnapshotVersion,
		)
	}
	if len(service.accessQuota.DirtySnapshots(1)) > 0 {
		service.wakeAccessQuotaCheckpoint()
	} else {
		service.accessQuotaCheckpointDegraded.Store(false)
	}
	return nil
}

func (service *Service) recordPersistFailure(reason string, count int) {
	service.writeFailureTotal.Add(1)
	service.droppedPersistFailedTotal.Add(uint64(count))
	service.statsMu.Lock()
	service.lastWriteFailureAt = service.now().UTC()
	service.statsMu.Unlock()
	service.warn(reason, count)
}

func (service *Service) recordAccessQuotaCheckpointFailure() {
	service.accessQuotaCheckpointWriteFailureTotal.Add(1)
	service.statsMu.Lock()
	service.lastAccessQuotaCheckpointWriteFailureAt = service.now().UTC()
	service.statsMu.Unlock()
	service.warn("access_quota_checkpoint_write_failure", 0)
}

func (service *Service) dropUnattempted(batch []queuedEvent) {
	dropped := uint64(len(batch))
	for {
		select {
		case <-service.queue:
			dropped++
		default:
			service.droppedShutdownTotal.Add(dropped)
			return
		}
	}
}
