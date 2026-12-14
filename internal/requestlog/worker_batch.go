package requestlog

import (
	"fmt"
	"sort"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"gpt-load/internal/execution"

	"gpt-load/internal/platform/epochms"

	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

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
	if err := tx.CreateInBatches(rows, insertBatchSize).Error; err != nil {
		return fmt.Errorf("insert request logs: %w", err)
	}
	attemptRows := make([]models.RequestLogAttempt, 0)
	ids := make([]string, 0, len(rows))
	for _, row := range rows {
		ids = append(ids, row.ID)
		attemptRows = append(attemptRows, row.AttemptRows...)
	}
	if len(attemptRows) > 0 {
		if err := tx.CreateInBatches(attemptRows, insertBatchSize).Error; err != nil {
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
