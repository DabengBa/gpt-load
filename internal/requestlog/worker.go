package requestlog

import (
	"context"
	"fmt"

	"time"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"gpt-load/internal/storage/dbtx"
	"gpt-load/internal/storage/models"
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

// Wide SQLite INSERTs spend disproportionate time binding thousands of
// parameters. Split statements, not the worker batch or its transaction.
const insertBatchSize = 10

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
		CreateInBatches(journals, insertBatchSize).Error; err != nil {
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
		CreateInBatches(journals, insertBatchSize).Error; err != nil {
		return fmt.Errorf("stage usage attempt aggregation journals: %w", err)
	}
	return nil
}
