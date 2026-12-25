//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/storage/dbtx"
	"gpt-load/internal/storage/models"
)

const (
	capacityEvictBatchSessions = 16
	capacityEvictBatchBytes    = 8 << 20
	capacityTargetPercent      = 90
	vacuumFreeBatchBytes       = 4 << 20
	vacuumFreeMinBytes         = 64 << 20
	chunkDeleteBatch           = 128
)

// maintenanceStats is the internal, non-wire projection of store pressure.
// Health keeps its existing wire fields; these extra counters are internal
// only (see HealthStats on Runtime).
type maintenanceStats struct {
	StorageBytes      int64
	FileBytes         int64
	WALBytes          int64
	FreelistBytes     int64
	PageSize          int64
	PageCount         int64
	FreelistCount     int64
	PendingBytes      int64
	EvictableSessions int64
}

type pragmaRow struct {
	PageCount     int64
	FreelistCount int64
	PageSize      int64
}

func (s *Store) pendingBytes() int64 {
	if s == nil || s.budget == nil {
		return 0
	}
	return s.budget.Pending()
}

func (s *Store) dbPath() string {
	if s == nil || s.db == nil {
		return ""
	}
	var rows []struct {
		Seq  int
		Name string
		File string
	}
	if err := s.db.Raw("PRAGMA database_list").Scan(&rows).Error; err != nil {
		return ""
	}
	for _, row := range rows {
		if row.Name == "main" {
			return row.File
		}
	}
	return ""
}

func fileSize(path string) int64 {
	if path == "" {
		return 0
	}
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return info.Size()
}

func (s *Store) rawStats(ctx context.Context) (pragmaRow, error) {
	var row pragmaRow
	err := s.readContext(ctx, "read capture database size", func(tx *gorm.DB) error {
		if err := tx.Raw("PRAGMA page_count").Scan(&row.PageCount).Error; err != nil {
			return err
		}
		if err := tx.Raw("PRAGMA freelist_count").Scan(&row.FreelistCount).Error; err != nil {
			return err
		}
		if err := tx.Raw("PRAGMA page_size").Scan(&row.PageSize).Error; err != nil {
			return err
		}
		return nil
	})
	return row, err
}

func storageBytes(p pragmaRow) int64 {
	effective := p.PageCount - p.FreelistCount
	if effective < 0 {
		effective = 0
	}
	return effective * p.PageSize
}

func (s *Store) maintenanceStats(ctx context.Context) (maintenanceStats, error) {
	if s == nil || s.db == nil {
		return maintenanceStats{}, errors.New("debug capture database is required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	p, err := s.rawStats(ctx)
	if err != nil {
		return maintenanceStats{}, fmt.Errorf("read capture storage stats: %w", err)
	}
	path := s.dbPath()
	var evictable int64
	nowMS := s.now().UTC().UnixMilli()
	if err := s.readContext(ctx, "count evictable debug captures", func(tx *gorm.DB) error {
		return tx.Model(&models.DebugCapture{}).
			Where("expires_at_ms > ? AND state IN ?", nowMS, []string{string(StateCompleted), string(StateFailed), string(StateExpired)}).
			Count(&evictable).Error
	}); err != nil {
		return maintenanceStats{}, fmt.Errorf("count evictable debug captures: %w", err)
	}
	return maintenanceStats{
		StorageBytes:      storageBytes(p),
		FileBytes:         fileSize(path),
		WALBytes:          fileSize(path + "-wal"),
		FreelistBytes:     p.FreelistCount * p.PageSize,
		PageSize:          p.PageSize,
		PageCount:         p.PageCount,
		FreelistCount:     p.FreelistCount,
		PendingBytes:      s.pendingBytes(),
		EvictableSessions: evictable,
	}, nil
}

// maintain expires due sessions, evicts oldest terminal sessions until the
// effective storage drops to 90% of maxBytes (0 = no quota), then opportunistically
// reclaims freelist pages. It returns the number of sessions removed.
// Expired and oversized sessions are hidden (expires_at_ms moved to now)
// before chunk deletion so queries/exports never return partial evidence.
func (s *Store) maintain(ctx context.Context, maxBytes int64) (int, error) {
	res, err := s.maintainDetail(ctx, maxBytes)
	return res.expired + res.evicted, err
}

type maintainResult struct {
	expired int
	evicted int
}

func (s *Store) maintainDetail(ctx context.Context, maxBytes int64) (maintainResult, error) {
	if s == nil || s.db == nil {
		return maintainResult{}, errors.New("debug capture database is required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	expired, err := s.deleteExpired(ctx)
	if err != nil {
		return maintainResult{expired: expired}, err
	}
	res := maintainResult{expired: expired}
	if maxBytes <= 0 {
		if err := s.maybeIncrementalVacuum(ctx); err != nil {
			return res, err
		}
		return res, nil
	}
	target := maxBytes * capacityTargetPercent / 100
	if target <= 0 {
		target = maxBytes
	}
	evicting := false
	for {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		stats, err := s.maintenanceStats(ctx)
		if err != nil {
			return res, err
		}
		if !evicting {
			// Eviction starts only once the quota is actually full (100%).
			if stats.StorageBytes < maxBytes {
				break
			}
			evicting = true
		}
		if stats.StorageBytes <= target {
			break
		}
		evicted, err := s.evictOldestBatch(ctx)
		if err != nil {
			return res, err
		}
		if evicted == 0 {
			break
		}
		res.evicted += evicted
	}
	if err := s.maybeIncrementalVacuum(ctx); err != nil {
		return res, err
	}
	return res, nil
}

func (s *Store) deleteExpired(ctx context.Context) (int, error) {
	removed := 0
	nowMS := s.now().UTC().UnixMilli()
	for {
		if err := ctx.Err(); err != nil {
			return removed, err
		}
		var batch []string
		err := s.writeContext(ctx, "list expired debug captures", func(tx *gorm.DB) error {
			return tx.Model(&models.DebugCapture{}).Where("expires_at_ms <= ?", nowMS).
				Order("expires_at_ms ASC, id ASC").Limit(capacityEvictBatchSessions).Pluck("id", &batch).Error
		})
		if err != nil {
			return removed, fmt.Errorf("list expired debug captures: %w", err)
		}
		if len(batch) == 0 {
			return removed, nil
		}
		deleted, err := s.deleteSessions(ctx, batch)
		if err != nil {
			return removed, fmt.Errorf("delete expired debug captures: %w", err)
		}
		removed += int(deleted)
	}
}

// evictOldestBatch hides then deletes up to capacityEvictBatchSessions
// (bounded by ~8MiB of chunk payload) oldest terminal, unexpired sessions.
// Returns the number of sessions fully removed in this batch.
func (s *Store) evictOldestBatch(ctx context.Context) (int, error) {
	nowMS := s.now().UTC().UnixMilli()
	var candidates []struct {
		ID      string
		Payload int64
	}
	err := s.readContext(ctx, "list capacity eviction candidates", func(tx *gorm.DB) error {
		return tx.Model(&models.DebugCapture{}).
			Select("debug_captures.id AS id, COALESCE(SUM(LENGTH(debug_capture_chunks.data)), 0) AS payload").
			Joins("LEFT JOIN debug_capture_chunks ON debug_capture_chunks.capture_id = debug_captures.id").
			Where("debug_captures.expires_at_ms > ? AND debug_captures.state IN ?", nowMS,
				[]string{string(StateCompleted), string(StateFailed), string(StateExpired)}).
			Group("debug_captures.id").
			Order("debug_captures.created_at_ms ASC, debug_captures.id ASC").
			Limit(capacityEvictBatchSessions).
			Scan(&candidates).Error
	})
	if err != nil {
		return 0, fmt.Errorf("list capacity eviction candidates: %w", err)
	}
	if len(candidates) == 0 {
		return 0, nil
	}
	// Keep the batch within ~8MiB payload; always include at least one.
	var batch []string
	var bytes int64
	for _, c := range candidates {
		if len(batch) > 0 && bytes+c.Payload > capacityEvictBatchBytes {
			break
		}
		batch = append(batch, c.ID)
		bytes += c.Payload
		if bytes >= capacityEvictBatchBytes {
			break
		}
	}
	// Move expiry to now so Query/Read/Export treat them expired. StateExpired
	// sessions are already invisible via state-gated reads filtering
	// expires_at_ms; forcing expires_at_ms<=now guarantees invisibility even for
	// completed/failed rows still counted elsewhere.
	if err := s.writeContext(ctx, "hide capacity-evicted debug captures", func(tx *gorm.DB) error {
		return tx.Model(&models.DebugCapture{}).
			Where("id IN ?", batch).
			Updates(map[string]any{"expires_at_ms": nowMS, "state": string(StateExpired)}).Error
	}); err != nil {
		return 0, fmt.Errorf("hide capacity-evicted debug captures: %w", err)
	}
	// Reuse the bounded chunk/session deletion path so an
	// interrupted batch leaves only hidden rows for the next maintain pass.
	deleted, err := s.deleteSessions(ctx, batch)
	if err != nil {
		return 0, fmt.Errorf("delete capacity-evicted debug captures: %w", err)
	}
	return int(deleted), nil
}

// deleteSessions removes chunk rows in bounded batches before deleting the
// session rows. An interrupted run leaves expired/hidden sessions whose
// remaining chunks are picked up by the next maintenance pass, rather than
// issuing one unbounded cascading delete for up to cleanupBatchSize sessions.
func (s *Store) deleteSessions(ctx context.Context, batch []string) (int64, error) {
	for {
		var deleted int64
		if err := s.writeContext(ctx, "delete capture chunks", func(tx *gorm.DB) error {
			result := tx.Where("id IN (SELECT id FROM debug_capture_chunks WHERE capture_id IN ? LIMIT ?)", batch, chunkDeleteBatch).Delete(&models.DebugCaptureChunk{})
			deleted = result.RowsAffected
			return result.Error
		}); err != nil {
			return 0, fmt.Errorf("delete capture chunks: %w", err)
		}
		if deleted < chunkDeleteBatch {
			break
		}
		// Yield shared disk bandwidth between full batches, outside the write gate.
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(10 * time.Millisecond):
		}
	}
	var deleted int64
	if err := s.writeContext(ctx, "delete debug captures", func(tx *gorm.DB) error {
		result := tx.Where("id IN ?", batch).Delete(&models.DebugCapture{})
		deleted = result.RowsAffected
		return result.Error
	}); err != nil {
		return 0, fmt.Errorf("delete debug captures: %w", err)
	}
	return deleted, nil
}

func (s *Store) maybeIncrementalVacuum(ctx context.Context) error {
	stats, err := s.maintenanceStats(ctx)
	if err != nil {
		return err
	}
	if stats.PageSize <= 0 || stats.FreelistBytes < vacuumFreeMinBytes {
		return nil
	}
	if s.pendingBytes() > 0 {
		// Only vacuum when write pressure is low.
		return nil
	}
	pages := int(vacuumFreeBatchBytes / stats.PageSize)
	if pages <= 0 {
		pages = 1
	}
	if int64(pages) > stats.FreelistCount {
		pages = int(stats.FreelistCount)
	}
	if pages <= 0 {
		return nil
	}
	return s.writeContext(ctx, "incremental vacuum capture database", func(tx *gorm.DB) error {
		// SQLite yields once per reclaimed page. Exec stops after the first.
		rows, err := tx.Raw(fmt.Sprintf("PRAGMA incremental_vacuum(%d)", pages)).Rows()
		if err != nil {
			return err
		}
		for rows.Next() {
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		return rows.Close()
	})
}

func (s *Store) readContext(ctx context.Context, operation string, callback func(*gorm.DB) error) error {
	return dbtx.Run(ctx, s.db, dbtx.Options{Mode: dbtx.ReadSnapshot, Operation: operation}, callback)
}

// capacityFull reports whether storage is at/above quota with no evictable
// terminal sessions left — the runtime then pauses admission.
func (s *Store) capacityFull(ctx context.Context, maxBytes int64) (bool, error) {
	if maxBytes <= 0 {
		return false, nil
	}
	stats, err := s.maintenanceStats(ctx)
	if err != nil {
		return false, err
	}
	if stats.StorageBytes < maxBytes {
		return false, nil
	}
	return stats.EvictableSessions == 0, nil
}
