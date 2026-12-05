//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"archive/zip"
	"bytes"
	"context"

	"errors"
	"fmt"
	"io"
	"path/filepath"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/storage/models"
)

const (
	retention        = 24 * time.Hour
	bodyChunkSize    = 64 * 1024
	cleanupBatchSize = 100
	// Historical SpeedFastest frames can advertise a 4 MiB window for a 64 KiB chunk.
	chunkZstdMaxWindow = 4 << 20
)

type Store struct {
	db  *gorm.DB
	now func() time.Time
}

type Session struct {
	store *Store
	id    string
}

type Attempt struct {
	session *Session
	id      string
}

func New(db *gorm.DB) (*Store, error) {
	return NewWithClock(db, time.Now)
}

func NewWithClock(db *gorm.DB, now func() time.Time) (*Store, error) {
	if db == nil {
		return nil, errors.New("debug capture database is required")
	}
	if now == nil {
		return nil, errors.New("debug capture clock is required")
	}
	return &Store{db: db, now: now}, nil
}

func (s *Store) StartSession(metadata SessionMetadata) (*Session, error) {
	if s == nil || s.db == nil {
		return nil, errors.New("debug capture database is required")
	}
	now := s.now().UTC()
	id, err := newID()
	if err != nil {
		return nil, fmt.Errorf("create debug capture session id: %w", err)
	}
	rawMetadata, err := encodeMetadata(metadata)
	if err != nil {
		return nil, err
	}
	row := models.DebugCapture{
		ID: id, RequestID: metadata.RequestID, AccessKeyID: metadata.AccessKeyID,
		Protocol: metadata.Protocol, Operation: metadata.Operation, Metadata: rawMetadata,
		CreatedAtMS: now.UnixMilli(), ExpiresAtMS: now.Add(retention).UnixMilli(), State: string(StateActive),
	}
	if err := s.write("start debug capture session", func(tx *gorm.DB) error {
		return tx.Create(&row).Error
	}); err != nil {
		return nil, fmt.Errorf("create debug capture session: %w", err)
	}
	return &Session{store: s, id: id}, nil
}

// ListSessions keeps the original list surface while accepting an optional
// filter for callers that need the paged admin query contract.
func (s *Store) ListSessions(filters ...SessionQuery) ([]SessionRecord, error) {
	filter := SessionQuery{Limit: -1}
	if len(filters) > 0 {
		filter = filters[0]
	}
	return s.QuerySessions(filter)
}

func (s *Store) QuerySessions(filter SessionQuery) ([]SessionRecord, error) {
	var rows []models.DebugCapture
	err := s.read("query debug capture sessions", func(tx *gorm.DB) error {
		query := tx.Model(&models.DebugCapture{}).Where("expires_at_ms > ?", s.now().UTC().UnixMilli()).Order("created_at_ms ASC, id ASC")
		if filter.RequestID != "" {
			query = query.Where("request_id = ?", filter.RequestID)
		}
		if filter.AccessKeyID != 0 {
			query = query.Where("access_key_id = ?", filter.AccessKeyID)
		}
		if filter.Protocol != "" {
			query = query.Where("protocol = ?", filter.Protocol)
		}
		if filter.Operation != "" {
			query = query.Where("operation = ?", filter.Operation)
		}
		if filter.State != "" {
			query = query.Where("state = ?", filter.State)
		}
		if !filter.CreatedAfter.IsZero() {
			query = query.Where("created_at_ms >= ?", filter.CreatedAfter.UTC().UnixMilli())
		}
		if !filter.CreatedBefore.IsZero() {
			query = query.Where("created_at_ms < ?", filter.CreatedBefore.UTC().UnixMilli())
		}
		if filter.Offset > 0 {
			query = query.Offset(filter.Offset)
		}
		if filter.Limit >= 0 {
			query = query.Limit(filter.Limit)
		}
		return query.Preload("Attempts", func(db *gorm.DB) *gorm.DB {
			return db.Order("sequence ASC")
		}).Find(&rows).Error
	})
	if err != nil {
		return nil, fmt.Errorf("query debug capture sessions: %w", err)
	}
	result := make([]SessionRecord, 0, len(rows))
	for _, row := range rows {
		record, err := sessionRecord(row)
		if err != nil {
			return nil, err
		}
		result = append(result, record)
	}
	return result, nil
}

func (s *Store) ReadSession(id string) (SessionRecord, error) {
	var row models.DebugCapture
	err := s.read("read debug capture session", func(tx *gorm.DB) error {
		return tx.Preload("Attempts", func(db *gorm.DB) *gorm.DB {
			return db.Order("sequence ASC")
		}).First(&row, "id = ?", id).Error
	})
	if errors.Is(err, gorm.ErrRecordNotFound) {
		return SessionRecord{}, ErrNotFound
	}
	if err != nil {
		return SessionRecord{}, fmt.Errorf("read debug capture session: %w", err)
	}
	if s.expired(row, s.now()) {
		return SessionRecord{}, s.markExpiryOnError(id, ErrExpired)
	}
	return sessionRecord(row)
}

func (s *Store) Counts() (Counts, error) {
	if s == nil || s.db == nil {
		return Counts{}, errors.New("debug capture database is required")
	}
	var rows []struct {
		State string
		Count int64
	}
	err := s.read("count debug captures", func(tx *gorm.DB) error {
		return tx.Model(&models.DebugCapture{}).
			Select("state, COUNT(*) AS count").
			Where("expires_at_ms > ?", s.now().UTC().UnixMilli()).
			Group("state").
			Scan(&rows).Error
	})
	if err != nil {
		return Counts{}, fmt.Errorf("count debug captures: %w", err)
	}
	result := Counts{}
	for _, row := range rows {
		if row.Count < 0 {
			return Counts{}, errors.New("count debug captures: negative count")
		}
		switch State(row.State) {
		case StateActive:
			result.Active = row.Count
		case StateCompleted:
			result.Completed = row.Count
		case StateFailed:
			result.Failed = row.Count
		}
	}
	return result, nil
}

func (s *Store) Cleanup() (int, error) {
	return s.cleanupContext(context.Background())
}

func (s *Store) cleanupContext(ctx context.Context) (int, error) {
	removed := 0
	nowMS := s.now().UTC().UnixMilli()
	for {
		var batch []string
		err := s.writeContext(ctx, "clean up debug captures", func(tx *gorm.DB) error {
			return tx.Model(&models.DebugCapture{}).Where("expires_at_ms <= ?", nowMS).
				Order("expires_at_ms ASC, id ASC").Limit(cleanupBatchSize).Pluck("id", &batch).Error
		})
		if err != nil {
			return removed, fmt.Errorf("list expired debug captures: %w", err)
		}
		if len(batch) == 0 {
			return removed, nil
		}
		var deleted int64
		if err := s.writeContext(ctx, "delete expired debug captures", func(tx *gorm.DB) error {
			result := tx.Where("id IN ?", batch).Delete(&models.DebugCapture{})
			deleted = result.RowsAffected
			return result.Error
		}); err != nil {
			return removed, fmt.Errorf("delete expired debug captures: %w", err)
		}
		removed += int(deleted)
	}
}

func (s *Store) ExportZIP(id string, output io.Writer) error {
	if output == nil {
		return errors.New("debug capture export writer is required")
	}
	archive := zip.NewWriter(output)
	err := s.read("export debug capture", func(tx *gorm.DB) error {
		var row models.DebugCapture
		if err := tx.Preload("Attempts", func(db *gorm.DB) *gorm.DB {
			return db.Order("sequence ASC")
		}).First(&row, "id = ?", id).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return ErrNotFound
			}
			return err
		}
		if s.expired(row, s.now()) {
			return ErrExpired
		}
		record, err := sessionRecord(row)
		if err != nil {
			return err
		}
		if err := addJSONToZIP(archive, "manifest.json", record); err != nil {
			return fmt.Errorf("write debug capture manifest: %w", err)
		}
		for _, attempt := range row.Attempts {
			metadata, err := attemptRecord(attempt)
			if err != nil {
				return err
			}
			if err := addJSONToZIP(archive, filepath.Join("attempts", attempt.ID, "metadata.json"), metadata); err != nil {
				return err
			}
			for _, direction := range []Direction{DirectionRequest, DirectionResponse} {
				for _, part := range []Part{PartHeaders, PartBody} {
					if err := addChunksToZIP(tx, archive, row.ID, attempt.ID, part, direction); err != nil {
						return err
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		// Closing a failed export would write a valid central directory for an incomplete archive.
		return s.markExpiryOnError(id, err)
	}
	if err := archive.Close(); err != nil {
		return fmt.Errorf("close debug capture export: %w", err)
	}
	return nil
}

func (s *Store) ReadPart(sessionID, attemptID string, part Part, direction Direction) ([]byte, error) {
	if err := validPart(part, direction); err != nil {
		return nil, err
	}
	var content bytes.Buffer
	found := false
	err := s.read("read debug capture part", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := tx.First(&session, "id = ?", sessionID).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return ErrNotFound
			}
			return err
		}
		if s.expired(session, s.now()) {
			return ErrExpired
		}
		if err := streamChunks(tx, chunkKey{sessionID, attemptID, part, direction}, &content, &found); err != nil {
			return err
		}
		if !found {
			return ErrNotFound
		}
		return nil
	})
	if errors.Is(err, ErrExpired) {
		err = s.markExpiryOnError(sessionID, err)
	}
	if errors.Is(err, gorm.ErrRecordNotFound) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	return content.Bytes(), nil
}

func (s *Store) startAttempt(sessionID string, metadata AttemptMetadata) (*Attempt, error) {
	rawMetadata, err := encodeMetadata(metadata)
	if err != nil {
		return nil, err
	}
	id, err := newID()
	if err != nil {
		return nil, fmt.Errorf("create debug capture attempt id: %w", err)
	}
	var created models.DebugCaptureAttempt
	err = s.write("start debug capture attempt", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := lockSession(tx, sessionID, &session); err != nil {
			return classifyLookupError(err)
		}
		now := s.now().UTC()
		if err := s.requireSessionActive(tx, &session, now); err != nil {
			return err
		}
		var sequence int
		if err := tx.Model(&models.DebugCaptureAttempt{}).Where("capture_id = ?", sessionID).Select("COALESCE(MAX(sequence), 0)").Scan(&sequence).Error; err != nil {
			return err
		}
		created = models.DebugCaptureAttempt{ID: id, CaptureID: sessionID, Sequence: sequence + 1, Metadata: rawMetadata, StartedAtMS: now.UnixMilli(), State: string(StateActive)}
		return tx.Create(&created).Error
	})
	if err != nil {
		return nil, s.markExpiryOnError(sessionID, err)
	}
	return &Attempt{session: &Session{store: s, id: sessionID}, id: id}, nil
}

func (s *Store) appendPart(sessionID, attemptID string, part Part, direction Direction, reader io.Reader) error {
	if reader == nil {
		return errors.New("debug capture part reader is required")
	}
	if err := validPart(part, direction); err != nil {
		return err
	}
	err := s.write("append debug capture part", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := lockSession(tx, sessionID, &session); err != nil {
			return classifyLookupError(err)
		}
		now := s.now().UTC()
		if err := s.requireSessionActive(tx, &session, now); err != nil {
			return err
		}
		var attempt models.DebugCaptureAttempt
		if err := lockAttempt(tx, sessionID, attemptID, &attempt); err != nil {
			return classifyLookupError(err)
		}
		if attempt.State != string(StateActive) {
			return ErrClosed
		}
		buffer := make([]byte, bodyChunkSize)
		wrote := false
		for {
			n, readErr := reader.Read(buffer)
			if n > 0 {
				now = s.now().UTC()
				if err := s.requireSessionActive(tx, &session, now); err != nil {
					return err
				}
				data := append([]byte(nil), buffer[:n]...)
				encoded, encoding, err := encodeChunk(data)
				if err != nil {
					return err
				}
				if err := tx.Create(&models.DebugCaptureChunk{
					CaptureID: sessionID, AttemptID: attemptID, Part: string(part), Direction: string(direction), Encoding: encoding, Data: encoded, CreatedAtMS: now.UnixMilli(),
				}).Error; err != nil {
					return err
				}
				wrote = true
			}
			if errors.Is(readErr, io.EOF) {
				break
			}
			if readErr != nil {
				return readErr
			}
		}
		now = s.now().UTC()
		if err := s.requireSessionActive(tx, &session, now); err != nil {
			return err
		}
		if !wrote && part == PartHeaders {
			return tx.Create(&models.DebugCaptureChunk{CaptureID: sessionID, AttemptID: attemptID, Part: string(part), Direction: string(direction), Encoding: "identity", Data: []byte{}, CreatedAtMS: now.UnixMilli()}).Error
		}
		return nil
	})
	return s.markExpiryOnError(sessionID, err)
}
