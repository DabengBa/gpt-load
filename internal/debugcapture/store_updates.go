//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"time"

	"github.com/klauspost/compress/zstd"
	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"gpt-load/internal/storage/dbtx"
	"gpt-load/internal/storage/models"
)

func (s *Store) updateSessionMetadata(id string, patch SessionMetadata) error {
	var release func()
	defer func() {
		if release != nil {
			release()
		}
	}()
	err := s.write("update debug capture session metadata", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := lockSession(tx, id, &session); err != nil {
			return classifyLookupError(err)
		}
		now := s.now().UTC()
		if err := s.requireSessionActive(tx, &session, now); err != nil {
			return err
		}
		metadata, err := decodeSessionMetadata(session.Metadata)
		if err != nil {
			return err
		}
		if patch.RequestID != "" {
			session.RequestID = patch.RequestID
			metadata.RequestID = patch.RequestID
		}
		if patch.AccessKeyID != 0 {
			session.AccessKeyID = patch.AccessKeyID
			metadata.AccessKeyID = patch.AccessKeyID
		}
		if patch.Protocol != "" {
			session.Protocol = patch.Protocol
			metadata.Protocol = patch.Protocol
		}
		if patch.Operation != "" {
			session.Operation = patch.Operation
			metadata.Operation = patch.Operation
		}
		if len(patch.Fields) > 0 {
			if metadata.Fields == nil {
				metadata.Fields = make(map[string]any, len(patch.Fields))
			}
			for key, value := range patch.Fields {
				metadata.Fields[key] = value
			}
		}
		rawMetadata, err := encodeMetadata(metadata)
		if err != nil {
			return err
		}
		release, err = s.reserveMetadata(rawMetadata)
		if err != nil {
			return err
		}
		return tx.Model(&models.DebugCapture{}).Where("id = ? AND state = ?", id, StateActive).
			Updates(map[string]any{
				"request_id":    patchValue(patch.RequestID, session.RequestID),
				"access_key_id": session.AccessKeyID,
				"protocol":      session.Protocol,
				"operation":     session.Operation,
				"metadata":      rawMetadata,
			}).Error
	})
	return s.markExpiryOnError(id, err)
}

func patchValue(patch, current string) string {
	if patch != "" {
		return patch
	}
	return current
}
func (s *Store) updateSession(id string, state State, message string) error {
	err := s.write("finish debug capture session", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := lockSession(tx, id, &session); err != nil {
			return classifyLookupError(err)
		}
		now := s.now().UTC()
		if err := s.requireSessionActive(tx, &session, now); err != nil {
			return err
		}
		terminalAt := now.UnixMilli()
		result := tx.Model(&models.DebugCapture{}).Where("id = ? AND state = ? AND expires_at_ms > ?", id, StateActive, terminalAt).
			Updates(map[string]any{"state": state, "error": message, "terminal_at_ms": terminalAt})
		if result.Error != nil {
			return result.Error
		}
		if result.RowsAffected != 1 {
			return s.classifySession(tx, id, now)
		}
		return nil
	})
	return s.markExpiryOnError(id, err)
}

func (s *Store) updateAttempt(sessionID, attemptID string, state State, message string) error {
	err := s.write("finish debug capture attempt", func(tx *gorm.DB) error {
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
		terminalAt := now.UnixMilli()
		result := tx.Model(&models.DebugCaptureAttempt{}).Where("id = ? AND capture_id = ? AND state = ?", attemptID, sessionID, StateActive).
			Updates(map[string]any{"state": state, "error": message, "completed_at_ms": terminalAt})
		if result.Error != nil {
			return result.Error
		}
		if result.RowsAffected != 1 {
			return ErrClosed
		}
		return nil
	})
	return s.markExpiryOnError(sessionID, err)
}

func (s *Store) requireSessionActive(tx *gorm.DB, session *models.DebugCapture, now time.Time) error {
	if s.expired(*session, now) {
		return ErrExpired
	}
	if session.State != string(StateActive) {
		return ErrClosed
	}
	return nil
}

func (s *Store) markExpiryOnError(id string, err error) error {
	if !errors.Is(err, ErrExpired) {
		return err
	}
	if markErr := s.markExpired(id); markErr != nil {
		return fmt.Errorf("%w: persist expired state: %v", ErrExpired, markErr)
	}
	return err
}

func (s *Store) classifySession(tx *gorm.DB, id string, now time.Time) error {
	var session models.DebugCapture
	if err := tx.First(&session, "id = ?", id).Error; err != nil {
		return classifyLookupError(err)
	}
	return s.requireSessionActive(tx, &session, now)
}

func (s *Store) markExpired(id string) error {
	return s.write("mark expired debug capture", func(tx *gorm.DB) error {
		result := tx.Model(&models.DebugCapture{}).Where("id = ? AND state = ? AND expires_at_ms <= ?", id, StateActive, s.now().UTC().UnixMilli()).Update("state", StateExpired)
		if result.Error != nil {
			return result.Error
		}
		if result.RowsAffected == 1 {
			return nil
		}
		var row models.DebugCapture
		if err := tx.First(&row, "id = ?", id).Error; err != nil {
			return classifyLookupError(err)
		}
		if row.State == string(StateExpired) {
			return nil
		}
		return fmt.Errorf("debug capture %q was not marked expired", id)
	})
}

func (s *Store) write(operation string, callback func(*gorm.DB) error) error {
	return s.writeContext(context.Background(), operation, callback)
}

func (s *Store) writeContext(ctx context.Context, operation string, callback func(*gorm.DB) error) error {
	done := s.beginWrite()
	defer done()
	return dbtx.Run(ctx, s.db, dbtx.Options{Mode: dbtx.Write, Operation: operation}, callback)
}

func (s *Store) read(operation string, callback func(*gorm.DB) error) error {
	return dbtx.Run(context.Background(), s.db, dbtx.Options{Mode: dbtx.ReadSnapshot, Operation: operation}, callback)
}

func lockSession(tx *gorm.DB, id string, session *models.DebugCapture) error {
	return tx.Clauses(clause.Locking{Strength: "UPDATE"}).First(session, "id = ?", id).Error
}

func lockAttempt(tx *gorm.DB, sessionID, attemptID string, attempt *models.DebugCaptureAttempt) error {
	return tx.Clauses(clause.Locking{Strength: "UPDATE"}).Where("capture_id = ?", sessionID).First(attempt, "id = ?", attemptID).Error
}

func classifyLookupError(err error) error {
	if errors.Is(err, gorm.ErrRecordNotFound) {
		return ErrNotFound
	}
	return err
}

func (s *Store) expired(row models.DebugCapture, now time.Time) bool {
	return !now.UTC().Before(time.UnixMilli(row.ExpiresAtMS))
}

func sessionRecord(row models.DebugCapture) (SessionRecord, error) {
	metadata, err := decodeSessionMetadata(row.Metadata)
	if err != nil {
		return SessionRecord{}, err
	}
	record := SessionRecord{ID: row.ID, RequestID: row.RequestID, AccessKeyID: row.AccessKeyID, Protocol: row.Protocol, Operation: row.Operation, Metadata: metadata, CreatedAt: time.UnixMilli(row.CreatedAtMS).UTC(), ExpiresAt: time.UnixMilli(row.ExpiresAtMS).UTC(), State: State(row.State), Error: row.Error, Attempts: make([]AttemptRecord, 0, len(row.Attempts))}
	for _, attempt := range row.Attempts {
		converted, err := attemptRecord(attempt)
		if err != nil {
			return SessionRecord{}, err
		}
		record.Attempts = append(record.Attempts, converted)
	}
	return record, nil
}

func attemptRecord(row models.DebugCaptureAttempt) (AttemptRecord, error) {
	metadata, err := decodeAttemptMetadata(row.Metadata)
	if err != nil {
		return AttemptRecord{}, err
	}
	record := AttemptRecord{ID: row.ID, Sequence: row.Sequence, Metadata: metadata, StartedAt: time.UnixMilli(row.StartedAtMS).UTC(), State: State(row.State), Error: row.Error}
	if row.CompletedAtMS != nil {
		record.CompletedAt = time.UnixMilli(*row.CompletedAtMS).UTC()
	}
	return record, nil
}

func encodeMetadata(value any) (models.JSON, error) {
	content, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("encode debug capture metadata: %w", err)
	}
	return models.JSON(content), nil
}

// reserveMetadata holds the encoded bytes against the budget through commit.
func (s *Store) reserveMetadata(raw models.JSON) (func(), error) {
	budget := s.budget
	n := int64(len(raw))
	if !budget.TryAcquire(n) {
		return nil, errCaptureBudget
	}
	return func() { budget.Release(n) }, nil
}
func decodeSessionMetadata(raw models.JSON) (SessionMetadata, error) {
	var result SessionMetadata
	if len(raw) == 0 {
		return result, nil
	}
	if err := json.Unmarshal(raw, &result); err != nil {
		return result, fmt.Errorf("decode debug capture session metadata: %w", err)
	}
	return result, nil
}

func decodeAttemptMetadata(raw models.JSON) (AttemptMetadata, error) {
	var result AttemptMetadata
	if len(raw) == 0 {
		return result, nil
	}
	if err := json.Unmarshal(raw, &result); err != nil {
		return result, fmt.Errorf("decode debug capture attempt metadata: %w", err)
	}
	return result, nil
}

type chunkKey struct {
	captureID, attemptID string
	part                 Part
	direction            Direction
}

func streamChunks(tx *gorm.DB, key chunkKey, output io.Writer, found *bool) error {
	rows, err := tx.Model(&models.DebugCaptureChunk{}).Select("data", "encoding").Where("capture_id = ? AND attempt_id = ? AND part = ? AND direction = ?", key.captureID, key.attemptID, key.part, key.direction).Order("id ASC").Rows()
	if err != nil {
		return err
	}
	defer func() { _ = rows.Close() }() // Preserve the read or writer error, if any.
	for rows.Next() {
		*found = true
		var data []byte
		var encoding string
		if err := rows.Scan(&data, &encoding); err != nil {
			return err
		}
		decoded, err := decodeChunk(data, encoding)
		if err != nil {
			return err
		}
		if _, err := output.Write(decoded); err != nil {
			return err
		}
	}
	return rows.Err()
}

func encodeChunk(raw []byte) ([]byte, string, error) {
	if len(raw) == 0 {
		return raw, "identity", nil
	}
	var compressed bytes.Buffer
	encoder, err := zstd.NewWriter(&compressed, zstd.WithEncoderConcurrency(1), zstd.WithEncoderLevel(zstd.SpeedFastest))
	if err != nil {
		return nil, "", fmt.Errorf("create debug capture chunk encoder: %w", err)
	}
	if _, err := encoder.Write(raw); err != nil {
		_ = encoder.Close()
		return nil, "", fmt.Errorf("compress debug capture chunk: %w", err)
	}
	if err := encoder.Close(); err != nil {
		return nil, "", fmt.Errorf("finish debug capture chunk compression: %w", err)
	}
	if compressed.Len() >= len(raw) {
		return raw, "identity", nil
	}
	return compressed.Bytes(), "zstd", nil
}

func decodeChunk(data []byte, encoding string) ([]byte, error) {
	switch encoding {
	case "identity":
		return data, nil
	case "zstd":
		if len(data) == 0 {
			return nil, errors.New("empty Zstandard debug capture chunk")
		}
		decoder, err := zstd.NewReader(nil,
			zstd.WithDecoderConcurrency(1), zstd.WithDecoderLowmem(true),
			zstd.WithDecoderMaxMemory(chunkZstdMaxWindow), zstd.WithDecodeAllCapLimit(true),
		)
		if err != nil {
			return nil, fmt.Errorf("create debug capture chunk decoder: %w", err)
		}
		defer decoder.Close()
		decoded, err := decoder.DecodeAll(data, make([]byte, 0, bodyChunkSize))
		if err != nil {
			return nil, fmt.Errorf("decompress debug capture chunk: %w", err)
		}
		return decoded, nil
	default:
		return nil, fmt.Errorf("unsupported debug capture chunk encoding %q", encoding)
	}
}

func addChunksToZIP(tx *gorm.DB, archive *zip.Writer, captureID, attemptID string, part Part, direction Direction) error {
	header := &zip.FileHeader{Name: archivePartName(attemptID, part, direction), Method: zip.Deflate}
	header.SetMode(0600)
	writer, err := archive.CreateHeader(header)
	if err != nil {
		return err
	}
	found := false
	if err := streamChunks(tx, chunkKey{captureID, attemptID, part, direction}, writer, &found); err != nil {
		return fmt.Errorf("stream debug capture part: %w", err)
	}
	return nil
}

func (s *Session) ID() string { return s.id }
func (s *Session) StartAttempt(metadata AttemptMetadata) (*Attempt, error) {
	return s.store.startAttempt(s.id, metadata)
}
func (s *Session) UpdateMetadata(patch SessionMetadata) error {
	if s == nil || s.store == nil {
		return errors.New("debug capture session is required")
	}
	return s.store.updateSessionMetadata(s.id, patch)
}
func (s *Session) Complete() error {
	if err := s.store.flushSession(s.id); err != nil {
		return err
	}
	return s.store.updateSession(s.id, StateCompleted, "")
}
func (s *Session) Fail(err error) error {
	message := "capture failed"
	if err != nil {
		message = err.Error()
	}
	return s.store.updateSession(s.id, StateFailed, message)
}

func (s *Store) appendAttemptEvent(sessionID, attemptID string, event EventRecord) error {
	var release func()
	defer func() {
		if release != nil {
			release()
		}
	}()
	err := s.write("append debug capture attempt event", func(tx *gorm.DB) error {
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
		metadata, err := decodeAttemptMetadata(attempt.Metadata)
		if err != nil {
			return err
		}
		metadata.Events = append(metadata.Events, event)
		rawMetadata, err := encodeMetadata(metadata)
		if err != nil {
			return err
		}
		release, err = s.reserveMetadata(rawMetadata)
		if err != nil {
			return err
		}
		result := tx.Model(&models.DebugCaptureAttempt{}).
			Where("id = ? AND capture_id = ? AND state = ?", attemptID, sessionID, StateActive).
			Update("metadata", rawMetadata)
		if result.Error != nil {
			return result.Error
		}
		if result.RowsAffected != 1 {
			return ErrClosed
		}
		return nil
	})
	return s.markExpiryOnError(sessionID, err)
}

func (a *Attempt) ID() string { return a.id }
func (a *Attempt) AppendHeaders(direction Direction, data []byte) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	err := a.session.store.appendPart(a.session.id, a.id, PartHeaders, direction, bytes.NewReader(data))
	if err != nil && a.failure == nil {
		a.failure = err
	}
	return err
}
func (a *Attempt) AppendBodyPart(direction Direction, reader io.Reader) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	err := a.session.store.appendPart(a.session.id, a.id, PartBody, direction, reader)
	if err != nil && a.failure == nil {
		a.failure = err
	}
	return err
}

func (a *Attempt) RecordResponseFlush() error {
	return a.recordEvent(EventRecord{Kind: "response_flush"})
}

func (a *Attempt) RecordResponseShortWrite(written, requested int) error {
	return a.recordEvent(EventRecord{
		Kind: "response_short_write", Written: written, Requested: requested,
	})
}

func (a *Attempt) RecordResponseError(err error) error {
	return a.recordEvent(EventRecord{Kind: "response_error", Error: errorText(err)})
}

func (a *Attempt) RecordResponseTermination(termination, detail string) error {
	return a.recordEvent(EventRecord{Kind: "response_termination", Outcome: termination, Error: detail})
}

func (a *Attempt) RecordResponseHijack(err error) error {
	return a.recordEvent(EventRecord{Kind: "response_hijack", Error: errorText(err)})
}

func (a *Attempt) RecordRequestError(err error) error {
	return a.recordEvent(EventRecord{Kind: "request_error", Error: errorText(err)})
}

func (a *Attempt) RecordRequestClose(err error) error {
	return a.recordEvent(EventRecord{Kind: "request_close", Error: errorText(err)})
}

func (a *Attempt) RecordRequestOutcome(kind string, err error) error {
	return a.recordEvent(EventRecord{
		Kind: "request_outcome", Outcome: kind, Error: errorText(err),
	})
}

func (a *Attempt) recordEvent(event EventRecord) error {
	if a == nil || a.session == nil || a.session.store == nil {
		return errors.New("debug capture attempt is required")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	event.At = a.session.store.now().UTC()
	err := a.session.store.appendAttemptEvent(a.session.id, a.id, event)
	if err != nil && a.failure == nil {
		a.failure = err
	}
	return err
}

func errorText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

func (a *Attempt) Complete() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.failure != nil {
		return a.failure
	}
	return a.session.store.updateAttempt(a.session.id, a.id, StateCompleted, "")
}
func (a *Attempt) Fail(err error) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	message := "capture failed"
	if err != nil {
		message = err.Error()
	}
	return a.session.store.updateAttempt(a.session.id, a.id, StateFailed, message)
}

func validPart(part Part, direction Direction) error {
	if part != PartHeaders && part != PartBody {
		return fmt.Errorf("invalid debug capture part %q", part)
	}
	if direction != DirectionRequest && direction != DirectionResponse {
		return fmt.Errorf("invalid debug capture direction %q", direction)
	}
	return nil
}

func archivePartName(attemptID string, part Part, direction Direction) string {
	return filepath.ToSlash(filepath.Join("attempts", attemptID, "parts", string(direction)+"."+string(part)))
}

func addJSONToZIP(archive *zip.Writer, name string, value any) error {
	content, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	header := &zip.FileHeader{Name: filepath.ToSlash(name), Method: zip.Deflate}
	header.SetMode(0600)
	writer, err := archive.CreateHeader(header)
	if err != nil {
		return err
	}
	_, err = writer.Write(content)
	return err
}

func newID() (string, error) {
	var data [16]byte
	if _, err := rand.Read(data[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(data[:]), nil
}
