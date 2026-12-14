//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"errors"
	"io"
	"sync"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/storage/models"
)

const (
	writeBatchOperations = 128
	writeBatchBytes      = 2 << 20
)

var errCaptureBudget = errors.New("debug capture memory budget exceeded")

// appendChunks reads and compresses outside the write transaction. Each batch
// is bounded independently, including for readers of unknown length.
func (s *Store) appendChunks(sessionID, attemptID string, part Part, direction Direction, reader io.Reader) error {
	budget := s.budget
	acquire := func(n int64) bool { return budget == nil || budget.TryAcquire(n) }
	release := func(n int64) {
		if budget != nil {
			budget.Release(n)
		}
	}
	if !acquire(bodyChunkSize) {
		return errCaptureBudget
	}
	defer release(bodyChunkSize)
	buffer := make([]byte, bodyChunkSize)
	var rows []models.DebugCaptureChunk
	var reserved int64
	defer func() { release(reserved) }()
	wrote := false
	flush := func() error {
		err := s.write("append debug capture part", func(tx *gorm.DB) error {
			var session models.DebugCapture
			if err := lockSession(tx, sessionID, &session); err != nil {
				return classifyLookupError(err)
			}
			if err := s.requireSessionActive(tx, &session, s.now().UTC()); err != nil {
				return err
			}
			var attempt models.DebugCaptureAttempt
			if err := lockAttempt(tx, sessionID, attemptID, &attempt); err != nil {
				return classifyLookupError(err)
			}
			if attempt.State != string(StateActive) {
				return ErrClosed
			}
			if len(rows) != 0 {
				return tx.CreateInBatches(&rows, writeBatchOperations).Error
			}
			return nil
		})
		if err == nil {
			rows = nil
			release(reserved)
			reserved = 0
		}
		return s.markExpiryOnError(sessionID, err)
	}
	for {
		n, readErr := reader.Read(buffer)
		if n > 0 {
			// Reserve both the retained raw copy and possible compressed output
			// before allocating either; release the unused half after encoding.
			charge := int64(n) * 2
			if !acquire(charge) {
				return errCaptureBudget
			}
			raw := append([]byte(nil), buffer[:n]...)
			encoded, encoding, err := encodeChunk(raw)
			if err != nil {
				release(charge)
				return err
			}
			release(charge - int64(len(encoded)))
			reserved += int64(len(encoded))
			rows = append(rows, models.DebugCaptureChunk{CaptureID: sessionID, AttemptID: attemptID, Part: string(part), Direction: string(direction), Encoding: encoding, Data: encoded, CreatedAtMS: s.now().UTC().UnixMilli()})
			wrote = true
			if len(rows) >= writeBatchOperations || reserved >= writeBatchBytes {
				if err := flush(); err != nil {
					return err
				}
			}
		}
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			return readErr
		}
	}
	if !wrote && part == PartHeaders {
		rows = append(rows, models.DebugCaptureChunk{CaptureID: sessionID, AttemptID: attemptID, Part: string(part), Direction: string(direction), Encoding: "identity", Data: []byte{}, CreatedAtMS: s.now().UTC().UnixMilli()})
	}
	return flush()
}

func (s *Store) beginWrite() func() {
	s.pendingMu.Lock()
	if s.pending == 0 {
		s.idle = make(chan struct{})
	}
	s.pending++
	s.pendingMu.Unlock()
	return func() {
		s.pendingMu.Lock()
		s.pending--
		if s.pending == 0 {
			close(s.idle)
		}
		s.pendingMu.Unlock()
	}
}

// Flush waits for the synchronous writes that are in flight at the time of the call.
func (s *Store) Flush() error {
	s.batchesMu.Lock()
	batches := make([]*BufferedAttempt, 0, len(s.batches))
	for batch := range s.batches {
		batches = append(batches, batch)
	}
	s.batchesMu.Unlock()
	var result error
	for _, batch := range batches {
		result = errors.Join(result, batch.Flush())
	}
	s.pendingMu.Lock()
	var idle <-chan struct{}
	if s.pending != 0 {
		idle = s.idle
	}
	s.pendingMu.Unlock()
	if idle != nil {
		<-idle
	}
	return result
}

func (s *Store) flushSession(sessionID string) error {
	s.batchesMu.Lock()
	var batches []*BufferedAttempt
	for batch := range s.batches {
		if batch.attempt.session.id == sessionID {
			batches = append(batches, batch)
		}
	}
	s.batchesMu.Unlock()
	var result error
	for _, batch := range batches {
		result = errors.Join(result, batch.Flush())
	}
	return result
}

type bufferedChunk struct {
	part      Part
	direction Direction
	data      []byte
}

// BufferedAttempt is the opt-in asynchronous persistence path for adapters.
// The ordinary Attempt API remains synchronous.
type BufferedAttempt struct {
	attempt    *Attempt
	mu         sync.Mutex
	chunks     []bufferedChunk
	events     []EventRecord
	bytes      int64
	operations int
	timer      *time.Timer
	err        error
	closed     bool
	// bodies holds the shared redaction state machines, mirroring the sync
	// Attempt. Buffered writes reuse them, so a JSON document or compressed
	// stream is never persisted before it is redacted.
	bodies   map[Direction]*captureBody
	finished bool
}

func (a *Attempt) Buffered() *BufferedAttempt {
	b := &BufferedAttempt{attempt: a}
	s := a.session.store
	s.batchesMu.Lock()
	if s.batches == nil {
		s.batches = make(map[*BufferedAttempt]struct{})
	}
	s.batches[b] = struct{}{}
	s.batchesMu.Unlock()
	return b
}

func (b *BufferedAttempt) queue(part Part, direction Direction, data []byte, event *EventRecord) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed || b.finished {
		return ErrClosed
	}
	if b.err != nil {
		return b.err
	}
	charge := int64(len(data))
	if event != nil {
		charge = int64(len(event.Kind) + len(event.Outcome) + len(event.Error) + 128)
	}
	budget := b.attempt.session.store.budget
	if !budget.TryAcquire(charge) {
		b.err = errCaptureBudget
		return b.err
	}
	b.bytes += charge
	if event == nil {
		b.chunks = append(b.chunks, bufferedChunk{part: part, direction: direction, data: bytes.Clone(data)})
	} else {
		b.events = append(b.events, *event)
	}
	b.operations++
	if b.timer == nil {
		b.timer = time.AfterFunc(100*time.Millisecond, func() { _ = b.Flush() })
	}
	if b.operations >= writeBatchOperations || b.bytes >= writeBatchBytes {
		return b.flushLocked()
	}
	return nil
}

func (b *BufferedAttempt) AppendHeaders(direction Direction, data []byte) error {
	if err := validPart(PartHeaders, direction); err != nil {
		return err
	}
	encoding, encodingErr := captureContentEncoding(data)
	if encodingErr != nil || encoding != "identity" {
		b.mu.Lock()
		if b.bodies == nil {
			b.bodies = make(map[Direction]*captureBody)
		}
		if b.bodies[direction] == nil {
			b.bodies[direction] = &captureBody{}
		}
		body := b.bodies[direction]
		body.encoded = true
		body.encoding = encoding
		body.invalid = encodingErr != nil
		b.mu.Unlock()
	}
	return b.queueSized(PartHeaders, direction, redactCaptureHeaders(data), nil)
}
func (b *BufferedAttempt) AppendBody(direction Direction, data []byte) error {
	if err := validPart(PartBody, direction); err != nil {
		return err
	}
	if len(data) == 0 {
		return nil
	}
	redacted, err := b.redactBody(direction, data)
	if err != nil {
		return err
	}
	if len(redacted) == 0 {
		return nil
	}
	return b.queueSized(PartBody, direction, redacted, nil)
}

// redactBody runs the shared captureBody state machine. Held-back JSON and
// compressed input is returned only once a complete redacted document is
// available, so no unredacted prefix reaches the database.
func (b *BufferedAttempt) redactBody(direction Direction, data []byte) ([]byte, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed || b.finished {
		return nil, ErrClosed
	}
	if b.err != nil {
		return nil, b.err
	}
	if b.bodies == nil {
		b.bodies = make(map[Direction]*captureBody)
	}
	body := b.bodies[direction]
	if body == nil {
		body = &captureBody{}
		b.bodies[direction] = body
	}
	budget := b.attempt.session.store.budget
	if !budget.TryAcquire(int64(len(data))) {
		b.err = errCaptureBudget
		return nil, b.err
	}
	charged := int64(len(body.pending)) + int64(len(data))
	out := body.append(data)
	budget.Release(charged - int64(len(body.pending)))
	return out, nil
}

// queueSized splits already-redacted data at bodyChunkSize boundaries and
// queues each slice under the same budget accounting as queue.
func (b *BufferedAttempt) queueSized(part Part, direction Direction, data []byte, event *EventRecord) error {
	for len(data) > bodyChunkSize {
		if err := b.queue(part, direction, data[:bodyChunkSize], event); err != nil {
			return err
		}
		data = data[bodyChunkSize:]
	}
	return b.queue(part, direction, data, event)
}
func (b *BufferedAttempt) RecordEvent(event EventRecord) error {
	event.At = b.attempt.session.store.now().UTC()
	return b.queue("", "", nil, &event)
}

func (b *BufferedAttempt) RecordResponseFlush() error {
	return b.RecordEvent(EventRecord{Kind: "response_flush"})
}
func (b *BufferedAttempt) RecordResponseShortWrite(written, requested int) error {
	return b.RecordEvent(EventRecord{Kind: "response_short_write", Written: written, Requested: requested})
}
func (b *BufferedAttempt) RecordResponseError(err error) error {
	return b.RecordEvent(EventRecord{Kind: "response_error", Error: errorText(err)})
}
func (b *BufferedAttempt) RecordResponseTermination(termination, detail string) error {
	return b.RecordEvent(EventRecord{Kind: "response_termination", Outcome: termination, Error: detail})
}
func (b *BufferedAttempt) RecordResponseHijack(err error) error {
	return b.RecordEvent(EventRecord{Kind: "response_hijack", Error: errorText(err)})
}
func (b *BufferedAttempt) RecordRequestError(err error) error {
	return b.RecordEvent(EventRecord{Kind: "request_error", Error: errorText(err)})
}
func (b *BufferedAttempt) RecordRequestClose(err error) error {
	return b.RecordEvent(EventRecord{Kind: "request_close", Error: errorText(err)})
}
func (b *BufferedAttempt) RecordRequestOutcome(kind string, err error) error {
	return b.RecordEvent(EventRecord{Kind: "request_outcome", Outcome: kind, Error: errorText(err)})
}

func (b *BufferedAttempt) Flush() error { b.mu.Lock(); defer b.mu.Unlock(); return b.flushLocked() }

func (b *BufferedAttempt) flushLocked() error {
	if b.timer != nil {
		b.timer.Stop()
		b.timer = nil
	}
	if b.operations == 0 {
		return b.err
	}
	s := b.attempt.session.store
	budget := s.budget
	defer func() {
		budget.Release(b.bytes)
		b.bytes = 0
		b.chunks = nil
		b.events = nil
		b.operations = 0
	}()
	if b.err != nil {
		return b.err
	}
	rows := make([]models.DebugCaptureChunk, 0, len(b.chunks))
	var compressedCharge int64
	defer func() { budget.Release(compressedCharge) }()
	for _, chunk := range b.chunks {
		n := int64(len(chunk.data))
		if !budget.TryAcquire(n) {
			b.err = errCaptureBudget
			return b.err
		}
		encoded, encoding, err := encodeChunk(chunk.data)
		if err != nil {
			budget.Release(n)
			b.err = err
			return err
		}
		if encoding == "identity" {
			budget.Release(n)
		} else {
			compressedCharge += n
		}
		rows = append(rows, models.DebugCaptureChunk{CaptureID: b.attempt.session.id, AttemptID: b.attempt.id, Part: string(chunk.part), Direction: string(chunk.direction), Encoding: encoding, Data: encoded, CreatedAtMS: s.now().UTC().UnixMilli()})
	}
	err := s.write("write buffered debug capture", func(tx *gorm.DB) error {
		var session models.DebugCapture
		if err := lockSession(tx, b.attempt.session.id, &session); err != nil {
			return classifyLookupError(err)
		}
		if err := s.requireSessionActive(tx, &session, s.now().UTC()); err != nil {
			return err
		}
		var attempt models.DebugCaptureAttempt
		if err := lockAttempt(tx, b.attempt.session.id, b.attempt.id, &attempt); err != nil {
			return classifyLookupError(err)
		}
		if attempt.State != string(StateActive) {
			return ErrClosed
		}
		if len(rows) > 0 {
			if err := tx.CreateInBatches(&rows, writeBatchOperations).Error; err != nil {
				return err
			}
		}
		if len(b.events) > 0 {
			// Reserve the existing metadata and an upper bound for the new event JSON.
			charge := int64(len(attempt.Metadata))*2 + b.bytes*2
			if !budget.TryAcquire(charge) {
				return errCaptureBudget
			}
			defer budget.Release(charge)
			metadata, err := decodeAttemptMetadata(attempt.Metadata)
			if err != nil {
				return err
			}
			metadata.Events = append(metadata.Events, b.events...)
			raw, err := encodeMetadata(metadata)
			if err != nil {
				return err
			}
			return tx.Model(&models.DebugCaptureAttempt{}).Where("id = ? AND capture_id = ? AND state = ?", b.attempt.id, b.attempt.session.id, StateActive).Update("metadata", raw).Error
		}
		return nil
	})
	b.err = s.markExpiryOnError(b.attempt.session.id, err)
	return b.err
}

// flushBodiesLocked drains every pending captureBody through the same
// redaction applied by the synchronous Attempt.finish, queueing the redacted
// remainder (if any) under the current budget lock. The caller holds b.mu.
func (b *BufferedAttempt) flushBodiesLocked() error {
	for direction, body := range b.bodies {
		data := body.finish()
		if len(data) == 0 {
			continue
		}
		charge := int64(len(data))
		if !b.attempt.session.store.budget.TryAcquire(charge) {
			return errCaptureBudget
		}
		b.bytes += charge
		b.operations++
		for len(data) > bodyChunkSize {
			b.chunks = append(b.chunks, bufferedChunk{part: PartBody, direction: direction, data: bytes.Clone(data[:bodyChunkSize])})
			data = data[bodyChunkSize:]
		}
		b.chunks = append(b.chunks, bufferedChunk{part: PartBody, direction: direction, data: bytes.Clone(data)})
	}
	return nil
}

func (b *BufferedAttempt) finish(state State, cause error) error {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return ErrClosed
	}
	if b.finished {
		b.mu.Unlock()
		return ErrClosed
	}
	b.finished = true
	for _, body := range b.bodies {
		b.attempt.session.store.budget.Release(int64(len(body.pending)))
	}
	if b.err == nil {
		b.err = b.flushBodiesLocked()
	}
	b.bodies = nil
	err := b.flushLocked()
	b.closed = true
	b.mu.Unlock()
	s := b.attempt.session.store
	s.batchesMu.Lock()
	delete(s.batches, b)
	s.batchesMu.Unlock()
	if state == StateFailed {
		return errors.Join(err, b.attempt.Fail(cause))
	}
	if err != nil {
		_ = b.attempt.Fail(err)
		return err
	}
	return b.attempt.Complete()
}
func (b *BufferedAttempt) Complete() error      { return b.finish(StateCompleted, nil) }
func (b *BufferedAttempt) Fail(err error) error { return b.finish(StateFailed, err) }
