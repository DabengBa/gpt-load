//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"errors"
	"io"
)

func (a *Attempt) ID() string { return a.id }
func (a *Attempt) AppendHeaders(direction Direction, data []byte) error {
	encoding, err := captureContentEncoding(data)
	if err != nil || encoding != "identity" {
		a.bodyMu.Lock()
		if a.bodies == nil {
			a.bodies = make(map[Direction]*captureBody)
		}
		if a.bodies[direction] == nil {
			a.bodies[direction] = &captureBody{}
		}
		body := a.bodies[direction]
		body.encoded = true
		body.encoding = encoding
		body.invalid = err != nil
		a.bodyMu.Unlock()
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	err = a.session.store.appendPart(a.session.id, a.id, PartHeaders, direction, bytes.NewReader(redactCaptureHeaders(data)))
	if err != nil && a.failure == nil {
		a.failure = err
	}
	return err
}
func (a *Attempt) AppendBodyPart(direction Direction, reader io.Reader) error {
	if reader == nil {
		return errors.New("debug capture part reader is required")
	}
	if err := validPart(PartBody, direction); err != nil {
		return err
	}
	data, err := io.ReadAll(reader)
	if err != nil {
		a.mu.Lock()
		if a.failure == nil {
			a.failure = err
		}
		a.mu.Unlock()
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.bodyMu.Lock()
	defer a.bodyMu.Unlock()
	if a.finished {
		return ErrClosed
	}
	if a.bodies == nil {
		a.bodies = make(map[Direction]*captureBody)
	}
	body := a.bodies[direction]
	if body == nil {
		body = &captureBody{}
		a.bodies[direction] = body
	}
	data = body.append(data)
	if len(data) == 0 {
		return nil
	}
	err = a.session.store.appendPart(a.session.id, a.id, PartBody, direction, bytes.NewReader(data))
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
	return a.finish(StateCompleted, "")
}

func (a *Attempt) Fail(err error) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	message := "capture failed"
	if err != nil {
		message = err.Error()
	}
	return a.finish(StateFailed, message)
}

func (a *Attempt) finish(state State, message string) error {
	a.bodyMu.Lock()
	defer a.bodyMu.Unlock()
	if a.finished {
		return ErrClosed
	}
	for direction, body := range a.bodies {
		data := body.finish()
		if len(data) != 0 {
			if err := a.session.store.appendPart(a.session.id, a.id, PartBody, direction, bytes.NewReader(data)); err != nil {
				return err
			}
		}
	}
	err := a.session.store.updateAttempt(a.session.id, a.id, state, message)
	if err == nil {
		a.finished = true
	}
	return err
}
