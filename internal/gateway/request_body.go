package gateway

import (
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"runtime"
	"sync/atomic"

	"gpt-load/internal/platform/contentcoding"
)

const requestMemoryLimit = 1 << 20

var sharedBodies = bodyBudget{limit: 64 << 20}
var errBodyStorage = errors.New("request body storage unavailable")

type bodyBudget struct {
	used  atomic.Int64
	limit int64
}

func (b *bodyBudget) reserve(n int64) bool {
	for {
		used := b.used.Load()
		if n > b.limit-used {
			return false
		}
		if b.used.CompareAndSwap(used, used+n) {
			return true
		}
	}
}

// The HTTP handler owns the storage. Admission and retry preparation borrow
// an immutable view; NewAttemptSpec snapshots it before asynchronous SDK use.
type requestBody struct {
	budget *bodyBudget
	memory []byte
	file   *os.File
	size   int
	mapped []byte
}

func (s *requestBody) Write(p []byte) (int, error) {
	if s.file == nil {
		need := s.size + len(p)
		if need > cap(s.memory) {
			capacity := max(need, min(requestMemoryLimit, cap(s.memory)*2))
			if capacity <= requestMemoryLimit && s.budget.reserve(int64(capacity)) {
				next := make([]byte, s.size, capacity)
				copy(next, s.memory)
				s.releaseMemory()
				s.memory = next
			} else if err := s.spill(); err != nil {
				return 0, fmt.Errorf("%w: %w", errBodyStorage, err)
			}
		}
		if s.file == nil {
			s.memory = append(s.memory, p...)
			s.size += len(p)
			return len(p), nil
		}
	}
	n, err := s.file.Write(p)
	s.size += n
	if err != nil {
		return n, fmt.Errorf("%w: %w", errBodyStorage, err)
	}
	return n, nil
}

func (s *requestBody) spill() error {
	f, err := os.CreateTemp("", "gpt-load-request-*")
	if err != nil {
		return err
	}
	s.file = f
	// Unix keeps only the descriptor. Windows needs the name until close.
	if runtime.GOOS != "windows" {
		if err := os.Remove(f.Name()); err != nil {
			s.file = nil
			return errors.Join(err, f.Close(), os.Remove(f.Name()))
		}
	}
	if _, err := f.Write(s.memory); err != nil {
		return err
	}
	s.releaseMemory()
	return nil
}

func (s *requestBody) releaseMemory() {
	capacity := cap(s.memory)
	s.memory = nil
	s.budget.used.Add(-int64(capacity))
}

func (s *requestBody) close() {
	s.releaseMemory()
	if s.mapped != nil {
		unmapBody(s.mapped)
		s.mapped = nil
	}
	if s.file != nil {
		// Response may already be committed; this unlinked file is disposable.
		_ = s.file.Close()
		if runtime.GOOS == "windows" {
			_ = os.Remove(s.file.Name())
		}
		s.file = nil
	}
}

func (s *requestBody) view() ([]byte, error) {
	if s.file == nil {
		return s.memory, nil
	}
	data, err := mapBody(s.file, s.size)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errBodyStorage, err)
	}
	s.mapped = data
	return data, nil
}

func (s *requestBody) read(
	request *http.Request,
	encoding contentcoding.Encoding,
	encodedLimit int64,
	decodedLimit int64,
) ([]byte, error) {
	if request == nil || request.Body == nil {
		return nil, fmt.Errorf("request body is required")
	}
	if encodedLimit < 0 {
		return nil, fmt.Errorf("encoded request body limit must not be negative")
	}
	if decodedLimit < 0 {
		return nil, fmt.Errorf("decoded request body limit must not be negative")
	}
	if request.ContentLength > 0 && request.ContentLength > encodedLimit {
		return nil, errRequestTooLarge
	}
	reader := io.Reader(request.Body)
	if encodedLimit < math.MaxInt64 {
		reader = io.LimitReader(request.Body, encodedLimit+1)
	}
	wire := s
	if encoding != contentcoding.Identity {
		wire = &requestBody{budget: s.budget}
		defer wire.close()
	}
	chunk := int64(32 << 10)
	// Each successful capture read queues an event. Leave room for headers
	// and finalization even when capture initialization is still pending.
	if _, capturing := request.Body.(*captureRequestBody); capturing {
		chunk = 128 << 10
	}
	if request.ContentLength > 0 {
		chunk = min(chunk, request.ContentLength)
	}
	n, err := io.CopyBuffer(wire, reader, make([]byte, chunk))
	if err != nil {
		if errors.Is(err, errBodyStorage) {
			return nil, err
		}
		if isTimeoutError(err) {
			return nil, fmt.Errorf("read request body: %w: %w", errRequestBodyReadTimeout, err)
		}
		return nil, fmt.Errorf("read request body: %w", err)
	}
	if n > encodedLimit {
		return nil, errRequestTooLarge
	}
	if encoding == contentcoding.Identity {
		if n > decodedLimit {
			return nil, errRequestTooLarge
		}
		return s.view()
	}
	encoded, err := wire.view()
	if err != nil {
		return nil, err
	}
	err = contentcoding.DecodeLimitedTo(s, encoding, encoded, decodedLimit)
	if errors.Is(err, contentcoding.ErrDecodedBodyTooLarge) {
		return nil, errRequestTooLarge
	}
	if err != nil {
		return nil, err
	}
	return s.view()
}
