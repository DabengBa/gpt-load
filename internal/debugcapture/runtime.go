//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultCleanupInterval       = time.Hour
	maxActiveCaptureSessions     = 64
	defaultCapacityCheckInterval = 30 * time.Second
)

// Runtime owns cleanup and shutdown admission for the optional capture store.
// Capture requests remain independent of the cleanup worker: sweep failures are
// recorded for health reporting and never returned to the data plane.
type Runtime struct {
	store    *Store
	enabled  bool
	interval time.Duration
	now      func() time.Time

	mu                  sync.Mutex
	started             bool
	stopping            bool
	startFailed         bool
	stop                chan struct{}
	cancelCleanup       context.CancelFunc
	workerDone          chan struct{}
	startupDone         chan struct{}
	sessionsDone        chan struct{}
	activeSessions      int
	preStartupSweepHook func() // test hook: runs in the worker before the first sweep

	sweepTotal                                                                          atomic.Uint64
	removedTotal                                                                        atomic.Uint64
	sweepFailureTotal                                                                   atomic.Uint64
	expiredRemovedTotal                                                                 atomic.Uint64
	capacityEvictedTotal                                                                atomic.Uint64
	capacityFull                                                                        atomic.Bool
	maxStorageBytes                                                                     atomic.Int64
	capacityWake                                                                        chan struct{}
	droppedSessions, droppedAttempts, droppedBudget, droppedQueueFull, droppedBodyLimit atomic.Uint64
	statsMu                                                                             sync.RWMutex
	lastSweepAt                                                                         time.Time
	lastSweepFailure                                                                    time.Time
}

// SetMaxStorageBytes sets the effective-storage quota (0 = unlimited).
func (r *Runtime) SetMaxStorageBytes(n int64) {
	if r == nil {
		return
	}
	if n < 0 {
		n = 0
	}
	r.maxStorageBytes.Store(n)
}

func (r *Runtime) maxBytes() int64 {
	if r == nil {
		return 0
	}
	return r.maxStorageBytes.Load()
}

func NewRuntime(enabled bool, store *Store) *Runtime {
	return NewRuntimeWithInterval(enabled, store, defaultCleanupInterval)
}

func NewRuntimeWithInterval(enabled bool, store *Store, interval time.Duration) *Runtime {
	if interval <= 0 {
		interval = defaultCleanupInterval
	}
	return &Runtime{
		store:    store,
		enabled:  enabled,
		interval: interval,
		now:      time.Now,
	}
}

func RetentionPeriod() time.Duration { return retention }

func (r *Runtime) Start() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	if r.started {
		r.mu.Unlock()
		return errors.New("debug capture runtime is already started")
	}
	if r.stopping {
		r.mu.Unlock()
		return errors.New("debug capture runtime is stopping")
	}
	if r.startFailed {
		r.mu.Unlock()
		return errors.New("debug capture runtime failed to start")
	}
	if r.enabled && r.store == nil {
		r.startFailed = true
		r.mu.Unlock()
		return errors.New("debug capture runtime store is required")
	}
	r.started = true
	r.stop = make(chan struct{})
	cleanupCtx, cancelCleanup := context.WithCancel(context.Background())
	r.cancelCleanup = cancelCleanup
	r.workerDone = make(chan struct{})
	r.startupDone = make(chan struct{})
	r.sessionsDone = make(chan struct{})
	r.capacityWake = make(chan struct{}, 1)
	close(r.sessionsDone)
	stop := r.stop
	workerDone := r.workerDone
	startupDone := r.startupDone
	r.mu.Unlock()

	go r.run(cleanupCtx, stop, workerDone, startupDone)
	return nil
}

func (r *Runtime) run(ctx context.Context, stop <-chan struct{}, workerDone chan<- struct{}, startupDone chan<- struct{}) {
	defer close(workerDone)
	if r.preStartupSweepHook != nil {
		r.preStartupSweepHook()
	}
	r.sweep(ctx)
	close(startupDone)
	ticker := time.NewTicker(r.interval)
	defer ticker.Stop()
	capTicker := time.NewTicker(defaultCapacityCheckInterval)
	defer capTicker.Stop()
	for {
		select {
		case <-ticker.C:
			r.sweep(ctx)
		case <-capTicker.C:
			r.sweep(ctx)
		case <-r.capacityWake:
			r.sweep(ctx)
		case <-stop:
			return
		}
	}
}

func (r *Runtime) sweep(ctx context.Context) {
	if r == nil || r.store == nil {
		return
	}
	res, err := r.store.maintainDetail(ctx, r.maxBytes())
	removed := res.expired + res.evicted
	r.sweepTotal.Add(1)
	r.removedTotal.Add(uint64(maxInt(removed, 0)))
	r.expiredRemovedTotal.Add(uint64(maxInt(res.expired, 0)))
	if res.evicted > 0 {
		r.capacityEvictedTotal.Add(uint64(res.evicted))
	}
	if full, ferr := r.store.capacityFull(ctx, r.maxBytes()); ferr == nil {
		r.capacityFull.Store(full)
	}
	now := r.now().UTC()
	r.statsMu.Lock()
	r.lastSweepAt = now
	if err != nil && !errors.Is(err, context.Canceled) {
		r.sweepFailureTotal.Add(1)
		r.lastSweepFailure = now
	}
	r.statsMu.Unlock()
}

// AcquireSession prevents shutdown from closing the database while a capture
// session is still being finalized. The returned release function is idempotent.
func (r *Runtime) AcquireSession() (func(), bool) {
	if r == nil || !r.enabled {
		return nil, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.stopping || r.startFailed || !r.started || r.activeSessions >= maxActiveCaptureSessions || r.capacityFull.Load() {
		return nil, false
	}
	if r.activeSessions == 0 {
		r.sessionsDone = make(chan struct{})
	}
	r.activeSessions++
	var once sync.Once
	return func() {
		once.Do(func() {
			r.mu.Lock()
			if r.activeSessions == 0 {
				r.mu.Unlock()
				return
			}
			r.activeSessions--
			if r.activeSessions == 0 && r.sessionsDone != nil {
				close(r.sessionsDone)
			}
			wake := r.capacityWake
			r.mu.Unlock()
			if r.maxBytes() > 0 && wake != nil {
				select {
				case wake <- struct{}{}:
				default:
				}
			}
		})
	}, true
}

func (r *Runtime) RecordDroppedSession() { r.droppedSessions.Add(1) }
func (r *Runtime) CanStartSession() bool {
	if r == nil || r.store == nil {
		return true
	}
	budget := r.store.budget
	return budget.Limit() == 0 || budget.Pending() < budget.Limit()
}
func (r *Runtime) RecordDroppedAttempt() { r.droppedAttempts.Add(1) }
func (r *Runtime) RecordDroppedBudget() {
	if r != nil {
		r.droppedBudget.Add(1)
	}
}
func (r *Runtime) RecordDroppedQueueFull() {
	if r != nil {
		r.droppedQueueFull.Add(1)
	}
}
func (r *Runtime) RecordDroppedBodyLimit() {
	if r != nil {
		r.droppedBodyLimit.Add(1)
	}
}

func (r *Runtime) Stop(ctx context.Context) error {
	if r == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	r.mu.Lock()
	if !r.started {
		r.mu.Unlock()
		return nil
	}
	if !r.stopping {
		r.stopping = true
		close(r.stop)
	}
	startupDone := r.startupDone
	workerDone := r.workerDone
	sessionsDone := r.sessionsDone
	cancelCleanup := r.cancelCleanup
	r.mu.Unlock()

	// Cancel the cleanup context before joining any sweep. Start() returns
	// before the first sweep, so that sweep may be waiting for the SQLite
	// writer gate; only canceling can release the wait.
	cancelCleanup()
	if err := waitChannel(ctx, startupDone); err != nil {
		return err
	}
	if err := waitChannel(ctx, workerDone); err != nil {
		return err
	}
	if err := waitChannel(ctx, sessionsDone); err != nil {
		return err
	}
	return nil
}

func waitChannel(ctx context.Context, done <-chan struct{}) error {
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (r *Runtime) Health() (Health, error) {
	if r == nil {
		return Health{}, nil
	}
	r.mu.Lock()
	running := r.enabled && r.started && !r.stopping && !r.startFailed
	admissionFull := r.activeSessions >= maxActiveCaptureSessions
	r.mu.Unlock()
	r.statsMu.RLock()
	lastSweepAt := r.lastSweepAt
	lastFailureAt := r.lastSweepFailure
	r.statsMu.RUnlock()
	result := Health{
		Enabled:               r.enabled,
		Running:               running,
		RetentionSeconds:      int64(retention / time.Second),
		SweepTotal:            r.sweepTotal.Load(),
		RemovedTotal:          r.removedTotal.Load(),
		SweepFailureTotal:     r.sweepFailureTotal.Load(),
		DroppedSessionsTotal:  r.droppedSessions.Load(),
		DroppedAttemptsTotal:  r.droppedAttempts.Load(),
		DroppedBudgetTotal:    r.droppedBudget.Load(),
		DroppedQueueFullTotal: r.droppedQueueFull.Load(),
		DroppedBodyLimitTotal: r.droppedBodyLimit.Load(),
	}
	if !lastSweepAt.IsZero() {
		result.LastSweepAt = &lastSweepAt
	}
	if !lastFailureAt.IsZero() {
		result.LastFailureAt = &lastFailureAt
	}
	result.MaxStorageBytes = r.maxBytes()
	result.ExpiredRemovedTotal = r.expiredRemovedTotal.Load()
	result.CapacityEvictedTotal = r.capacityEvictedTotal.Load()
	if r.store == nil {
		return result, nil
	}
	result.BudgetInFlightBytes = r.store.budget.Pending()
	result.BudgetTotalBytes = r.store.budget.Limit()
	counts, err := r.store.Counts()
	if err != nil {
		result.Error = "counts_unavailable"
		return result, nil
	}
	result.Active = counts.Active
	result.Completed = counts.Completed
	result.Failed = counts.Failed
	if st, err := r.store.maintenanceStats(context.Background()); err == nil {
		result.StorageBytes = st.StorageBytes
		result.FileBytes = st.FileBytes
		result.WALBytes = st.WALBytes
		result.FreelistBytes = st.FreelistBytes
		result.PendingBytes = st.PendingBytes
		result.EvictableSessions = st.EvictableSessions
	}
	if r.maxBytes() > 0 {
		if full, err := r.store.capacityFull(context.Background(), r.maxBytes()); err == nil {
			r.capacityFull.Store(full)
		}
	}
	if admissionFull {
		result.Error = "session_limit_reached"
	} else if r.capacityFull.Load() {
		result.Error = "capacity_full"
	}
	return result, nil
}

func maxInt(value, floor int) int {
	if value < floor {
		return floor
	}
	return value
}
