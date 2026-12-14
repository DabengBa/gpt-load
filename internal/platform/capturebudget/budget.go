// Package capturebudget tracks bytes held by queued capture events and their
// downstream buffers. A nil *Budget means unlimited.
package capturebudget

import "sync/atomic"

// Budget limits the total number of bytes pending in the capture pipeline.
// Zero and negative limits are treated as unlimited.
type Budget struct {
	limit   int64
	bounded bool
	pending atomic.Int64
}

// New returns a Budget with the given limit. Non-positive limits are unlimited.
func New(limit int64) *Budget {
	return &Budget{limit: limit, bounded: limit > 0}
}

// TryAcquire reserves n bytes if the pending total stays within the limit.
// Non-positive n is always accepted.
func (budget *Budget) TryAcquire(n int64) bool {
	if budget == nil || n <= 0 || !budget.bounded {
		return true
	}
	for {
		pending := budget.pending.Load()
		if pending > budget.limit-n {
			return false
		}
		if budget.pending.CompareAndSwap(pending, pending+n) {
			return true
		}
	}
}

// Release returns n previously acquired bytes to the budget.
func (budget *Budget) Release(n int64) {
	if budget == nil || n <= 0 || !budget.bounded {
		return
	}
	budget.pending.Add(-n)
}

// Pending reports the current number of reserved bytes.
func (budget *Budget) Pending() int64 {
	if budget == nil {
		return 0
	}
	return budget.pending.Load()
}

// Limit reports the configured byte cap, or zero for unlimited.
func (budget *Budget) Limit() int64 {
	if budget == nil || !budget.bounded {
		return 0
	}
	return budget.limit
}
