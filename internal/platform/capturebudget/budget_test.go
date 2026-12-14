package capturebudget

import (
	"sync"
	"sync/atomic"
	"testing"
)

func TestBudgetTracksPendingAndRejectsOverLimit(t *testing.T) {
	budget := New(10)
	if !budget.TryAcquire(4) {
		t.Fatal("TryAcquire(4) = false, want true")
	}
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() = %d, want 4", got)
	}
	if budget.TryAcquire(7) {
		t.Fatal("TryAcquire(7) above remaining budget = true, want false")
	}
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() after rejection = %d, want 4", got)
	}
	budget.Release(4)
	if got := budget.Pending(); got != 0 {
		t.Fatalf("Pending() after release = %d, want 0", got)
	}
	if !budget.TryAcquire(10) {
		t.Fatal("TryAcquire(10) after full release = false, want true")
	}
}

func TestNilAndZeroBudgetsAreUnlimited(t *testing.T) {
	var nilBudget *Budget
	if !nilBudget.TryAcquire(1 << 30) {
		t.Fatal("nil Budget.TryAcquire = false, want true")
	}
	nilBudget.Release(1 << 30)
	if got := nilBudget.Pending(); got != 0 {
		t.Fatalf("nil Budget.Pending() = %d, want 0", got)
	}

	budget := New(0)
	if !budget.TryAcquire(1 << 30) {
		t.Fatal("zero-limit Budget.TryAcquire = false, want true")
	}
	budget.Release(1 << 30)
	if got := budget.Pending(); got != 0 {
		t.Fatalf("zero-limit Budget.Pending() = %d, want 0", got)
	}
}

func TestBudgetConcurrentAcquireIsBounded(t *testing.T) {
	budget := New(100)
	var acquired atomic.Int64
	var wg sync.WaitGroup
	for range 50 {
		wg.Go(func() {
			if budget.TryAcquire(10) {
				acquired.Add(1)
			}
		})
	}
	wg.Wait()
	if got := acquired.Load(); got != 10 {
		t.Fatalf("successful acquisitions = %d, want 10", got)
	}
	if got := budget.Pending(); got != 100 {
		t.Fatalf("Pending() = %d, want 100", got)
	}
}
