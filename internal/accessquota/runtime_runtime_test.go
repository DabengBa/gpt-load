package accessquota

import (
	"math"
	"sync"
	"testing"
	"time"
)

func TestReservationAtomicAdjustmentAndSettlement(t *testing.T) {
	r := NewRuntime()
	now := time.Now()
	defs := map[uint][]Rule{1: {{ID: 1, Revision: 1, Kind: KindTotal, LimitNanoUSD: 100}, {ID: 2, Revision: 1, Kind: KindPeriodic, PeriodSeconds: 60, LimitNanoUSD: 60}}}
	if err := r.Reconcile(defs); err != nil {
		t.Fatal(err)
	}
	a, d := r.AdmitReserved(1, now, 0, 40)
	if !d.Allowed {
		t.Fatal(d)
	}
	if _, d = r.AdmitReserved(1, now, 1, 1); !d.ConcurrencyLimited {
		t.Fatal(d)
	}
	if _, d = r.AdmitReserved(1, now, 0, 21); d.Allowed || len(d.BlockingRules) != 1 || d.BlockingRules[0].ID != 2 {
		t.Fatal(d)
	}
	if r.Adjust(a, now, 61).Allowed || !r.Adjust(a, now, 60).Allowed || !r.Adjust(a, now, 50).Allowed {
		t.Fatal("adjust")
	}
	if err := r.Reconcile(defs); err != nil {
		t.Fatal(err)
	}
	for _, v := range r.Snapshot(1, now).Rules {
		if v.ReservedNanoUSD != 50 || v.RemainingNanoUSD != v.LimitNanoUSD-50 {
			t.Fatal(v)
		}
	}
	if r.Stats().ReservedNanoUSD != 50 {
		t.Fatal(r.Stats())
	}
	b, d := r.AdmitReserved(1, now.Add(time.Minute), 2, 30)
	if !d.Allowed {
		t.Fatal(d)
	}
	r.Complete(a, 10)
	r.Complete(a, 10)
	view := r.Snapshot(1, now.Add(time.Minute))
	if ruleViewByID(t, view.Rules, 1).UsedNanoUSD != 10 || ruleViewByID(t, view.Rules, 2).UsedNanoUSD != 0 || ruleViewByID(t, view.Rules, 2).ReservedNanoUSD != 30 {
		t.Fatal(view)
	}
	r.Complete(b, 40)
	if r.Stats().ReservedNanoUSD != 0 || r.Stats().InFlight != 0 {
		t.Fatal(r.Stats())
	}
}
func TestSlotsWithoutRulesAndDelete(t *testing.T) {
	r := NewRuntime()
	now := time.Now()
	defs := map[uint][]Rule{1: nil}
	if err := r.Reconcile(defs); err != nil {
		t.Fatal(err)
	}
	a, d := r.AdmitReserved(1, now, 1, 0)
	if !d.Allowed {
		t.Fatal(d)
	}
	if err := r.Reconcile(defs); err != nil {
		t.Fatal(err)
	}
	if _, d = r.AdmitReserved(1, now, 1, 0); !d.ConcurrencyLimited {
		t.Fatal(d)
	}
	if err := r.Reconcile(nil); err != nil {
		t.Fatal(err)
	}
	if err := r.Reconcile(defs); err != nil {
		t.Fatal(err)
	}
	b, d := r.AdmitReserved(1, now, 1, 0)
	if !d.Allowed {
		t.Fatal(d)
	}
	r.Complete(a, 0)
	if _, d = r.AdmitReserved(1, now, 1, 0); !d.ConcurrencyLimited {
		t.Fatal(d)
	}
	r.Complete(b, 0)
	if r.Stats().InFlight != 0 {
		t.Fatal(r.Stats())
	}
}
func TestRuntimePreservesConcurrentAdmissionsAndCompletions(t *testing.T) {
	const (
		writerCount = 16
		loops       = 500
	)
	runtime := NewRuntime()
	if err := runtime.Reconcile(map[uint][]Rule{1: {
		{ID: 1, Revision: 1, Kind: KindTotal, LimitNanoUSD: math.MaxInt64},
	}}); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	var wg sync.WaitGroup
	wg.Add(writerCount)
	for range writerCount {
		go func() {
			defer wg.Done()
			for range loops {
				ticket, decision := runtime.AdmitReserved(1, now, writerCount, 1)
				if !decision.Allowed {
					t.Errorf("AdmitReserved() = %#v", decision)
					return
				}
				runtime.Complete(ticket, 1)
			}
		}()
	}
	wg.Wait()

	view := runtime.Snapshot(1, now)
	want := int64(writerCount * loops)
	if used := ruleViewByID(t, view.Rules, 1).UsedNanoUSD; used != want {
		t.Fatalf("used = %d, want %d", used, want)
	}
	if view.ConcurrencyUsed != 0 || runtime.Stats().ReservedNanoUSD != 0 {
		t.Fatalf("final runtime = %#v", view)
	}
}

func TestPeriodicDeltaRecovery(t *testing.T) {
	r := NewRuntime()
	now := time.Now()
	if err := r.Reconcile(map[uint][]Rule{1: {{ID: 1, Revision: 1, Kind: KindPeriodic, PeriodSeconds: 60, LimitNanoUSD: 100}}}); err != nil {
		t.Fatal(err)
	}
	tk, _ := r.Admit(1, now)
	r.Complete(tk, 90)
	_, d := r.AdmitReserved(1, now, 0, 20)
	if d.Allowed || !d.Recoverable || d.NextAvailableAtMS == nil || *d.NextAvailableAtMS != now.UnixMilli()+60000 {
		t.Fatal(d)
	}
}
