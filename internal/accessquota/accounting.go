package accessquota

import (
	"math"
	"sync/atomic"
	"time"
)

// This file owns the write side of the runtime: claiming a cost limit for an
// attempt and settling the estimated cost it produced.

// Admit claims one attempt against every rule of the key. It rejects an
// exhausted key and, when allowed, rolls every expired periodic window forward
// to the current attempt. The returned ticket pins the rule revisions and window
// generations observed here so a later Complete can discard stale costs.
func (runtime *Runtime) Admit(accessKeyID uint, now time.Time) (Ticket, Decision) {
	return runtime.admit(accessKeyID, now, 0, 0, false)
}

// Copies of a ticket share a reservation. Its fields are protected by the key
// lock. The slots pointer survives reconciliation but not deletion/recreation.
type reservation struct {
	slots  *atomic.Int64
	amount int64
	done   atomic.Bool
}

func (runtime *Runtime) AdmitReserved(id uint, now time.Time, limit int, amount int64) (Ticket, Decision) {
	return runtime.admit(id, now, limit, amount, true)
}
func (runtime *Runtime) admit(accessKeyID uint, now time.Time, limit int, amount int64, track bool) (Ticket, Decision) {
	entry := runtime.lockEntry(accessKeyID)
	if entry == nil {
		return Ticket{AccessKeyID: accessKeyID}, allowedDecision()
	}
	if limit > 0 && entry.slots.Load() >= int64(limit) {
		entry.mu.Unlock()
		runtime.concurrencyRejected.Add(1)
		return Ticket{}, Decision{ConcurrencyLimited: true, Recoverable: true}
	}
	nowMS := now.UnixMilli()
	decision := budgetDecision(entry.rules, nowMS, amount)
	if !decision.Allowed {
		entry.mu.Unlock()
		runtime.budgetRejected.Add(1)
		return Ticket{}, decision
	}
	dirty := false
	for _, rule := range entry.rules {
		if rule.definition.Kind != KindPeriodic || !periodicInactive(rule, nowMS) {
			continue
		}
		startedAt := nowMS
		endsAt := now.Add(time.Duration(rule.definition.PeriodSeconds) * time.Second).UnixMilli()
		rule.windowStartedAtMS = &startedAt
		rule.windowEndsAtMS = &endsAt
		rule.usedNanoUSD = 0
		rule.reservedNanoUSD = 0
		if rule.windowGeneration < math.MaxUint64 {
			rule.windowGeneration++
		}
		advanceVersion(rule)
		dirty = true
	}

	ticket := Ticket{AccessKeyID: accessKeyID, Rules: make([]TicketRule, 0, len(entry.rules))}
	for _, rule := range entry.rules {
		rule.reservedNanoUSD += amount
		ticket.Rules = append(ticket.Rules, TicketRule{
			RuleID: rule.definition.ID, RuleRevision: rule.definition.Revision,
			WindowGeneration: rule.windowGeneration,
		})
	}
	if track {
		entry.slots.Add(1)
		runtime.inFlight.Add(1)
		ticket.hold = &reservation{slots: entry.slots}
		if len(entry.rules) > 0 {
			runtime.resize(ticket.hold, amount)
		}
	}
	entry.mu.Unlock()
	if dirty {
		runtime.notifyDirty()
	}
	return ticket, allowedDecision()
}

func (runtime *Runtime) resize(h *reservation, amount int64) {
	if h.amount == 0 && amount > 0 {
		runtime.reservedRequests.Add(1)
	} else if h.amount > 0 && amount == 0 {
		runtime.reservedRequests.Add(-1)
	}
	runtime.reserved.Add(amount - h.amount)
	h.amount = amount
}
func (runtime *Runtime) Adjust(ticket Ticket, now time.Time, amount int64) Decision {
	h := ticket.hold
	if h == nil {
		return allowedDecision()
	}
	entry := runtime.lockEntry(ticket.AccessKeyID)
	if entry == nil {
		return Decision{}
	}
	defer entry.mu.Unlock()
	if entry.slots != h.slots || h.done.Load() || amount < 0 {
		return Decision{}
	}
	rules := activeTicketRules(entry, ticket)
	if len(rules) != len(entry.rules) {
		return Decision{}
	}
	if len(rules) == 0 {
		return allowedDecision()
	}
	delta := amount - h.amount
	if delta > 0 {
		for _, rule := range rules {
			if rule.definition.Kind == KindPeriodic && periodicInactive(rule, now.UnixMilli()) {
				return Decision{}
			}
		}
		if d := budgetDecision(rules, now.UnixMilli(), delta); !d.Allowed {
			runtime.budgetRejected.Add(1)
			return d
		}
	}
	for _, rule := range rules {
		rule.reservedNanoUSD += delta
	}
	runtime.resize(h, amount)
	return allowedDecision()
}
func activeTicketRules(entry *accessKeyEntry, ticket Ticket) []*runtimeRule {
	rules := make([]*runtimeRule, 0, len(ticket.Rules))
	for _, ticketRule := range ticket.Rules {
		rule := entry.byID[ticketRule.RuleID]
		if rule == nil || rule.definition.Revision != ticketRule.RuleRevision {
			continue
		}
		if rule.definition.Kind == KindPeriodic && rule.windowGeneration != ticketRule.WindowGeneration {
			continue
		}
		rules = append(rules, rule)
	}
	return rules
}

// Complete releases transient holds independently of the final bill.
func (runtime *Runtime) Complete(ticket Ticket, costNanoUSD int64) CompletionResult {
	if runtime == nil {
		return CompletionResult{}
	}
	entry := runtime.lockEntry(ticket.AccessKeyID)
	amount := int64(0)
	if h := ticket.hold; h != nil {
		if h.done.CompareAndSwap(false, true) {
			amount = h.amount
			runtime.resize(h, 0)
			runtime.inFlight.Add(-1)
			h.slots.Add(-1)
		} else {
			if entry != nil {
				entry.mu.Unlock()
			}
			return CompletionResult{}
		}
		if entry != nil && entry.slots != h.slots {
			entry.mu.Unlock()
			return CompletionResult{}
		}
	}
	if entry == nil {
		return CompletionResult{}
	}
	dirty := false
	completion := CompletionResult{Completed: true}
	for _, ticketRule := range ticket.Rules {
		rule := entry.byID[ticketRule.RuleID]
		if rule == nil || rule.definition.Revision != ticketRule.RuleRevision {
			continue
		}
		if rule.definition.Kind == KindPeriodic && rule.windowGeneration != ticketRule.WindowGeneration {
			continue
		}
		rule.reservedNanoUSD = rule.reservedNanoUSD - amount
		if costNanoUSD == 0 {
			continue
		}
		advanceVersion(rule)
		used := rule.usedNanoUSD
		switch {
		case costNanoUSD < 0:
			used = math.MaxInt64
			completion.Fault = CompletionFaultNegativeEstimate
		case used > math.MaxInt64-costNanoUSD:
			used = math.MaxInt64
			if completion.Fault == "" {
				completion.Fault = CompletionFaultOverflow
			}
		default:
			used += costNanoUSD
		}
		rule.usedNanoUSD = used
		dirty = true
	}
	if completion.Fault != "" {
		runtime.overflowFaultTotal.Add(1)
	}
	entry.mu.Unlock()
	if dirty {
		runtime.notifyDirty()
	}
	return completion
}

// cloneRuntimeState carries live accounting state across a reconcile that keeps
// the same rule identity and revision.
func cloneRuntimeState(target, source *runtimeRule) {
	target.usedNanoUSD = source.usedNanoUSD
	target.reservedNanoUSD = source.reservedNanoUSD
	target.windowStartedAtMS = cloneInt64(source.windowStartedAtMS)
	target.windowEndsAtMS = cloneInt64(source.windowEndsAtMS)
	target.windowGeneration = source.windowGeneration
	target.snapshotVersion = source.snapshotVersion
	target.dirty = source.dirty
}

// advanceVersion records an unpersisted accounting change. The version is
// monotonic per rule so a checkpoint can acknowledge exactly one snapshot.
func advanceVersion(rule *runtimeRule) {
	if rule.snapshotVersion < math.MaxUint64 {
		rule.snapshotVersion++
	}
	rule.dirty = true
}
