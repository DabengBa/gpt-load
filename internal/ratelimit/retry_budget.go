package ratelimit

import "sync"

// RetryBudget is a single-instance shared token bucket for extra upstream
// forwards. Tokens are keyed by external model only, so they are shared across
// AccessKeys within one process. First forwards earn fractional tokens; each
// extra forward consumes one. Both the initial burst and accumulated balance
// are bounded, keeping the long-run extra-forward ratio near the configured
// percentage without allowing unbounded idle accumulation.
type RetryBudget struct {
	mu      sync.Mutex
	buckets map[string]int
}

// RetryToken is an idempotent reservation. Release refunds the token only once,
// and only when the caller knows the request was definitely not sent.
type RetryToken struct {
	budget   *RetryBudget
	model    string
	released bool
}

func NewRetryBudget() *RetryBudget {
	return &RetryBudget{buckets: make(map[string]int)}
}

// ObserveFirstForward credits a completed first forward with a fractional
// token. Non-positive percentages disable extra forwards entirely.
func (budget *RetryBudget) ObserveFirstForward(model string, percent int) {
	if budget == nil || percent <= 0 {
		return
	}
	budget.mu.Lock()
	defer budget.mu.Unlock()
	balance, exists := budget.buckets[model]
	if !exists {
		balance = 400
	}
	balance += percent
	if balance > 800 {
		balance = 800
	}
	budget.buckets[model] = balance
}

// ReserveExtra consumes one token for an extra forward when the model budget
// is available. Each model starts with one bounded burst token so low-traffic
// models can still switch candidates a limited number of times.
func (budget *RetryBudget) ReserveExtra(model string, percent int) (*RetryToken, bool) {
	if budget == nil || percent <= 0 {
		return nil, false
	}
	budget.mu.Lock()
	defer budget.mu.Unlock()
	balance, exists := budget.buckets[model]
	if !exists {
		balance = 400
	}
	if balance < 100 {
		return nil, false
	}
	budget.buckets[model] = balance - 100
	return &RetryToken{budget: budget, model: model}, true
}

func (token *RetryToken) Release() {
	if token == nil || token.budget == nil {
		return
	}
	budget := token.budget
	budget.mu.Lock()
	defer budget.mu.Unlock()
	if token.released {
		return
	}
	token.released = true
	balance := budget.buckets[token.model] + 100
	if balance > 800 {
		balance = 800
	}
	budget.buckets[token.model] = balance
}
