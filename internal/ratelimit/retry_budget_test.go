package ratelimit

import (
	"sync"
	"testing"
)

// 共享重试预算按外部模型隔离，首次实际转发补充比例令牌，额外转发消耗一个令牌；
// 初始突发和累积都封顶，不能靠空闲攒出无界换源额度。
func TestRetryBudgetLongRunRatioAndIsolation(t *testing.T) {
	budget := NewRetryBudget()
	const firstForwards = 1000
	const percent = 15

	extraA := 0
	for i := 0; i < firstForwards; i++ {
		budget.ObserveFirstForward("model-a", percent)
		if token, ok := budget.ReserveExtra("model-a", percent); ok && token != nil {
			extraA++
		}
	}
	// 15% 是长期比例；允许一个有界的初始突发额度，不能无限累积。
	if extraA > firstForwards*percent/100+4 {
		t.Fatalf("model-a extra forwards = %d, want at most %d", extraA, firstForwards*percent/100+4)
	}
	if extraA < firstForwards*percent/100-1 {
		t.Fatalf("model-a extra forwards = %d, want about %d", extraA, firstForwards*percent/100)
	}

	// 另一个模型从自己的初始额度开始，不受 model-a 消耗影响。
	if token, ok := budget.ReserveExtra("model-b", percent); !ok || token == nil {
		t.Fatal("model-b should have its own bounded initial burst")
	}
	if token, ok := budget.ReserveExtra("model-a", percent); ok && token != nil {
		t.Fatal("model-a must not keep spending after its budget is drained")
	}
}

// 未发送的额外尝试退还额度，重复释放不能凭空造出令牌。
func TestRetryBudgetReleaseIsIdempotent(t *testing.T) {
	budget := NewRetryBudget()
	const percent = 15
	token, ok := budget.ReserveExtra("model", percent)
	if !ok || token == nil {
		t.Fatal("initial retry token should be available")
	}
	token.Release()
	token.Release()

	// 初始四枚令牌被恢复，重复释放不能产生第五枚。
	for i := 0; i < 4; i++ {
		if _, ok := budget.ReserveExtra("model", percent); !ok {
			t.Fatal("released token should be reusable once")
		}
	}
	if third, ok := budget.ReserveExtra("model", percent); ok && third != nil {
		t.Fatal("double release created an extra token")
	}
}

func TestRetryBudgetZeroPercentDisablesExtraForwards(t *testing.T) {
	budget := NewRetryBudget()
	for i := 0; i < 100; i++ {
		budget.ObserveFirstForward("model", 0)
	}
	if token, ok := budget.ReserveExtra("model", 0); ok && token != nil {
		t.Fatal("retry_budget_percent=0 must not permit extra forwards")
	}
}

// 并发预留不能超发。
func TestRetryBudgetConcurrentReserveDoesNotOverspend(t *testing.T) {
	budget := NewRetryBudget()
	const percent = 15
	var wg sync.WaitGroup
	var granted int
	var mu sync.Mutex
	for i := 0; i < 64; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if token, ok := budget.ReserveExtra("model", percent); ok && token != nil {
				mu.Lock()
				granted++
				mu.Unlock()
			}

		}()
	}
	wg.Wait()
	if granted != 4 {
		t.Fatalf("concurrent grants = %d, want bounded initial burst 4", granted)
	}
}

func TestRetryBudgetConcurrentFirstForwardsAndSpending(t *testing.T) {
	budget := NewRetryBudget()
	const count = 1000
	var wg sync.WaitGroup
	var mu sync.Mutex
	granted := 0
	for i := 0; i < count; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			budget.ObserveFirstForward("shared", 15)
			if _, ok := budget.ReserveExtra("shared", 15); ok {
				mu.Lock()
				granted++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if granted > count*15/100+4 {
		t.Fatalf("extra forwards = %d, exceed credited balance plus burst", granted)
	}
}
