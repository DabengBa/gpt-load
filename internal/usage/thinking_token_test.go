package usage

import "testing"

func TestThinkingTokenRemainsOutsideBillableTotal(t *testing.T) {
	t.Parallel()

	thinking := int64(30)
	tokens := Tokens{Output: 100, Thinking: thinking, ThinkingPresent: true}
	if total, ok := CheckedTotal(tokens); !ok || total != 100 {
		t.Fatalf("CheckedTotal(%+v) = %d, %t, want 100, true", tokens, total, ok)
	}
}

func TestThinkingTokenPatchDoesNotChangeUsageState(t *testing.T) {
	t.Parallel()

	thinking := int64(0)
	var accumulator Accumulator
	if err := accumulator.MergePatch(Patch{Thinking: &thinking}); err != nil {
		t.Fatal(err)
	}
	result, ok := accumulator.Finalize(true)
	if !ok || result.State != StateMissing || !result.Tokens.ThinkingPresent || result.Tokens.Thinking != thinking {
		t.Fatalf("Finalize() = %+v, %t, want missing state with explicit zero thinking", result, ok)
	}
}
