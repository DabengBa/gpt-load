package gateway

import (
	"bytes"
	"context"
	"fmt"
	"testing"

	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/parameteroverride"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func TestPreparedBodySizeRetryAndSnapshot(t *testing.T) {
	for _, size := range []int{8 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			prefix, suffix := []byte(`{"model":"public","payload":"`), []byte(`"}`)
			body := append(bytes.Clone(prefix), bytes.Repeat([]byte("x"), size-len(prefix)-len(suffix))...)
			body = append(body, suffix...)
			original := bytes.Clone(body)
			makeSelection := func(id uint, marker string) scheduler.Selection {
				rules, err := parameteroverride.Compile([]any{map[string]any{"set": map[string]any{"marker": marker}}})
				if err != nil {
					t.Fatal(err)
				}
				return scheduler.Selection{GroupID: id, Group: state.GroupView{ID: id, ParameterOverrides: rules}}
			}
			cache := preparedRequestCache{dialect: dialect.NewOpenAI(), parsed: &dialect.ParsedRequest{Body: body}, externalModel: "public", metadata: dialect.RequestMetadata{Operation: execution.OperationChatCompletion}}
			one, two := makeSelection(1, "one"), makeSelection(2, "two")
			first := cache.get(one)
			if first.err != nil {
				t.Fatal(first.err)
			}
			retry := cache.get(one)
			if retry.err != nil || retry.request != first.request || !bytes.Equal(retry.request.Body, first.request.Body) {
				t.Fatal("same candidate retry not reused")
			}
			second := cache.get(two)
			if second.err != nil {
				t.Fatal(second.err)
			}
			if !bytes.Contains(first.request.Body, []byte(`"marker":"one"`)) || !bytes.Contains(second.request.Body, []byte(`"marker":"two"`)) || bytes.Contains(second.request.Body, []byte(`"marker":"one"`)) || !bytes.Equal(body, original) {
				t.Fatal("candidate or original body changed")
			}
			// Queue before the consumer exists, cancel the producer, then alter its
			// buffer: the deferred consumer must receive the original snapshot.
			ctx, cancel := context.WithCancel(context.Background())
			attempt := newDeferredCaptureAttempt(nil)
			if err := attempt.AppendRequestBody(body); err != nil {
				t.Fatal(err)
			}
			cancel()
			<-ctx.Done()
			body[len(prefix)] = 'y'
			target := &captureTestAttempt{}
			attempt.setTarget(target, nil)
			attempt.Wait()
			if !bytes.Equal(target.request, original) {
				t.Fatal("asynchronous snapshot changed after cancellation")
			}
		})
	}
}
