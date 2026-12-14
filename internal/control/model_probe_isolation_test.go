package control

import (
	"context"
	"testing"
	"time"

	"gpt-load/internal/execution"
)

type isolationProbeExecutor struct {
	*credentialProbeTestExecutor
	started chan struct{}
	release chan struct{}
}

func (e *isolationProbeExecutor) Execute(ctx context.Context, _ execution.AttemptSpec) execution.AttemptResult {
	e.started <- struct{}{}
	select {
	case <-e.release:
	case <-ctx.Done():
	}
	return execution.AttemptResult{}
}

func TestModelProbeSharedIsolationAndCancellation(t *testing.T) {
	fixture := newServiceFixture(t)
	id := createGroupWithCredentials(t, fixture, "isolation-secret")
	e := &isolationProbeExecutor{credentialProbeTestExecutor: &credentialProbeTestExecutor{}, started: make(chan struct{}, 8), release: make(chan struct{})}
	fixture.service.executor = e
	t.Cleanup(func() { close(e.release) })
	req := ModelProbeRequest{Targets: []ModelProbeTargetRequest{{GroupID: id, Model: probeTestModel}}}
	for range 4 {
		go func() { _, _ = fixture.service.ProbeGroupModels(t.Context(), req) }()
	}
	for range 4 {
		select {
		case <-e.started:
		case <-time.After(5 * time.Second):
			t.Fatal("probes did not start")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() { defer close(done); _, _ = fixture.service.ProbeGroupModels(ctx, req) }()
	select {
	case <-e.started:
		cancel()
		t.Fatal("fifth probe exceeded shared limit")
	case <-time.After(100 * time.Millisecond):
	}
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("waiting probe did not cancel")
	}
	select {
	case <-e.started:
		t.Fatal("cancelled probe executed")
	default:
	}
}
