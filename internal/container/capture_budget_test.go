package container

import (
	"bytes"
	"context"
	"gpt-load/internal/platform/capturebudget"
	"io"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"gpt-load/internal/debugcapture"
	"gpt-load/internal/gateway"
	"gpt-load/internal/storage"
)

func budgetTestStore(t *testing.T) *debugcapture.Store {
	t.Helper()
	db, err := storage.OpenCaptureDatabase(filepath.Join(t.TempDir(), "capture.db"))
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = sqlDB.Close() })
	store, err := debugcapture.New(db)
	if err != nil {
		t.Fatal(err)
	}
	return store
}

func TestDebugCaptureFactoryRejectsSessionWhenBudgetExhausted(t *testing.T) {
	store := budgetTestStore(t)
	budget := capturebudget.New(4096)
	store.SetCaptureBudget(budget)
	runtime := debugcapture.NewRuntimeWithInterval(true, store, time.Hour)
	if err := runtime.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = runtime.Stop(ctx)
	}()
	if !budget.TryAcquire(4096) {
		t.Fatal("reserve")
	}
	defer budget.Release(4096)
	factory := newDebugCaptureFactory(store, runtime)
	handler := &gateway.Handler{}
	handler.SetCaptureFactory(factory)
	engine := gin.New()
	engine.Use(handler.CaptureMiddleware(), handler.CaptureMiddleware())
	engine.POST("/v1/chat/completions", func(c *gin.Context) { c.Status(204) })
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, httptest.NewRequest("POST", "/v1/chat/completions", nil))
	if response.Code != 204 {
		t.Fatalf("response = %d", response.Code)
	}
	health, err := runtime.Health()
	if err != nil {
		t.Fatal(err)
	}
	if health.DroppedSessionsTotal != 1 {
		t.Fatalf("DroppedSessionsTotal = %d, want 1", health.DroppedSessionsTotal)
	}
}

func TestAttempt2RealFactoryGatewayQueueLimitCountsOnce(t *testing.T) {
	store := budgetTestStore(t)
	runtime := debugcapture.NewRuntimeWithInterval(true, store, time.Hour)
	if err := runtime.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = runtime.Stop(ctx)
	}()
	handler := &gateway.Handler{}
	handler.SetCaptureFactory(newDebugCaptureFactory(store, runtime))
	engine := gin.New()
	engine.Use(handler.CaptureMiddleware())
	engine.POST("/v1/chat/completions", func(c *gin.Context) { _, _ = io.Copy(io.Discard, c.Request.Body); c.Status(204) })
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(make([]byte, 9<<20))))
	if response.Code != 204 {
		t.Fatalf("response = %d", response.Code)
	}
	health, err := runtime.Health()
	if err != nil {
		t.Fatal(err)
	}
	if health.DroppedAttemptsTotal != 1 || health.DroppedQueueFullTotal+health.DroppedBodyLimitTotal != 1 {
		t.Fatalf("attempt=%d body=%d budget=%d queue=%d", health.DroppedAttemptsTotal, health.DroppedBodyLimitTotal, health.DroppedBudgetTotal, health.DroppedQueueFullTotal)
	}
}

func TestDebugCaptureStoreRejectsAfterBudgetFillsAndRecovers(t *testing.T) {
	store := budgetTestStore(t)
	budget := capturebudget.New(4096)
	store.SetCaptureBudget(budget)
	runtime := debugcapture.NewRuntimeWithInterval(true, store, time.Hour)
	if err := runtime.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = runtime.Stop(ctx)
	}()
	factory := newDebugCaptureFactory(store, runtime)
	if !factory.CanStartSession() {
		t.Fatal("initial admission failed")
	}
	if !budget.TryAcquire(4096) {
		t.Fatal("reserve")
	}
	if _, err := factory.StartSession(gateway.CaptureSessionMetadata{RequestID: "admitted-full"}); err == nil || factory.CanStartSession() {
		t.Fatal("store must enforce the shared limit")
	}
	budget.Release(4096)
	session, err := factory.StartSession(gateway.CaptureSessionMetadata{RequestID: "recovered"})
	if err != nil {
		t.Fatal(err)
	}
	_ = session.Fail(io.EOF)
}

func TestDebugCaptureFactoryAdmitsSessionAtBudgetBoundary(t *testing.T) {
	store := budgetTestStore(t)
	budget := capturebudget.New(4096)
	store.SetCaptureBudget(budget)
	runtime := debugcapture.NewRuntimeWithInterval(true, store, time.Hour)
	if err := runtime.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = runtime.Stop(ctx)
	}()
	if !budget.TryAcquire(4096 - 1) {
		t.Fatal("reserve")
	}
	defer budget.Release(4096 - 1)
	factory := newDebugCaptureFactory(store, runtime)
	if !factory.CanStartSession() {
		t.Fatal("expected headroom")
	}
	health, err := runtime.Health()
	if err != nil || health.BudgetInFlightBytes != 4095 || health.BudgetTotalBytes != 4096 {
		t.Fatalf("shared budget: %+v %v", health, err)
	}
}

func TestDebugCaptureFactoryWithoutRuntimeHasNoReporter(t *testing.T) {
	if newDebugCaptureFactory(budgetTestStore(t), nil).CaptureReporter() != nil {
		t.Fatal("unexpected reporter")
	}
}
