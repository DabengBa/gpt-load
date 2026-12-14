//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package container

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/gin-gonic/gin"
	"go.uber.org/dig"

	"gpt-load/internal/app"
	"gpt-load/internal/control"
	"gpt-load/internal/debugcapture"
	"gpt-load/internal/gateway"
	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/storage"
)

func TestProvideDebugCaptureInjectsSharedBudgetAndCaptureDatabase(t *testing.T) {
	container := dig.New()
	dataDir := t.TempDir()
	cfg := &config.Config{
		DataDir:                     dataDir,
		DebugCaptureEnabled:         true,
		DebugCaptureMaxPendingBytes: 4096,
		DebugCaptureMaxStorageBytes: 8192,
	}
	if err := container.Provide(func() *config.Config {
		return cfg
	}); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(gin.New); err != nil {
		t.Fatal(err)
	}
	service := &control.Service{}
	if err := container.Provide(func() *control.Service { return service }); err != nil {
		t.Fatal(err)
	}
	handler := &gateway.Handler{}
	if err := container.Provide(func() *gateway.Handler { return handler }); err != nil {
		t.Fatal(err)
	}
	if err := provideDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	if err := configureDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "capture.db")); err != nil {
		t.Fatalf("capture database not opened in data dir: %v", err)
	}
	var sharedBudget *capturebudget.Budget
	err := container.Invoke(func(
		store *debugcapture.Store,
		budget *capturebudget.Budget,
		runtime *debugcapture.Runtime,
		_ *gateway.Handler,
		closer app.CaptureDatabase,
	) {
		sharedBudget = budget
		if budget == nil || store == nil || runtime == nil || closer == nil {
			t.Fatal("capture dependencies are nil")
		}
		if !budget.TryAcquire(4096) || budget.Pending() != 4096 {
			t.Fatal("budget limit was not applied")
		}
		health, err := runtime.Health()
		if err != nil {
			t.Fatal(err)
		}
		if health.MaxStorageBytes != cfg.DebugCaptureMaxStorageBytes {
			t.Fatalf("MaxStorageBytes = %d, want %d", health.MaxStorageBytes, cfg.DebugCaptureMaxStorageBytes)
		}
		if health.PendingBytes != 4096 {
			t.Fatalf("store PendingBytes = %d, want shared budget pending 4096", health.PendingBytes)
		}
		budget.Release(4096)
	})
	if err != nil {
		t.Fatalf("resolve capture dependencies: %v", err)
	}
	if sharedBudget == nil {
		t.Fatal("shared budget was not resolved")
	}
}
func TestProvideDebugCaptureRejectsMainDatabaseAlias(t *testing.T) {
	dataDir := t.TempDir()
	mainPath := filepath.Join(dataDir, "gpt-load.db")
	mainDB, err := storage.Open(mainPath)
	if err != nil {
		t.Fatal(err)
	}
	pool, err := mainDB.DB()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pool.Close() })
	cfgPath := filepath.Join(dataDir, "capture.db")
	if err := os.Symlink(mainPath, cfgPath); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}
	database, err := openContainerCaptureDatabase(&config.Config{
		DataDir:             dataDir,
		DatabaseDSN:         mainPath,
		DebugCaptureEnabled: true,
	})
	if err != nil {
		t.Fatalf("openContainerCaptureDatabase should degrade, got error: %v", err)
	}
	if database == nil || database.db != nil {
		t.Fatal("capture database alias was opened")
	}
}

func TestConfigureDebugCaptureWithoutHistoryReturnsEmptyList(t *testing.T) {
	container := dig.New()
	dataDir := t.TempDir()
	if err := container.Provide(func() *config.Config {
		return &config.Config{DataDir: dataDir}
	}); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(gin.New); err != nil {
		t.Fatal(err)
	}
	service := &control.Service{}
	if err := container.Provide(func() *control.Service { return service }); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(func() *gateway.Handler { return &gateway.Handler{} }); err != nil {
		t.Fatal(err)
	}
	if err := provideDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	if err := configureDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	result, err := service.ListDebugCaptures(t.Context(), debugcapture.SessionQuery{})
	if err != nil {
		t.Fatalf("ListDebugCaptures() error = %v, want empty history", err)
	}
	if len(result.Items) != 0 {
		t.Fatalf("ListDebugCaptures() items = %d, want 0", len(result.Items))
	}
}

func TestConfigureDebugCaptureWithBrokenHistoryKeepsReaderUnavailable(t *testing.T) {
	container := dig.New()
	dataDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dataDir, "capture.db"), []byte("not sqlite"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(func() *config.Config {
		return &config.Config{DataDir: dataDir}
	}); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(gin.New); err != nil {
		t.Fatal(err)
	}
	service := &control.Service{}
	if err := container.Provide(func() *control.Service { return service }); err != nil {
		t.Fatal(err)
	}
	if err := container.Provide(func() *gateway.Handler { return &gateway.Handler{} }); err != nil {
		t.Fatal(err)
	}
	if err := provideDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	if err := configureDebugCapture(container); err != nil {
		t.Fatal(err)
	}
	err := container.Invoke(func(database *debugCaptureDatabase) {
		if database == nil || database.db != nil {
			t.Fatal("faulty capture database was retained")
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_, listErr := service.ListDebugCaptures(t.Context(), debugcapture.SessionQuery{})
	if listErr == nil {
		t.Fatal("ListDebugCaptures() error = nil, want unavailable")
	}
}
