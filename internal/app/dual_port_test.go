package app

import (
	"context"
	"io"
	"net"
	"net/http"
	"testing"

	"gpt-load/internal/storage"

	"gorm.io/gorm"
)

func mustOpenTestDB(t *testing.T) *gorm.DB {
	t.Helper()
	db, err := storage.Open(":memory:")
	if err != nil {
		t.Fatalf("storage.Open() error = %v", err)
	}
	return db
}

func dualPortTestApp(t *testing.T, adminPort int, handler http.Handler) (*App, error) {
	t.Helper()
	cfg := testConfig(t)
	cfg.Server.AdminHost = "127.0.0.1"
	cfg.Server.AdminPort = adminPort
	if adminPort < 0 {
		probe, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("probe admin port: %v", err)
		}
		cfg.Server.AdminPort = probe.Addr().(*net.TCPAddr).Port
		_ = probe.Close()
	}
	application := NewApp(AppParams{
		Engine:           mustNewEngine(t),
		AdminHandler:     handler,
		Config:           cfg,
		DB:               mustOpenTestDB(t),
		StartupBootstrap: startupBootstrapFunc(noopStartupBootstrap),
		RuntimeState:     runtimeStateLoaderFunc(func(context.Context) error { return nil }),
		ControlRuntime:   newControlRuntimeFake(nil, false),
		RequestLogs:      newRequestLogRuntimeFake(nil, nil),
	})
	cleanupApp(t, application)
	return application, application.Start()
}

func TestAppStartsSeparateAdminListener(t *testing.T) {
	adminHandler := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("admin"))
	})
	application, err := dualPortTestApp(t, -1, adminHandler)
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	dataAddress := application.Address()
	adminAddress := application.AdminAddress()
	if dataAddress == "" || adminAddress == "" || dataAddress == adminAddress {
		t.Fatalf("addresses data=%q admin=%q, want distinct listeners", dataAddress, adminAddress)
	}
	if body := getTestURL(t, "http://"+adminAddress+"/probe"); body != "admin" {
		t.Fatalf("admin response = %q, want admin", body)
	}
	if err := application.Stop(context.Background()); err != nil {
		t.Fatalf("Stop() error = %v", err)
	}
}

func TestAppAdminListenerConflictReleasesDataListener(t *testing.T) {
	occupied, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve port: %v", err)
	}
	defer func() { _ = occupied.Close() }()
	port := occupied.Addr().(*net.TCPAddr).Port

	application, err := dualPortTestApp(t, port, http.NotFoundHandler())
	if err == nil {
		t.Fatal("Start() succeeded with a conflicting admin port")
	}
	if application.Address() != "" || application.AdminAddress() != "" {
		t.Fatalf("addresses after conflict = %q/%q, want empty", application.Address(), application.AdminAddress())
	}
}

func TestAppSinglePortKeepsDataListener(t *testing.T) {
	application, err := dualPortTestApp(t, 0, http.NotFoundHandler())
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	if application.AdminAddress() != "" {
		t.Fatalf("AdminAddress() = %q in single-port mode, want empty", application.AdminAddress())
	}
	if application.Address() == "" {
		t.Fatal("single-port data listener is missing")
	}
}

func TestAppDualPortStopsBothListeners(t *testing.T) {
	application, err := dualPortTestApp(t, 0, http.NotFoundHandler())
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	dataAddress := application.Address()
	adminAddress := application.AdminAddress()
	if err := application.Stop(context.Background()); err != nil {
		t.Fatalf("Stop() error = %v", err)
	}
	if _, err := http.Get("http://" + dataAddress + "/probe"); err == nil {
		t.Error("data listener remained open after Stop()")
	}
	if _, err := http.Get("http://" + adminAddress + "/probe"); err == nil {
		t.Error("admin listener remained open after Stop()")
	}
}

func getTestURL(t *testing.T, url string) string {
	t.Helper()
	response, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("GET %s status = %d", url, response.StatusCode)
	}
	body, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatalf("read %s: %v", url, err)
	}
	return string(body)
}
