package control

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/platform/config"
	"gpt-load/internal/platform/httproute"
	"gpt-load/internal/platform/i18n"
)

func TestMetricsModuleRequiresAdminAuthentication(t *testing.T) {
	gin.SetMode(gin.TestMode)
	if err := i18n.Init(); err != nil {
		t.Fatalf("i18n.Init() error = %v", err)
	}
	server := NewServer(&config.Config{AuthKey: authTestKey}, nil)

	registry, err := httproute.NewRegistry(server.MetricsModule(true))
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}
	engine := gin.New()
	if err := registry.Bind(engine); err != nil {
		t.Fatalf("Bind() error = %v", err)
	}

	request := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	recorder := httptest.NewRecorder()
	engine.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated /metrics = %d %q, want 401", recorder.Code, recorder.Body.String())
	}

	request = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	request.Header.Set("Authorization", "Bearer "+authTestKey)
	recorder = httptest.NewRecorder()
	engine.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("admin /metrics = %d %q, want 200", recorder.Code, recorder.Body.String())
	}
	if body := recorder.Body.String(); !strings.Contains(body, "go_goroutines") {
		t.Fatalf("metrics body does not contain Go collector output: %q", body)
	}
}

func TestMetricsModuleDisabledExposesNoRoute(t *testing.T) {
	gin.SetMode(gin.TestMode)
	server := NewServer(&config.Config{AuthKey: authTestKey}, nil)
	registry, err := httproute.NewRegistry(server.MetricsModule(false))
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}
	if len(registry.Routes()) != 0 {
		t.Fatalf("disabled metrics module routes = %#v, want empty", registry.Routes())
	}
}
