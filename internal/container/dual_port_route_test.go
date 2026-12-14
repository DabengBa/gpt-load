package container

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/agent"
	"gpt-load/internal/app"
	"gpt-load/internal/control"
	"gpt-load/internal/gateway"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/platform/httproute"
	"gpt-load/internal/platform/i18n"
	"gpt-load/internal/webui"

	"gorm.io/gorm"
)

func accessKeyAuthorization(t *testing.T) string {
	return "Bearer test-access-key"
}

func closeTestDB(t *testing.T, db *gorm.DB) {
	t.Helper()
	sqlDB, err := db.DB()
	if err == nil {
		_ = sqlDB.Close()
	}
}

func TestRegisterHTTPRoutesDualPortIsolation(t *testing.T) {
	t.Setenv("AUTH_KEY", "test-auth-key")
	t.Setenv("DATA_DIR", t.TempDir())
	t.Setenv("DATABASE_DSN", ":memory:")
	t.Setenv("ENCRYPTION_KEY", "test-master-key-long")
	if err := i18n.Init(); err != nil {
		t.Fatalf("i18n.Init() error = %v", err)
	}
	dependencyContainer, err := BuildContainer()
	if err != nil {
		t.Fatalf("BuildContainer() error = %v", err)
	}
	var db *gorm.DB
	var gatewayHandler *gateway.Handler
	var controller *control.Server
	var agentServer *agent.Server
	var webUIServer *webui.Server
	dataEngine, err := app.NewEngine()
	if err != nil {
		t.Fatalf("NewEngine() error = %v", err)
	}
	admin, err := app.NewAdminEngineWithLifecycle(nil)
	if err != nil {
		t.Fatalf("NewAdminEngineWithLifecycle() error = %v", err)
	}
	adminEngine := admin.Engine
	if err := dependencyContainer.Invoke(func(
		database *gorm.DB,
		handler *gateway.Handler,
		server *control.Server,
		agentSrv *agent.Server,
		webUI *webui.Server,
	) {
		db, gatewayHandler, controller, agentServer, webUIServer = database, handler, server, agentSrv, webUI
	}); err != nil {
		t.Fatalf("resolve engines: %v", err)
	}
	defer closeTestDB(t, db)

	modules := httpModules(gatewayHandler, controller, agentServer, webUIServer)
	cfg := &config.Config{Server: config.ServerConfig{AdminPort: 9101, MetricsEnabled: true}}
	modules = append(modules, controller.MetricsModule(true))
	if err := registerHTTPRoutesWithEngines(dataEngine, adminEngine, cfg, modules, gatewayHandler); err != nil {
		t.Fatalf("registerHTTPRoutesWithEngines() error = %v", err)
	}
	if !hasPath(adminEngine, "/api/access-keys") {
		t.Fatal("admin registry lost access-key administration routes when metrics were enabled")
	}

	for _, path := range []string{"/api/access-keys", "/metrics"} {
		recorder := httptest.NewRecorder()
		dataEngine.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, path, nil))
		if recorder.Code == http.StatusUnauthorized || recorder.Code == http.StatusOK {
			t.Errorf("data plane exposed admin path %s (%d)", path, recorder.Code)
		}
	}
	recorder := httptest.NewRecorder()
	adminEngine.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if recorder.Code != http.StatusUnauthorized {
		t.Fatalf("admin /metrics = %d, want 401", recorder.Code)
	}
	recorder = httptest.NewRecorder()
	adminEngine.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/api/models", nil))
	if recorder.Code != http.StatusUnauthorized {
		t.Fatalf("admin /api/models = %d, want 401", recorder.Code)
	}

	// AccessKey self-service remains available on the data plane but does not
	// gain admin operations.
	modelsRequest := httptest.NewRequest(http.MethodGet, "/api/models", nil)
	modelsRequest.Header.Set("Authorization", accessKeyAuthorization(t))
	recorder = httptest.NewRecorder()
	dataEngine.ServeHTTP(recorder, modelsRequest)
	// The real AccessKey policy requires persisted key state; this assertion
	// focuses on route reachability rather than credential validation.
	if recorder.Code == http.StatusMethodNotAllowed {
		t.Fatal("AccessKey self-service /api/models route was not bound on data plane")
	}
	secretRequest := httptest.NewRequest(http.MethodGet, "/api/access-keys", nil)
	secretRequest.Header.Set("Authorization", accessKeyAuthorization(t))
	recorder = httptest.NewRecorder()
	dataEngine.ServeHTTP(recorder, secretRequest)
	if recorder.Code == http.StatusOK {
		t.Fatal("data plane allowed AccessKey to call admin route")
	}
}

func TestRegisterHTTPRoutesMetricsToggle(t *testing.T) {
	t.Setenv("AUTH_KEY", "test-auth-key")
	t.Setenv("DATA_DIR", t.TempDir())
	t.Setenv("DATABASE_DSN", ":memory:")
	t.Setenv("ENCRYPTION_KEY", "test-master-key-long")
	if err := i18n.Init(); err != nil {
		t.Fatalf("i18n.Init() error = %v", err)
	}
	dependencyContainer, err := BuildContainer()
	if err != nil {
		t.Fatalf("BuildContainer() error = %v", err)
	}
	var db *gorm.DB
	var gatewayHandler *gateway.Handler
	var controller *control.Server
	var agentServer *agent.Server
	var webUIServer *webui.Server
	if err := dependencyContainer.Invoke(func(
		database *gorm.DB,
		handler *gateway.Handler,
		server *control.Server,
		agentSrv *agent.Server,
		webUI *webui.Server,
	) {
		db, gatewayHandler, controller, agentServer, webUIServer = database, handler, server, agentSrv, webUI
	}); err != nil {
		t.Fatalf("resolve dependencies: %v", err)
	}
	defer closeTestDB(t, db)

	baseModules := httpModules(gatewayHandler, controller, agentServer, webUIServer)
	cases := []struct {
		name          string
		adminPort     int
		enabled       bool
		wantMetricsOn string
	}{
		{name: "single disabled", adminPort: 0, enabled: false},
		{name: "single enabled", adminPort: 0, enabled: true, wantMetricsOn: "data"},
		{name: "dual disabled", adminPort: 9101, enabled: false},
		{name: "dual enabled", adminPort: 9101, enabled: true, wantMetricsOn: "admin"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dataEngine, err := app.NewEngine()
			if err != nil {
				t.Fatalf("NewEngine() error = %v", err)
			}
			admin, err := app.NewAdminEngineWithLifecycle(nil)
			if err != nil {
				t.Fatalf("NewAdminEngineWithLifecycle() error = %v", err)
			}
			adminEngine := admin.Engine
			modules := append([]httproute.Module(nil), baseModules...)
			if tc.enabled {
				modules = append(modules, controller.MetricsModule(true))
			}
			cfg := &config.Config{Server: config.ServerConfig{AdminPort: tc.adminPort, MetricsEnabled: tc.enabled}}
			if err := registerHTTPRoutesWithEngines(dataEngine, adminEngine, cfg, modules, gatewayHandler); err != nil {
				t.Fatalf("registerHTTPRoutesWithEngines() error = %v", err)
			}
			dataHas, adminHas := hasPath(dataEngine, "/metrics"), hasPath(adminEngine, "/metrics")
			switch tc.wantMetricsOn {
			case "data":
				if !dataHas || adminHas {
					t.Fatalf("metrics placement data=%v admin=%v, want data only", dataHas, adminHas)
				}
			case "admin":
				if dataHas || !adminHas {
					t.Fatalf("metrics placement data=%v admin=%v, want admin only", dataHas, adminHas)
				}
			default:
				if dataHas || adminHas {
					t.Fatalf("metrics were bound while disabled: data=%v admin=%v", dataHas, adminHas)
				}
			}
			if tc.adminPort != 0 && !hasPath(adminEngine, "/api/access-keys") {
				t.Fatal("admin registry lost access-key administration routes")
			}
			if tc.adminPort != 0 && hasPath(dataEngine, "/api/access-keys") {
				t.Fatal("data registry exposed access-key administration routes")
			}
		})
	}
}

func hasPath(engine *gin.Engine, path string) bool {
	for _, info := range engine.Routes() {
		if info.Path == path {
			return true
		}
	}
	return false
}
