package httproute

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
)

func planeHandler(status int) gin.HandlerFunc {
	return func(c *gin.Context) { c.Status(status) }
}

func testPlaneModules() []Module {
	controlModule := Module{
		Name:              "control",
		Owner:             OwnerControl,
		Auth:              AuthControl,
		Prefix:            "/api",
		NamespacePrefixes: []string{"/api"},
		Authenticate:      func(c *gin.Context) { c.AbortWithStatus(http.StatusUnauthorized) },
		Routes: []Route{
			{Name: "control.session", Methods: []string{http.MethodGet}, Path: "/auth/session", Handlers: gin.HandlersChain{planeHandler(http.StatusOK)}},
			{Name: "control.models", Methods: []string{http.MethodGet}, Path: "/models", Handlers: gin.HandlersChain{planeHandler(http.StatusOK)}},
			{Name: "control.secret", Methods: []string{http.MethodPost}, Path: "/access-keys", Handlers: gin.HandlersChain{planeHandler(http.StatusOK)}},
		},
	}
	return []Module{
		{
			Name: "system", Owner: OwnerSystem, Auth: AuthNone,
			Routes: []Route{{Name: "system.health", Methods: []string{http.MethodGet}, Path: "/health", Handlers: gin.HandlersChain{planeHandler(http.StatusOK)}}},
		},
		controlModule,
		{
			Name: "gateway", Owner: OwnerData, Auth: AuthAccessKey,
			NamespacePrefixes: []string{"/v1"}, Authenticate: func(c *gin.Context) {},
			Routes: []Route{{Name: "data.chat", Methods: []string{http.MethodPost}, Path: "/v1/chat/completions", Handlers: gin.HandlersChain{planeHandler(http.StatusOK)}}},
		},
	}
}

func bindTestRegistry(t *testing.T, modules ...Module) *gin.Engine {
	t.Helper()
	registry, err := NewRegistry(modules...)
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}
	engine := gin.New()
	if err := registry.Bind(engine); err != nil {
		t.Fatalf("Bind() error = %v", err)
	}
	return engine
}

func TestDataSelfServiceModulesKeepsReadOnlyRoutesAndHealth(t *testing.T) {
	gin.SetMode(gin.TestMode)
	dataModules, err := DataSelfServiceModules(testPlaneModules())
	if err != nil {
		t.Fatalf("DataSelfServiceModules() error = %v", err)
	}
	engine := bindTestRegistry(t, dataModules...)
	paths := make(map[string]struct{})
	for _, info := range engine.Routes() {
		paths[info.Path] = struct{}{}
	}
	for _, want := range []string{"/health", "/api/auth/session", "/api/models", "/v1/chat/completions"} {
		if _, ok := paths[want]; !ok {
			t.Errorf("route %q missing from data plane, got %v", want, paths)
		}
	}
	if _, ok := paths["/api/access-keys"]; ok {
		t.Fatal("data plane exposed admin mutation route")
	}
	request := httptest.NewRequest(http.MethodPost, "/api/access-keys", nil)
	recorder := httptest.NewRecorder()
	engine.ServeHTTP(recorder, request)
	if recorder.Code == http.StatusUnauthorized {
		t.Fatal("data plane bound admin control authenticator")
	}
}

func TestDataSelfServiceModulesRequiresRoutes(t *testing.T) {
	if _, err := DataSelfServiceModules([]Module{{
		Name: "empty", Owner: OwnerControl, Auth: AuthControl, Prefix: "/api",
		Authenticate: func(c *gin.Context) {},
	}}); err == nil {
		t.Fatal("DataSelfServiceModules() accepted a module set without data routes")
	}
}

func TestMetricRouteStaysOffDataPlane(t *testing.T) {
	gin.SetMode(gin.TestMode)
	dataModules, err := DataSelfServiceModules(testPlaneModules())
	if err != nil {
		t.Fatalf("DataSelfServiceModules() error = %v", err)
	}
	engine := bindTestRegistry(t, dataModules...)
	for _, info := range engine.Routes() {
		if info.Path == MetricRoutePath {
			t.Fatal("metrics route appeared on data plane")
		}
	}
	route := MetricRoute(planeHandler(http.StatusOK))
	if route.Name != "control.metrics" || route.Path != "/metrics" || len(route.Methods) != 1 || route.Methods[0] != http.MethodGet {
		t.Fatalf("unexpected metric route: %+v", route)
	}
}
