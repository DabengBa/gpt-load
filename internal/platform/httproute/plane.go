package httproute

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

// AccessKeySelfServiceRoutes identifies the existing read-only control routes
// that remain reachable on the data plane for AccessKey users.
var AccessKeySelfServiceRoutes = []string{
	"/api/auth/session",
	"/api/home",
	"/api/home/statistics",
	"/api/models",
	"/api/usage",
	"/api/logs",
	"/api/logs/:request_id",
}

// IsAccessKeySelfServicePath reports whether a control route path is an
// existing AccessKey self-service endpoint.
func IsAccessKeySelfServicePath(path string) bool {
	for _, candidate := range AccessKeySelfServiceRoutes {
		if path == candidate {
			return true
		}
	}
	return false
}

// AccessKeySelfServiceModule narrows an authenticated control module to the
// existing GET self-service routes. Authorization remains in the shared
// control authenticator, so this does not widen AccessKey permissions.
func AccessKeySelfServiceModule(module Module) Module {
	result := cloneModule(module)
	routes := make([]Route, 0, len(AccessKeySelfServiceRoutes))
	for _, route := range result.Routes {
		if strings.HasPrefix(route.Path, "/auth/") && route.Path != "/auth/session" {
			continue
		}
		if fullPath := result.Prefix + route.Path; IsAccessKeySelfServicePath(fullPath) {
			routes = append(routes, route)
		}
	}
	result.Routes = routes
	result.NamespacePrefixes = []string{"/api/auth/session", "/api/home", "/api/models", "/api/usage", "/api/logs"}
	result.Fallback = nil
	result.Name = module.Name + "-self-service"
	return result
}

// HealthModuleFrom extracts the system health surface from a complete module
// set so both listeners can expose the same unauthenticated health check.
func HealthModuleFrom(modules []Module) (Module, bool) {
	for _, candidate := range modules {
		if candidate.Owner != OwnerSystem || candidate.Name != "system" {
			continue
		}
		health := cloneModule(candidate)
		originalRoutes := health.Routes
		health.Routes = nil
		for _, route := range originalRoutes {
			if route.Name == "system.health" {
				health.Routes = append(health.Routes, route)
			}
		}
		health.NamespacePrefixes = []string{"/health"}
		return health, len(health.Routes) > 0
	}
	return Module{}, false
}

// DataSelfServiceModules builds the data-plane subset from a complete module
// set. It keeps system health, gateway data routes, and existing AccessKey
// self-service control routes while excluding admin-only modules.
func DataSelfServiceModules(modules []Module) ([]Module, error) {
	result := make([]Module, 0, len(modules))
	for _, candidate := range modules {
		switch candidate.Owner {
		case OwnerSystem:
			health, ok := HealthModuleFrom([]Module{candidate})
			if !ok {
				continue
			}
			result = append(result, health)
		case OwnerData:
			result = append(result, cloneModule(candidate))
		case OwnerControl:
			if candidate.Auth != AuthControl {
				continue
			}
			clone := AccessKeySelfServiceModule(candidate)
			if len(clone.Routes) == 0 {
				continue
			}
			result = append(result, clone)
		}
	}
	if len(result) == 0 {
		return nil, fmt.Errorf("no data-plane routes are available")
	}
	return result, nil
}

// MetricRoutePath is the canonical admin-plane Prometheus endpoint.
const MetricRoutePath = "/metrics"

// MetricRoute returns the admin-only metrics route backed by the handler
// supplied by the metrics package.
func MetricRoute(handler gin.HandlerFunc) Route {
	return Route{
		Name:     "control.metrics",
		Methods:  []string{http.MethodGet},
		Path:     MetricRoutePath,
		Handlers: gin.HandlersChain{handler},
	}
}
