package control

import (
	"github.com/gin-gonic/gin"

	"gpt-load/internal/metrics"
	"gpt-load/internal/platform/httproute"
	"gpt-load/internal/platform/i18n"
)

// MetricsModule exposes the Prometheus scrape endpoint through the same
// control authenticator as the management API. Callers decide whether the
// endpoint is enabled and which listener receives the module.
func (s *Server) MetricsModule(enabled bool) httproute.Module {
	module := httproute.Module{
		Name:              "metrics",
		Owner:             httproute.OwnerControl,
		Auth:              httproute.AuthControl,
		NamespacePrefixes: []string{httproute.MetricRoutePath},
		BeforeAuth:        gin.HandlersChain{i18n.Middleware()},
		Authenticate:      s.authenticate(),
		NotFound:          controlRouteNotFound,
		MethodNotAllowed:  controlMethodNotAllowed,
	}
	if enabled {
		module.Routes = []httproute.Route{httproute.MetricRoute(metrics.NewHandler())}
	}
	return module
}

// MetricRoutePath is the admin-plane Prometheus endpoint.
const MetricRoutePath = httproute.MetricRoutePath
