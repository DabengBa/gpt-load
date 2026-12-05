package control

import (
	"net/http"

	"github.com/gin-gonic/gin"

	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/httproute"
	"gpt-load/internal/platform/i18n"
	"gpt-load/internal/platform/response"
)

const (
	controlRouteNotFoundMessageID    = "route.not_found"
	controlMethodNotAllowedMessageID = "route.method_not_allowed"
)

var (
	controlRouteNotFoundError = &app_errors.APIError{
		HTTPStatus: http.StatusNotFound,
		Code:       "ROUTE_NOT_FOUND",
		Message:    controlRouteNotFoundMessageID,
	}
	controlMethodNotAllowedError = &app_errors.APIError{
		HTTPStatus: http.StatusMethodNotAllowed,
		Code:       "METHOD_NOT_ALLOWED",
		Message:    controlMethodNotAllowedMessageID,
	}
)

// HTTPModule declares the complete authenticated control-plane HTTP surface.
func (s *Server) HTTPModule() httproute.Module {
	return httproute.Module{
		Name:              "control",
		Owner:             httproute.OwnerControl,
		Auth:              httproute.AuthControl,
		Prefix:            "/api",
		NamespacePrefixes: []string{"/api"},
		BeforeAuth:        gin.HandlersChain{i18n.Middleware()},
		Authenticate:      s.authenticate(),
		NotFound:          controlRouteNotFound,
		MethodNotAllowed:  controlMethodNotAllowed,
		Routes:            s.controlRoutes(),
	}
}

func (s *Server) controlRoutes() []httproute.Route {
	routes := make([]httproute.Route, 0, 64)
	for _, group := range [][]httproute.Route{
		s.controlRoutesPart1(), s.controlRoutesPart2(), s.controlRoutesPart3(),
	} {
		routes = append(routes, group...)
	}
	return routes
}

func controlRoute(
	name string,
	method string,
	path string,
	handlers ...gin.HandlerFunc,
) httproute.Route {
	return httproute.Route{
		Name:     name,
		Methods:  []string{method},
		Path:     path,
		Handlers: gin.HandlersChain(handlers),
	}
}

func controlRouteNotFound(c *gin.Context) {
	i18n.AttachRequestLanguage(c)
	response.ErrorI18nFromAPIError(
		c,
		controlRouteNotFoundError,
		controlRouteNotFoundMessageID,
	)
}

func controlMethodNotAllowed(c *gin.Context) {
	i18n.AttachRequestLanguage(c)
	response.ErrorI18nFromAPIError(
		c,
		controlMethodNotAllowedError,
		controlMethodNotAllowedMessageID,
	)
}
