// Package httproute provides declarative HTTP route registration and fallback dispatch.
package httproute

import (
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"

	"github.com/gin-gonic/gin"
)

// Owner identifies the runtime surface that owns a route.
type Owner string

const (
	OwnerSystem  Owner = "system"
	OwnerControl Owner = "control"
	OwnerData    Owner = "data"
	OwnerWeb     Owner = "web"
)

// AuthPolicy identifies the authentication contract of a route module.
type AuthPolicy string

const (
	AuthNone      AuthPolicy = "none"
	AuthControl   AuthPolicy = "control"
	AuthAccessKey AuthPolicy = "access-key"
	// AuthAgent marks the control-owned Agent machine surface. It shares the
	// control owner but never shares the control authenticator or admin AUTH_KEY.
	AuthAgent AuthPolicy = "agent"

	ginMaximumHandlerChainLength = 63
)

// Route describes one semantic route, potentially available through multiple methods.
type Route struct {
	Name          string
	Methods       []string
	Path          string
	PathValidator func(*http.Request) bool
	Prepare       gin.HandlersChain
	Handlers      gin.HandlersChain
}

// Fallback describes the one optional application-wide fallback.
type Fallback struct {
	Name    string
	Match   func(*http.Request) bool
	Handler gin.HandlerFunc
}

// Module groups routes that share ownership, authentication, and fallback behavior.
type Module struct {
	Name              string
	Owner             Owner
	Auth              AuthPolicy
	Prefix            string
	NamespacePrefixes []string
	BeforeAuth        gin.HandlersChain
	Authenticate      gin.HandlerFunc
	Routes            []Route
	NotFound          gin.HandlerFunc
	MethodNotAllowed  gin.HandlerFunc
	Fallback          *Fallback
}

// RouteInfo is an immutable view of a registered route declaration.
type RouteInfo struct {
	ModuleName string
	RouteName  string
	Owner      Owner
	Auth       AuthPolicy
	Methods    []string
	Path       string
}

type compiledRoute struct {
	moduleIndex int
	routeIndex  int
	path        string
}

type namespaceBinding struct {
	moduleIndex int
	prefix      string
}

type runtimeRoute struct {
	moduleIndex int
	path        string
	methods     []string
	validator   func(*http.Request) bool
}

type routePattern struct {
	method string
	path   string
}

// Registry validates and binds a complete set of HTTP route modules.
type Registry struct {
	mu sync.Mutex

	modules    []Module
	routes     []compiledRoute
	routeInfos []RouteInfo
	namespaces []namespaceBinding
	fallback   *Fallback
	runtime    []runtimeRoute
	bound      bool
}

// NewRegistry validates modules without modifying a Gin engine.
func NewRegistry(modules ...Module) (*Registry, error) {
	registry := &Registry{
		modules: make([]Module, len(modules)),
	}
	moduleNames := make(map[string]struct{}, len(modules))
	routeNames := make(map[string]struct{})
	methodPaths := make(map[string]string)
	namespaceOwners := make(map[string]string)
	patterns := make([]routePattern, 0)

	for moduleIndex := range modules {
		module := cloneModule(modules[moduleIndex])
		if err := validateName("module", module.Name); err != nil {
			return nil, err
		}
		if _, exists := moduleNames[module.Name]; exists {
			return nil, fmt.Errorf("duplicate module name %q", module.Name)
		}
		moduleNames[module.Name] = struct{}{}
		if err := validateOwnerAuth(module); err != nil {
			return nil, fmt.Errorf("module %q: %w", module.Name, err)
		}
		if err := validatePrefix(module.Prefix); err != nil {
			return nil, fmt.Errorf("module %q prefix: %w", module.Name, err)
		}
		if err := validateHandlers("before-auth", module.BeforeAuth, true); err != nil {
			return nil, fmt.Errorf("module %q: %w", module.Name, err)
		}

		for _, prefix := range module.NamespacePrefixes {
			if err := validateStaticPrefix(prefix, true); err != nil {
				return nil, fmt.Errorf(
					"module %q namespace prefix %q: %w",
					module.Name,
					prefix,
					err,
				)
			}
			if owner, exists := namespaceOwners[prefix]; exists {
				return nil, fmt.Errorf(
					"duplicate namespace prefix %q in modules %q and %q",
					prefix,
					owner,
					module.Name,
				)
			}
			namespaceOwners[prefix] = module.Name
			registry.namespaces = append(registry.namespaces, namespaceBinding{
				moduleIndex: moduleIndex,
				prefix:      prefix,
			})
		}

		if module.Fallback != nil {
			if err := validateFallback(*module.Fallback); err != nil {
				return nil, fmt.Errorf("module %q: %w", module.Name, err)
			}
			if registry.fallback != nil {
				return nil, fmt.Errorf("multiple global fallbacks are not allowed")
			}
			fallbackCopy := *module.Fallback
			registry.fallback = &fallbackCopy
		}

		if err := registry.addModuleRoutes(module, moduleIndex, routeNames, methodPaths, &patterns); err != nil {
			return nil, err
		}
		registry.modules[moduleIndex] = module
	}

	sort.SliceStable(registry.namespaces, func(left, right int) bool {
		return len(registry.namespaces[left].prefix) > len(registry.namespaces[right].prefix)
	})
	if err := validateNamespaceOwnership(
		registry.modules,
		registry.routes,
		registry.namespaces,
	); err != nil {
		return nil, err
	}
	if err := validateGinPatterns(patterns); err != nil {
		return nil, err
	}
	return registry, nil
}

func (registry *Registry) addModuleRoutes(module Module, moduleIndex int, routeNames map[string]struct{}, methodPaths map[string]string, patterns *[]routePattern) error {
	for routeIndex := range module.Routes {
		route := module.Routes[routeIndex]
		if err := validateName("route", route.Name); err != nil {
			return fmt.Errorf("module %q: %w", module.Name, err)
		}
		if _, exists := routeNames[route.Name]; exists {
			return fmt.Errorf("duplicate route name %q", route.Name)
		}
		routeNames[route.Name] = struct{}{}
		if err := validateRoute(route); err != nil {
			return fmt.Errorf(
				"module %q route %q: %w",
				module.Name,
				route.Name,
				err,
			)
		}

		fullPath := module.Prefix + route.Path
		if err := validateRoutePattern(fullPath); err != nil {
			return fmt.Errorf(
				"module %q route %q full path %q: %w",
				module.Name,
				route.Name,
				fullPath,
				err,
			)
		}
		for _, method := range route.Methods {
			key := method + "\x00" + fullPath
			if existing, exists := methodPaths[key]; exists {
				return fmt.Errorf(
					"duplicate route pattern %s %s in routes %q and %q",
					method,
					fullPath,
					existing,
					route.Name,
				)
			}
			methodPaths[key] = route.Name
			*patterns = append(*patterns, routePattern{
				method: method,
				path:   fullPath,
			})
		}
		registry.routes = append(registry.routes, compiledRoute{
			moduleIndex: moduleIndex,
			routeIndex:  routeIndex,
			path:        fullPath,
		})
		registry.routeInfos = append(registry.routeInfos, RouteInfo{
			ModuleName: module.Name,
			RouteName:  route.Name,
			Owner:      module.Owner,
			Auth:       module.Auth,
			Methods:    append([]string(nil), route.Methods...),
			Path:       fullPath,
		})
	}
	return nil
}

// Routes returns defensive route metadata in declaration order.
func (registry *Registry) Routes() []RouteInfo {
	if registry == nil {
		return nil
	}
	result := make([]RouteInfo, len(registry.routeInfos))
	for index, route := range registry.routeInfos {
		result[index] = route
		result[index].Methods = append([]string(nil), route.Methods...)
	}
	return result
}

// Bind atomically preflights and then binds this registry to one Gin engine.
func (registry *Registry) Bind(engine *gin.Engine) error {
	if registry == nil {
		return fmt.Errorf("http route registry is nil")
	}
	registry.mu.Lock()
	defer registry.mu.Unlock()

	if engine == nil {
		return fmt.Errorf("gin engine is nil")
	}
	if registry.bound {
		return fmt.Errorf("HTTP route registry is already bound")
	}
	if len(engine.Handlers)+1 >= ginMaximumHandlerChainLength {
		return fmt.Errorf(
			"global HTTP fallback has too many handlers after engine middleware: %d",
			len(engine.Handlers)+1,
		)
	}

	existingRoutes := engine.Routes()
	if len(existingRoutes) != 0 {
		return fmt.Errorf(
			"HTTP route registry requires an empty Gin engine, found %d existing routes",
			len(existingRoutes),
		)
	}
	patterns := make([]routePattern, 0, len(registry.routeInfos))
	runtimeRoutes := make([]runtimeRoute, 0, len(registry.routes))
	for _, route := range registry.routes {
		module := registry.modules[route.moduleIndex]
		declaration := module.Routes[route.routeIndex]
		for _, method := range declaration.Methods {
			patterns = append(patterns, routePattern{method: method, path: route.path})
		}
		runtimeRoutes = append(runtimeRoutes, runtimeRoute{
			moduleIndex: route.moduleIndex,
			path:        route.path,
			methods:     append([]string(nil), declaration.Methods...),
			validator:   declaration.PathValidator,
		})
	}
	if err := validateGinPatterns(patterns); err != nil {
		return fmt.Errorf("preflight Gin engine routes: %w", err)
	}

	ownershipGuards := make([]gin.HandlerFunc, len(registry.routes))
	for routeIndex, route := range registry.routes {
		module := registry.modules[route.moduleIndex]
		declaration := module.Routes[route.routeIndex]
		ownershipGuards[routeIndex] = registry.staticPathOwnershipGuard(
			route.path,
			runtimeRoutes,
		)
		chainLength := len(engine.Handlers) + routeChainLength(
			module,
			declaration,
			ownershipGuards[routeIndex] != nil,
		)
		if chainLength >= ginMaximumHandlerChainLength {
			return fmt.Errorf(
				"module %q route %q has too many handlers after engine middleware: %d",
				module.Name,
				declaration.Name,
				chainLength,
			)
		}
	}

	for routeIndex, route := range registry.routes {
		module := registry.modules[route.moduleIndex]
		declaration := module.Routes[route.routeIndex]
		handlers := registry.routeHandlers(
			route.moduleIndex,
			declaration,
			ownershipGuards[routeIndex],
		)
		for _, method := range declaration.Methods {
			engine.Handle(method, route.path, handlers...)
		}
	}
	registry.runtime = runtimeRoutes
	engine.HandleMethodNotAllowed = true
	engine.NoRoute(registry.handleNoRoute)
	engine.NoMethod(registry.handleNoMethod)
	registry.bound = true
	return nil
}

func (registry *Registry) routeHandlers(
	moduleIndex int,
	route Route,
	ownershipGuard gin.HandlerFunc,
) gin.HandlersChain {
	module := registry.modules[moduleIndex]
	length := routeChainLength(module, route, ownershipGuard != nil)
	handlers := make(gin.HandlersChain, 0, length)
	if ownershipGuard != nil {
		handlers = append(handlers, ownershipGuard)
	}
	if route.PathValidator != nil {
		validator := route.PathValidator
		notFound := module.NotFound
		handlers = append(handlers, func(c *gin.Context) {
			if validator(c.Request) {
				return
			}
			invokeTerminal(c, http.StatusNotFound, notFound)
		})
	}
	handlers = append(handlers, module.BeforeAuth...)
	handlers = append(handlers, route.Prepare...)
	if module.Authenticate != nil {
		handlers = append(handlers, module.Authenticate)
	}
	handlers = append(handlers, route.Handlers...)
	return handlers
}

func routeChainLength(
	module Module,
	route Route,
	hasOwnershipGuard bool,
) int {
	length := len(module.BeforeAuth) + len(route.Prepare) + len(route.Handlers)
	if hasOwnershipGuard {
		length++
	}
	if route.PathValidator != nil {
		length++
	}
	if module.Authenticate != nil {
		length++
	}
	return length
}

func (registry *Registry) staticPathOwnershipGuard(
	matchedPattern string,
	routes []runtimeRoute,
) gin.HandlerFunc {
	owners := make(map[string][]int)
	for routeIndex, route := range routes {
		if route.path == matchedPattern ||
			!isStaticRoutePattern(route.path) ||
			!matchPattern(matchedPattern, route.path) {
			continue
		}
		owners[route.path] = append(owners[route.path], routeIndex)
	}
	if len(owners) == 0 {
		return nil
	}

	return func(c *gin.Context) {
		ownerRoutes, exists := owners[c.Request.URL.Path]
		if !exists {
			return
		}
		allowed := make(map[string]struct{})
		ownerModuleIndex := -1
		for _, routeIndex := range ownerRoutes {
			route := routes[routeIndex]
			if route.validator != nil && !route.validator(c.Request) {
				continue
			}
			if ownerModuleIndex < 0 {
				ownerModuleIndex = route.moduleIndex
			}
			for _, method := range route.methods {
				allowed[method] = struct{}{}
			}
		}
		if len(allowed) == 0 {
			return
		}
		if _, exists := allowed[c.Request.Method]; exists {
			return
		}

		methods := make([]string, 0, len(allowed))
		for method := range allowed {
			methods = append(methods, method)
		}
		sort.Strings(methods)
		c.Header("Allow", strings.Join(methods, ", "))
		var handler gin.HandlerFunc
		if ownerModuleIndex >= 0 {
			handler = registry.modules[ownerModuleIndex].MethodNotAllowed
		}
		invokeTerminal(c, http.StatusMethodNotAllowed, handler)
	}
}

func isStaticRoutePattern(pattern string) bool {
	for _, segment := range strings.Split(strings.TrimPrefix(pattern, "/"), "/") {
		if strings.HasPrefix(segment, ":") || strings.HasPrefix(segment, "*") {
			return false
		}
	}
	return true
}

func (registry *Registry) handleNoRoute(c *gin.Context) {
	for _, namespace := range registry.namespaces {
		if !namespaceMatches(namespace.prefix, c.Request.URL.Path) {
			continue
		}
		invokeTerminal(
			c,
			http.StatusNotFound,
			registry.modules[namespace.moduleIndex].NotFound,
		)
		return
	}
	if registry.fallback != nil && registry.fallback.Match(c.Request) {
		invokeTerminal(c, http.StatusNotFound, registry.fallback.Handler)
		return
	}
	invokeTerminal(c, http.StatusNotFound, nil)
}

func (registry *Registry) handleNoMethod(c *gin.Context) {
	ginAllowed := make(map[string]struct{})
	for _, method := range strings.Split(c.Writer.Header().Get("Allow"), ",") {
		method = strings.TrimSpace(method)
		if method != "" {
			ginAllowed[method] = struct{}{}
		}
	}

	validByMethod := make(map[string]int)
	bestByMethod := make(map[string]int, len(ginAllowed))
	bestSemantic := -1
	bestRaw := -1
	for routeIndex, route := range registry.runtime {
		if !matchPattern(route.path, c.Request.URL.Path) {
			continue
		}
		if moreSpecific(
			route.path,
			registry.runtime,
			bestRaw,
		) {
			bestRaw = routeIndex
		}
		for _, method := range route.methods {
			if _, exists := ginAllowed[method]; !exists {
				continue
			}
			currentIndex, exists := bestByMethod[method]
			if !exists || moreSpecific(route.path, registry.runtime, currentIndex) {
				bestByMethod[method] = routeIndex
			}
		}
	}
	for method, routeIndex := range bestByMethod {
		route := registry.runtime[routeIndex]
		if route.validator != nil && !route.validator(c.Request) {
			continue
		}
		validByMethod[method] = routeIndex
		if moreSpecific(route.path, registry.runtime, bestSemantic) {
			bestSemantic = routeIndex
		}
	}
	allowed := make(map[string]struct{}, len(validByMethod))
	for method, routeIndex := range validByMethod {
		if bestSemantic >= 0 && moreSpecific(
			registry.runtime[bestSemantic].path,
			registry.runtime,
			routeIndex,
		) {
			continue
		}
		allowed[method] = struct{}{}
	}

	if len(allowed) == 0 {
		c.Header("Allow", "")
		if bestRaw >= 0 {
			moduleIndex := registry.runtime[bestRaw].moduleIndex
			invokeTerminal(
				c,
				http.StatusNotFound,
				registry.modules[moduleIndex].NotFound,
			)
			return
		}
		registry.handleNoRoute(c)
		return
	}

	methods := make([]string, 0, len(allowed))
	for method := range allowed {
		methods = append(methods, method)
	}
	sort.Strings(methods)
	c.Header("Allow", strings.Join(methods, ", "))

	var handler gin.HandlerFunc
	if bestSemantic >= 0 {
		moduleIndex := registry.runtime[bestSemantic].moduleIndex
		if moduleIndex >= 0 {
			handler = registry.modules[moduleIndex].MethodNotAllowed
		}
	}
	invokeTerminal(c, http.StatusMethodNotAllowed, handler)
}

func invokeTerminal(c *gin.Context, status int, handler gin.HandlerFunc) {
	c.Abort()
	c.Status(status)
	if handler != nil {
		handler(c)
	}
}
