package httproute

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

func cloneModule(module Module) Module {
	result := module
	result.NamespacePrefixes = append([]string(nil), module.NamespacePrefixes...)
	result.BeforeAuth = append(gin.HandlersChain(nil), module.BeforeAuth...)
	result.Routes = make([]Route, len(module.Routes))
	for index, route := range module.Routes {
		result.Routes[index] = route
		result.Routes[index].Methods = append([]string(nil), route.Methods...)
		result.Routes[index].Prepare = append(gin.HandlersChain(nil), route.Prepare...)
		result.Routes[index].Handlers = append(gin.HandlersChain(nil), route.Handlers...)
	}
	if module.Fallback != nil {
		fallback := *module.Fallback
		result.Fallback = &fallback
	}
	return result
}

func validateNamespaceOwnership(
	modules []Module,
	routes []compiledRoute,
	namespaces []namespaceBinding,
) error {
	for _, route := range routes {
		for _, namespace := range namespaces {
			if namespace.moduleIndex == route.moduleIndex ||
				!patternIntersectsNamespace(route.path, namespace.prefix) {
				continue
			}
			if routeIsInsideLongerOwnedNamespace(
				route,
				namespace,
				namespaces,
			) {
				continue
			}
			return fmt.Errorf(
				"module %q route %q pattern %q intersects namespace %q owned by module %q",
				modules[route.moduleIndex].Name,
				modules[route.moduleIndex].Routes[route.routeIndex].Name,
				route.path,
				namespace.prefix,
				modules[namespace.moduleIndex].Name,
			)
		}
	}
	return nil
}

func routeIsInsideLongerOwnedNamespace(
	route compiledRoute,
	foreign namespaceBinding,
	namespaces []namespaceBinding,
) bool {
	for _, candidate := range namespaces {
		if candidate.moduleIndex != route.moduleIndex ||
			len(candidate.prefix) <= len(foreign.prefix) ||
			!namespaceMatches(foreign.prefix, candidate.prefix) {
			continue
		}
		if namespaceContainsPattern(candidate.prefix, route.path) {
			return true
		}
	}
	return false
}

func patternIntersectsNamespace(pattern, prefix string) bool {
	if prefix == "/" {
		return true
	}
	patternSegments := strings.Split(strings.TrimPrefix(pattern, "/"), "/")
	prefixSegments := strings.Split(strings.TrimPrefix(prefix, "/"), "/")
	for index, segment := range patternSegments {
		if strings.HasPrefix(segment, "*") {
			return true
		}
		if index >= len(prefixSegments) {
			return true
		}
		if strings.HasPrefix(segment, ":") {
			continue
		}
		if segment != prefixSegments[index] {
			return false
		}
	}
	return len(patternSegments) == len(prefixSegments)
}

func namespaceContainsPattern(prefix, pattern string) bool {
	if prefix == "/" {
		return true
	}
	prefixSegments := strings.Split(strings.TrimPrefix(prefix, "/"), "/")
	patternSegments := strings.Split(strings.TrimPrefix(pattern, "/"), "/")
	if len(patternSegments) < len(prefixSegments) {
		return false
	}
	for index, segment := range prefixSegments {
		if patternSegments[index] != segment {
			return false
		}
	}
	return true
}

func validateOwnerAuth(module Module) error {
	var required []AuthPolicy
	switch module.Owner {
	case OwnerSystem, OwnerWeb:
		required = []AuthPolicy{AuthNone}
	case OwnerControl:
		required = []AuthPolicy{AuthControl, AuthAgent}
	case OwnerData:
		required = []AuthPolicy{AuthAccessKey}
	default:
		return fmt.Errorf("invalid owner %q", module.Owner)
	}
	// AuthAgent is a control-owned policy: it must never authenticate the data
	// plane, the SPA, or the system surface.
	if module.Auth == AuthAgent && module.Owner != OwnerControl {
		return fmt.Errorf(
			"auth policy %q is only valid for owner %q, got owner %q",
			AuthAgent,
			OwnerControl,
			module.Owner,
		)
	}
	if !slicesContainAuthPolicy(required, module.Auth) {
		return fmt.Errorf(
			"owner %q requires auth policy %q, got %q",
			module.Owner,
			required[0],
			module.Auth,
		)
	}
	if module.Auth == AuthNone && module.Authenticate != nil {
		return fmt.Errorf("auth policy %q forbids an authenticator", module.Auth)
	}
	if module.Auth != AuthNone && module.Authenticate == nil {
		return fmt.Errorf("auth policy %q requires an authenticator", module.Auth)
	}
	return nil
}

func slicesContainAuthPolicy(policies []AuthPolicy, candidate AuthPolicy) bool {
	for _, policy := range policies {
		if policy == candidate {
			return true
		}
	}
	return false
}

func validateRoute(route Route) error {
	if len(route.Methods) == 0 {
		return fmt.Errorf("at least one method is required")
	}
	methods := make(map[string]struct{}, len(route.Methods))
	for _, method := range route.Methods {
		if !validMethod(method) {
			return fmt.Errorf("invalid HTTP method %q", method)
		}
		if method != strings.ToUpper(method) {
			return fmt.Errorf("HTTP method %q must be uppercase", method)
		}
		if _, exists := methods[method]; exists {
			return fmt.Errorf("duplicate HTTP method %q", method)
		}
		methods[method] = struct{}{}
	}
	if err := validateRoutePattern(route.Path); err != nil {
		return err
	}
	if err := validateHandlers("prepare", route.Prepare, true); err != nil {
		return err
	}
	if err := validateHandlers("route", route.Handlers, false); err != nil {
		return err
	}
	return nil
}

func validateFallback(fallback Fallback) error {
	if err := validateName("fallback", fallback.Name); err != nil {
		return err
	}
	if fallback.Match == nil {
		return fmt.Errorf("fallback %q requires a matcher", fallback.Name)
	}
	if fallback.Handler == nil {
		return fmt.Errorf("fallback %q requires a handler", fallback.Name)
	}
	return nil
}

func validateName(kind, name string) error {
	if name == "" || strings.TrimSpace(name) != name {
		return fmt.Errorf("%s name must be non-empty without surrounding whitespace", kind)
	}
	return nil
}

func validateHandlers(kind string, handlers gin.HandlersChain, optional bool) error {
	if !optional && len(handlers) == 0 {
		return fmt.Errorf("%s handler chain is empty", kind)
	}
	for index, handler := range handlers {
		if handler == nil {
			return fmt.Errorf("%s handler %d is nil", kind, index)
		}
	}
	return nil
}

func validatePrefix(prefix string) error {
	if prefix == "" {
		return nil
	}
	if prefix == "/" {
		return fmt.Errorf("root prefix must be represented by an empty string")
	}
	return validateStaticPrefix(prefix, false)
}

func validateStaticPrefix(prefix string, allowRoot bool) error {
	if prefix == "" || !strings.HasPrefix(prefix, "/") {
		return fmt.Errorf("must be an absolute path")
	}
	if prefix == "/" {
		if allowRoot {
			return nil
		}
		return fmt.Errorf("root prefix is not allowed")
	}
	if strings.HasSuffix(prefix, "/") {
		return fmt.Errorf("must not have a trailing slash")
	}
	if strings.ContainsAny(prefix, "?#\\:*") {
		return fmt.Errorf("must be a static path without query, fragment, or wildcard")
	}
	for _, segment := range strings.Split(strings.TrimPrefix(prefix, "/"), "/") {
		if segment == "" || segment == "." || segment == ".." {
			return fmt.Errorf("contains a non-canonical path segment")
		}
	}
	return nil
}

func validateRoutePattern(pattern string) error {
	if pattern == "" || !strings.HasPrefix(pattern, "/") {
		return fmt.Errorf("path must be absolute")
	}
	if pattern != "/" && strings.HasSuffix(pattern, "/") {
		return fmt.Errorf("path must not have a trailing slash")
	}
	if strings.ContainsAny(pattern, "?#\\") {
		return fmt.Errorf("path contains query, fragment, or backslash")
	}
	if pattern == "/" {
		return nil
	}

	wildcardNames := make(map[string]struct{})
	segments := strings.Split(strings.TrimPrefix(pattern, "/"), "/")
	for index, segment := range segments {
		if segment == "" || segment == "." || segment == ".." {
			return fmt.Errorf("path contains a non-canonical segment")
		}
		if segment[0] != ':' && segment[0] != '*' {
			if strings.ContainsAny(segment, ":*") {
				return fmt.Errorf("wildcard must occupy its complete path segment")
			}
			continue
		}
		name := segment[1:]
		if !validWildcardName(name) {
			return fmt.Errorf("invalid wildcard name %q", name)
		}
		if _, exists := wildcardNames[name]; exists {
			return fmt.Errorf("duplicate wildcard name %q", name)
		}
		wildcardNames[name] = struct{}{}
		if segment[0] == '*' && index != len(segments)-1 {
			return fmt.Errorf("catch-all wildcard must be the final segment")
		}
	}
	return nil
}

func validWildcardName(name string) bool {
	if name == "" {
		return false
	}
	for _, character := range name {
		if (character >= 'a' && character <= 'z') ||
			(character >= 'A' && character <= 'Z') ||
			(character >= '0' && character <= '9') ||
			character == '_' ||
			character == '-' {
			continue
		}
		return false
	}
	return true
}

func validMethod(method string) bool {
	if method == "" {
		return false
	}
	for index := 0; index < len(method); index++ {
		character := method[index]
		if (character >= 'a' && character <= 'z') ||
			(character >= 'A' && character <= 'Z') ||
			(character >= '0' && character <= '9') ||
			strings.ContainsRune("!#$%&'*+-.^_`|~", rune(character)) {
			continue
		}
		return false
	}
	return true
}

func validateGinPatterns(patterns []routePattern) (err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("gin route pattern conflict: %v", recovered)
		}
	}()
	engine := gin.New()
	handler := func(c *gin.Context) {
		c.Status(http.StatusNoContent)
	}
	for _, pattern := range patterns {
		engine.Handle(pattern.method, pattern.path, handler)
	}
	return nil
}

func matchPattern(pattern, requestPath string) bool {
	if pattern == "/" {
		return requestPath == "/"
	}
	if requestPath == "/" || !strings.HasPrefix(requestPath, "/") {
		return false
	}
	patternSegments := strings.Split(strings.TrimPrefix(pattern, "/"), "/")
	pathSegments := strings.Split(strings.TrimPrefix(requestPath, "/"), "/")
	pathIndex := 0
	for patternIndex, segment := range patternSegments {
		if segment[0] == '*' {
			return patternIndex == len(patternSegments)-1 && pathIndex < len(pathSegments)
		}
		if pathIndex >= len(pathSegments) {
			return false
		}
		if segment[0] == ':' {
			if pathSegments[pathIndex] == "" {
				return false
			}
		} else if segment != pathSegments[pathIndex] {
			return false
		}
		pathIndex++
	}
	return pathIndex == len(pathSegments)
}

func namespaceMatches(prefix, requestPath string) bool {
	if prefix == "/" {
		return strings.HasPrefix(requestPath, "/")
	}
	return requestPath == prefix || strings.HasPrefix(requestPath, prefix+"/")
}

func moreSpecific(
	path string,
	routes []runtimeRoute,
	currentIndex int,
) bool {
	if currentIndex < 0 {
		return true
	}
	currentSegments := strings.Split(strings.TrimPrefix(routes[currentIndex].path, "/"), "/")
	candidateSegments := strings.Split(strings.TrimPrefix(path, "/"), "/")
	sharedLength := min(len(candidateSegments), len(currentSegments))
	for index := range sharedLength {
		candidateRank := routeSegmentSpecificity(candidateSegments[index])
		currentRank := routeSegmentSpecificity(currentSegments[index])
		if candidateRank != currentRank {
			return candidateRank > currentRank
		}
	}
	return len(candidateSegments) > len(currentSegments)
}

func routeSegmentSpecificity(segment string) int {
	switch {
	case strings.HasPrefix(segment, "*"):
		return 0
	case strings.HasPrefix(segment, ":"):
		return 1
	default:
		return 2
	}
}
