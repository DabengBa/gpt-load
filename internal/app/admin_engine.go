package app

import "github.com/gin-gonic/gin"

import "gpt-load/internal/httplifecycle"

// AdminEngine is a distinct engine type so the container can inject both the
// data and admin listeners without a duplicate *gin.Engine provider.
type AdminEngine struct {
	*gin.Engine
}

// NewAdminEngineWithLifecycle creates the admin-plane engine with the same
// process-wide middleware as the data engine.
func NewAdminEngineWithLifecycle(lifecycle *httplifecycle.Coordinator) (*AdminEngine, error) {
	engine, err := newEngine(lifecycle)
	if err != nil {
		return nil, err
	}
	return &AdminEngine{Engine: engine}, nil
}
