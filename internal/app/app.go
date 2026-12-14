// Package app provides the 2.0 application lifecycle.
package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"sync"

	"gpt-load/internal/httplifecycle"
	"gpt-load/internal/platform/config"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
	"go.uber.org/dig"
	"gorm.io/gorm"
)

// App owns the process lifecycle, infrastructure resources, and runtime state.
type App struct {
	engine            *gin.Engine
	config            *config.Config
	db                *gorm.DB
	adminEngine       *AdminEngine
	adminHTTPHandler  http.Handler
	runtimeState      RuntimeStateLoader
	runtimeCheckpoint RuntimeStateCheckpoint
	lifecycle         *httplifecycle.Coordinator
	controlRuntime    ControlRuntime
	startupBootstrap  StartupBootstrap
	startupRecovery   StartupRecovery
	requestLogs       RequestLogRuntime
	executionRuntime  ExecutionRuntime
	debugCapture      DebugCaptureRuntime
	captureDatabase   CaptureDatabase
	listen            func(network, address string) (net.Listener, error)

	mu            sync.Mutex
	httpServer    *http.Server
	listener      net.Listener
	adminServer   *http.Server
	adminListener net.Listener
	serveErrors   chan error
	runtimeCancel context.CancelFunc
	runtimeDone   chan struct{}
}

// RuntimeStateLoader initializes the in-memory runtime state from persistence.
type RuntimeStateLoader interface {
	Load(context.Context) error
}

// StartupBootstrap ensures required persisted state exists before runtime loading.
type StartupBootstrap interface {
	EnsureInitialState(context.Context) error
}

// StartupRecovery restores durable post-commit control-plane side effects.
type StartupRecovery interface {
	DrainCommittedOperations(context.Context) error
}

// ControlRuntime runs background control-plane maintenance.
type ControlRuntime interface {
	Run(context.Context)
}

// RequestLogRuntime owns the asynchronous request log worker lifecycle.
type RequestLogRuntime interface {
	Start() error
	Stop(context.Context) error
}

// ExecutionRuntime owns provider-execution resources and starts a non-blocking
// shutdown so SDK workers cannot consume the process shutdown deadline.
type ExecutionRuntime interface {
	Start(context.Context) error
	BeginShutdown() <-chan struct{}
}

// DebugCaptureRuntime owns capture retention cleanup and shutdown admission.
type DebugCaptureRuntime interface {
	Start() error
	Stop(context.Context) error
}

// CaptureDatabase owns a database opened for debug capture history.
type CaptureDatabase interface {
	Close() error
}

// AppParams defines dependencies injected into App.
type AppParams struct {
	dig.In

	Engine            *gin.Engine
	AdminEngine       *AdminEngine `optional:"true"`
	AdminHandler      http.Handler `optional:"true"`
	Config            *config.Config
	DB                *gorm.DB
	StartupBootstrap  StartupBootstrap
	StartupRecovery   StartupRecovery `optional:"true"`
	RuntimeState      RuntimeStateLoader
	RuntimeCheckpoint RuntimeStateCheckpoint     `optional:"true"`
	Lifecycle         *httplifecycle.Coordinator `optional:"true"`
	ControlRuntime    ControlRuntime
	RequestLogs       RequestLogRuntime
	ExecutionRuntime  ExecutionRuntime    `optional:"true"`
	DebugCapture      DebugCaptureRuntime `optional:"true"`
	CaptureDatabase   CaptureDatabase     `optional:"true"`
}

// NewEngine creates the process HTTP engine and global middleware.
func NewEngine() (*gin.Engine, error) {
	return newEngine(nil)
}

// NewEngineWithLifecycle adds process-wide handler tracking used by the
// production shutdown coordinator.
func NewEngineWithLifecycle(lifecycle *httplifecycle.Coordinator) (*gin.Engine, error) {
	return newEngine(lifecycle)
}

func newEngine(lifecycle *httplifecycle.Coordinator) (*gin.Engine, error) {
	gin.SetMode(gin.ReleaseMode)
	engine := gin.New()
	engine.RedirectTrailingSlash = false
	if err := engine.SetTrustedProxies(nil); err != nil {
		return nil, fmt.Errorf("disable trusted proxies: %w", err)
	}
	engine.Use(recoveryMiddleware())
	if lifecycle != nil {
		engine.Use(lifecycle.TrackAll())
	}
	return engine, nil
}

// NewApp creates the application lifecycle manager.
func NewApp(params AppParams) *App {
	return &App{
		engine:            params.Engine,
		adminEngine:       params.AdminEngine,
		adminHTTPHandler:  params.AdminHandler,
		config:            params.Config,
		db:                params.DB,
		runtimeState:      params.RuntimeState,
		runtimeCheckpoint: params.RuntimeCheckpoint,
		lifecycle:         params.Lifecycle,
		controlRuntime:    params.ControlRuntime,
		startupBootstrap:  params.StartupBootstrap,
		startupRecovery:   params.StartupRecovery,
		requestLogs:       params.RequestLogs,
		executionRuntime:  params.ExecutionRuntime,
		debugCapture:      params.DebugCapture,
		captureDatabase:   params.CaptureDatabase,
		listen:            net.Listen,
		serveErrors:       make(chan error, 1),
	}
}

// Start initializes platform services, migrates the schema, and starts HTTP.
func (a *App) Start() error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.httpServer != nil {
		return fmt.Errorf("application is already started")
	}
	logrus.WithField("event", "startup.begin").Info("application startup started")
	if err := a.startServices(); err != nil {
		return err
	}

	address := serverAddress(a)
	listener, err := a.listen("tcp", address)
	if err != nil {
		return a.startupFailure("listen", fmt.Errorf("listen on %s: %w", address, err))
	}
	adminAddress := adminServerAddress(a)
	var adminListener net.Listener
	if adminAddress != "" {
		adminListener, err = a.listen("tcp", adminAddress)
		if err != nil {
			closeErr := listener.Close()
			return a.startupFailure("admin_listen", errors.Join(
				fmt.Errorf("listen on admin address %s: %w", adminAddress, err),
				wrapListenerCloseError(closeErr),
			))
		}
	}
	logListenerBound(listener.Addr().String(), adminAddress != "")
	if adminListener != nil {
		logrus.WithFields(logrus.Fields{
			"event":   "startup.admin_server_listen",
			"address": adminListener.Addr().String(),
		}).Info("admin HTTP listener bound")
	}
	if err := a.startRequestLogs(); err != nil {
		closeErr := listener.Close()
		if adminListener != nil {
			closeErr = errors.Join(closeErr, adminListener.Close())
		}
		return a.startupFailure("request_logs", errors.Join(err, wrapListenerCloseError(closeErr)))
	}
	a.startDebugCapture()
	a.launchRuntime(address, listener, adminAddress, adminListener)
	return nil
}

// ServeErrors reports an unexpected terminal error from the HTTP accept loop.
func (a *App) ServeErrors() <-chan error {
	return a.serveErrors
}

// Address returns the bound listener address after Start succeeds.
func (a *App) Address() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.listener == nil {
		return ""
	}
	return a.listener.Addr().String()
}

// AdminAddress returns the bound independent admin listener address. It is
// empty in single-port mode or before Start succeeds.
func (a *App) AdminAddress() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.adminListener == nil {
		return ""
	}
	return a.adminListener.Addr().String()
}

func (a *App) adminHandler() http.Handler {
	if a.adminEngine != nil {
		return a.adminEngine.Engine
	}
	return a.adminHTTPHandler
}

// Stop cancels active work, drains local state, and closes infrastructure.
func (a *App) Stop(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	state := a.stopState()
	executionShutdownDone := state.beginShutdown()
	var errs []error
	state.drainHTTP(ctx, &errs)
	state.closeListener(&errs)
	state.waitForRuntime(ctx, &errs)
	state.waitForHandlers(ctx, &errs)
	debugCaptureDrained := state.stopDebugCapture(ctx, &errs)
	state.saveCheckpoint()
	state.stopRequestLogs(ctx, &errs)
	state.observeExecutionShutdown(executionShutdownDone)
	a.closeDatabase(debugCaptureDrained, &errs)

	err := errors.Join(errs...)
	if err != nil {
		logrus.WithError(err).WithField("event", "shutdown.failed").Error("application shutdown finished with errors")
	} else {
		logrus.WithField("event", "shutdown.complete").Info("application shutdown completed")
	}
	return err
}

func (a *App) startupFailure(stage string, err error) error {
	logrus.WithFields(logrus.Fields{
		"event": "startup.failed",
		"stage": stage,
	}).WithError(err).Error("application startup failed")
	return err
}

func wrapListenerCloseError(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("close listener after request log startup failure: %w", err)
}
