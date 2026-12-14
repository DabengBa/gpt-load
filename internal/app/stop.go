package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"time"

	"github.com/sirupsen/logrus"

	"gpt-load/internal/httplifecycle"
)

type stopState struct {
	server            *http.Server
	listener          net.Listener
	adminServer       *http.Server
	adminListener     net.Listener
	cancelRuntime     context.CancelFunc
	runtimeDone       <-chan struct{}
	requestLogs       RequestLogRuntime
	executionRuntime  ExecutionRuntime
	debugCapture      DebugCaptureRuntime
	runtimeCheckpoint RuntimeStateCheckpoint
	lifecycle         *httplifecycle.Coordinator
}

func (a *App) stopState() stopState {
	a.mu.Lock()
	defer a.mu.Unlock()
	return stopState{
		server:            a.httpServer,
		listener:          a.listener,
		adminServer:       a.adminServer,
		adminListener:     a.adminListener,
		cancelRuntime:     a.runtimeCancel,
		runtimeDone:       a.runtimeDone,
		requestLogs:       a.requestLogs,
		executionRuntime:  a.executionRuntime,
		debugCapture:      a.debugCapture,
		runtimeCheckpoint: a.runtimeCheckpoint,
		lifecycle:         a.lifecycle,
	}
}

func (s stopState) beginShutdown() <-chan struct{} {
	if s.lifecycle != nil {
		s.lifecycle.BeginShutdown()
		logrus.WithField("event", "shutdown.http_requests_cancel").Info("active HTTP requests canceled")
	}
	if s.cancelRuntime != nil {
		s.cancelRuntime()
	}
	if s.executionRuntime != nil {
		return s.executionRuntime.BeginShutdown()
	}
	return nil
}

func (s stopState) drainHTTP(ctx context.Context, errs *[]error) {
	s.drainServer(ctx, errs, "data", s.server)
	s.drainServer(ctx, errs, "admin", s.adminServer)
}

func (s stopState) drainServer(ctx context.Context, errs *[]error, name string, server *http.Server) {
	if server == nil {
		return
	}
	if err := server.Shutdown(ctx); err != nil {
		*errs = append(*errs, fmt.Errorf("shut down %s HTTP server: %w", name, err))
		logrus.WithError(err).WithFields(logrus.Fields{
			"event":   "shutdown.http_drain",
			"plane":   name,
			"outcome": "forced",
		}).Warn("HTTP server graceful drain timed out")
		if closeErr := server.Close(); closeErr != nil {
			*errs = append(*errs, fmt.Errorf("force close %s HTTP server: %w", name, closeErr))
		}
		return
	}
	logrus.WithFields(logrus.Fields{
		"event":   "shutdown.http_drain",
		"plane":   name,
		"outcome": "graceful",
	}).Info("HTTP server drain completed")
}

func (s stopState) closeListener(errs *[]error) {
	s.closeOneListener(errs, "data", s.listener)
	s.closeOneListener(errs, "admin", s.adminListener)
}

func (s stopState) closeOneListener(errs *[]error, name string, listener net.Listener) {
	if listener == nil {
		return
	}
	if err := listener.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
		*errs = append(*errs, fmt.Errorf("close %s HTTP listener: %w", name, err))
	}
}

func (s stopState) waitForRuntime(ctx context.Context, errs *[]error) {
	if s.runtimeDone == nil {
		return
	}
	select {
	case <-s.runtimeDone:
		logrus.WithField("event", "shutdown.control_runtime_stop").Info("control runtime drain completed")
	case <-ctx.Done():
		*errs = append(*errs, fmt.Errorf("wait for control runtime: %w", ctx.Err()))
		logrus.WithError(ctx.Err()).WithFields(logrus.Fields{
			"event":   "shutdown.control_runtime_stop",
			"outcome": "forced",
		}).Warn("control runtime did not drain before shutdown deadline")
	}
}

func (s stopState) waitForHandlers(ctx context.Context, errs *[]error) {
	if s.lifecycle == nil {
		return
	}
	waitErr := s.lifecycle.Wait(ctx)
	if waitErr != nil {
		*errs = append(*errs, fmt.Errorf("wait for HTTP handlers: %w", waitErr))
		logrus.WithError(waitErr).WithFields(logrus.Fields{
			"event":   "shutdown.http_handlers_drained",
			"outcome": "forced",
		}).Warn("HTTP handlers did not drain before shutdown deadline")
		return
	}
	logrus.WithField("event", "shutdown.http_handlers_drained").Info("HTTP handlers drained")
}

func (s stopState) stopDebugCapture(ctx context.Context, errs *[]error) bool {
	if s.debugCapture == nil {
		return true
	}
	captureCtx := ctx
	cancelCapture := func() {}
	if deadline, ok := ctx.Deadline(); ok && s.requestLogs != nil {
		// Preserve part of the remaining shutdown budget for durable logs.
		captureCtx, cancelCapture = context.WithDeadline(ctx, time.Now().Add(time.Until(deadline)/2))
	}
	err := s.debugCapture.Stop(captureCtx)
	cancelCapture()
	if err != nil {
		*errs = append(*errs, fmt.Errorf("stop debug capture runtime: %w", err))
		logrus.WithError(err).WithFields(logrus.Fields{
			"event":   "shutdown.debug_capture_drain",
			"outcome": "forced",
		}).Warn("debug capture runtime did not drain cleanly")
		return false
	}
	logrus.WithField("event", "shutdown.debug_capture_drain").Info("debug capture runtime drained")
	return true
}

func (s stopState) saveCheckpoint() {
	if s.runtimeCheckpoint == nil {
		return
	}
	if err := s.runtimeCheckpoint.Save(context.Background()); err != nil {
		logrus.WithError(err).WithField("event", "shutdown.checkpoint_save").Warn(
			"runtime state checkpoint could not be saved; continuing shutdown",
		)
		return
	}
	logrus.WithField("event", "shutdown.checkpoint_save").Info("runtime state checkpoint saved")
}

func (s stopState) stopRequestLogs(ctx context.Context, errs *[]error) {
	if s.requestLogs == nil {
		return
	}
	if err := s.requestLogs.Stop(ctx); err != nil {
		*errs = append(*errs, fmt.Errorf("stop request logs: %w", err))
		logrus.WithError(err).WithFields(logrus.Fields{
			"event":   "shutdown.request_log_drain",
			"outcome": "forced",
		}).Warn("request log runtime did not drain cleanly")
		return
	}
	logrus.WithField("event", "shutdown.request_log_drain").Info("request log runtime drained")
}

func (s stopState) observeExecutionShutdown(done <-chan struct{}) {
	if done == nil {
		return
	}
	select {
	case <-done:
		logrus.WithField("event", "shutdown.execution_runtime").Info("execution runtime stopped")
	default:
		logrus.WithFields(logrus.Fields{
			"event":   "shutdown.execution_runtime",
			"outcome": "detached",
		}).Warn("execution runtime is still stopping; process exit will release remaining connections")
	}
}

func (a *App) closeDatabase(drained bool, errs *[]error) {
	if a.captureDatabase != nil {
		if !drained {
			logrus.WithField("event", "shutdown.capture_database_close").Warn(
				"capture database remains open because debug capture runtime did not drain; retry shutdown after capture work finishes",
			)
		} else {
			if err := a.captureDatabase.Close(); err != nil {
				*errs = append(*errs, fmt.Errorf("close capture database: %w", err))
				logrus.WithError(err).WithField("event", "shutdown.capture_database_close").Warn("capture database close failed")
			} else {
				logrus.WithField("event", "shutdown.capture_database_close").Info("capture database closed")
			}
		}
	}
	if a.db == nil {
		return
	}
	sqlDB, err := a.db.DB()
	if err != nil {
		*errs = append(*errs, fmt.Errorf("get database connection pool: %w", err))
		logrus.WithError(err).WithField("event", "shutdown.database_close").Warn("database connection pool unavailable during shutdown")
		return
	}
	if err := sqlDB.Close(); err != nil {
		*errs = append(*errs, fmt.Errorf("close database: %w", err))
		logrus.WithError(err).WithField("event", "shutdown.database_close").Warn("database close failed")
		return
	}
	logrus.WithField("event", "shutdown.database_close").Info("database closed")
}
