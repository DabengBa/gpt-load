package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/sirupsen/logrus"

	"gpt-load/internal/platform/i18n"
	"gpt-load/internal/platform/version"
	"gpt-load/internal/storage"
)

func (a *App) startServices() error {
	if err := i18n.Init(); err != nil {
		return a.startupFailure("i18n", fmt.Errorf("initialize i18n: %w", err))
	}
	if err := storage.AutoMigrate(a.db); err != nil {
		return a.startupFailure("migration", err)
	}
	logrus.WithField("event", "startup.database_migrate").Info("database migration completed")
	if err := a.startupBootstrap.EnsureInitialState(context.Background()); err != nil {
		return a.startupFailure("bootstrap", fmt.Errorf("bootstrap initial state: %w", err))
	}
	logrus.WithField("event", "startup.bootstrap_complete").Info("initial control state ensured")
	if err := a.runtimeState.Load(context.Background()); err != nil {
		return a.startupFailure("runtime_state", fmt.Errorf("load runtime state: %w", err))
	}
	logrus.WithField("event", "startup.runtime_state_loaded").Info("runtime state loaded")
	if err := a.restoreStartupState(); err != nil {
		return err
	}
	if a.executionRuntime != nil {
		if err := a.executionRuntime.Start(context.Background()); err != nil {
			return a.startupFailure("execution_runtime", fmt.Errorf("start execution runtime: %w", err))
		}
		logrus.WithField("event", "startup.execution_runtime_start").Info("execution runtime started")
	}
	return nil
}

func (a *App) restoreStartupState() error {
	if a.startupRecovery != nil {
		if err := a.startupRecovery.DrainCommittedOperations(context.Background()); err != nil {
			return a.startupFailure("recovery", fmt.Errorf("recover committed control operations: %w", err))
		}
		logrus.WithField("event", "startup.operation_recovery").Info("committed control operations recovered")
	}
	if a.runtimeCheckpoint != nil {
		if err := a.runtimeCheckpoint.Restore(context.Background()); err != nil {
			logrus.WithError(err).WithField("event", "startup.checkpoint_restore").Warn(
				"runtime state checkpoint restore failed; continuing with database-backed state",
			)
		} else {
			logrus.WithField("event", "startup.checkpoint_restore").Info("runtime state checkpoint checked")
		}
	}
	return nil
}

func (a *App) startRequestLogs() error {
	if a.requestLogs == nil {
		return fmt.Errorf("start request logs: request log runtime is nil")
	}
	if err := a.requestLogs.Start(); err != nil {
		return fmt.Errorf("start request logs: %w", err)
	}
	logrus.WithField("event", "startup.request_log_start").Info("request log runtime started")
	return nil
}

func (a *App) startDebugCapture() {
	if a.debugCapture == nil {
		return
	}
	if err := a.debugCapture.Start(); err != nil {
		logrus.WithError(err).WithField("event", "startup.debug_capture_start").Warn(
			"debug capture cleanup runtime could not start; continuing without changing the data plane",
		)
		return
	}
	logrus.WithField("event", "startup.debug_capture_start").Info("debug capture runtime started")
}

func logListenerBound(address string, dualPort bool) {
	fields := logrus.Fields{
		"event":   "startup.server_listen",
		"address": address,
		"mode":    "single_port",
	}
	if dualPort {
		fields["mode"] = "dual_port_data"
	}
	logrus.WithFields(fields).Info("HTTP listener bound")
}

func (a *App) launchRuntime(address string, listener net.Listener, adminAddress string, adminListener net.Listener) {
	server := &http.Server{
		Addr:              address,
		Handler:           a.engine,
		ReadTimeout:       time.Duration(a.config.Server.ReadTimeout) * time.Second,
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       time.Duration(a.config.Server.IdleTimeout) * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	a.httpServer = server
	a.listener = listener
	if adminListener != nil {
		adminServer := &http.Server{
			Addr:              adminAddress,
			Handler:           a.adminHandler(),
			ReadTimeout:       time.Duration(a.config.Server.ReadTimeout) * time.Second,
			ReadHeaderTimeout: 30 * time.Second,
			IdleTimeout:       time.Duration(a.config.Server.IdleTimeout) * time.Second,
			MaxHeaderBytes:    1 << 20,
		}
		a.adminServer = adminServer
		a.adminListener = adminListener
		go func() {
			if err := adminServer.Serve(adminListener); err != nil && !errors.Is(err, http.ErrServerClosed) {
				a.serveErrors <- fmt.Errorf("serve admin HTTP: %w", err)
			}
		}()
	}
	runtimeContext, cancelRuntime := context.WithCancel(context.Background())
	runtimeDone := make(chan struct{})
	a.runtimeCancel = cancelRuntime
	a.runtimeDone = runtimeDone

	go func() {
		if err := server.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			a.serveErrors <- fmt.Errorf("serve HTTP: %w", err)
		}
	}()
	go func() {
		defer close(runtimeDone)
		logrus.WithField("event", "startup.control_runtime_start").Info("control runtime started")
		snapshotDone := make(chan struct{})
		go func() {
			defer close(snapshotDone)
			a.serveSnapshots(runtimeContext)
		}()
		a.controlRuntime.Run(runtimeContext)
		cancelRuntime()
		<-snapshotDone
	}()
	logrus.WithFields(logrus.Fields{
		"event":   "startup.ready",
		"address": listener.Addr().String(),
		"version": version.Version,
	}).Info("GPT-Load 2.0 server started")
}

func serverAddress(a *App) string {
	return net.JoinHostPort(a.config.Server.Host, strconv.Itoa(a.config.Server.Port))
}

func adminServerAddress(a *App) string {
	if a.config.Server.AdminPort == 0 {
		return ""
	}
	return net.JoinHostPort(a.config.Server.AdminHost, strconv.Itoa(a.config.Server.AdminPort))
}
