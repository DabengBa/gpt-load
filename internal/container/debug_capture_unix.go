//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package container

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"
	"go.uber.org/dig"
	"gorm.io/gorm"

	"gpt-load/internal/app"
	"gpt-load/internal/control"
	"gpt-load/internal/debugcapture"
	"gpt-load/internal/gateway"
	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/storage"
)

type debugCaptureDatabase struct {
	db        *gorm.DB
	noHistory bool
}

type emptyCaptureHistory struct{}

func (emptyCaptureHistory) QuerySessions(debugcapture.SessionQuery) ([]debugcapture.SessionRecord, error) {
	return []debugcapture.SessionRecord{}, nil
}

func (emptyCaptureHistory) ReadSession(string) (debugcapture.SessionRecord, error) {
	return debugcapture.SessionRecord{}, debugcapture.ErrNotFound
}

func (emptyCaptureHistory) ExportZIP(string, io.Writer) error {
	return debugcapture.ErrNotFound
}

func (database *debugCaptureDatabase) Close() error {
	if database == nil || database.db == nil {
		return nil
	}
	sqlDB, err := database.db.DB()
	if err != nil {
		return err
	}
	return sqlDB.Close()
}

func openContainerCaptureDatabase(cfg *config.Config) (*debugCaptureDatabase, error) {
	path := filepath.Join(cfg.DataDir, "capture.db")
	_, statErr := os.Stat(path)
	missing := errors.Is(statErr, os.ErrNotExist)
	if strings.TrimSpace(cfg.DatabaseDSN) != "" {
		same, err := storage.SameCaptureFile(cfg.DatabaseDSN, path)
		if err != nil {
			logrus.WithError(err).WithField("event", "debug_capture.degraded").Warn(
				"capture database alias could not be verified; continuing to forward requests",
			)
			return &debugCaptureDatabase{}, nil
		}
		if same {
			logrus.WithField("event", "debug_capture.degraded").Warn(
				"capture database points at the main database; continuing to forward requests",
			)
			return &debugCaptureDatabase{}, nil
		}
	}
	if !cfg.DebugCaptureEnabled && missing {
		return &debugCaptureDatabase{noHistory: true}, nil
	}
	db, err := storage.OpenCaptureDatabase(path)
	if err != nil {
		logrus.WithError(err).WithField("event", "debug_capture.degraded").Warn(
			"capture database unavailable; continuing to forward requests",
		)
		return &debugCaptureDatabase{}, nil
	}
	return &debugCaptureDatabase{db: db}, nil
}

func provideDebugCapture(container *dig.Container) error {
	providers := []any{
		func(cfg *config.Config) (*debugCaptureDatabase, error) {
			return openContainerCaptureDatabase(cfg)
		},
		func(database *debugCaptureDatabase) app.CaptureDatabase {
			return database
		},
		func(cfg *config.Config) *capturebudget.Budget {
			return capturebudget.New(cfg.DebugCaptureMaxPendingBytes)
		},
		func(database *debugCaptureDatabase, budget *capturebudget.Budget) (*debugcapture.Store, error) {
			if database == nil || database.db == nil {
				return nil, nil
			}
			store, err := debugcapture.New(database.db)
			if err != nil {
				return nil, err
			}
			store.SetCaptureBudget(budget)
			return store, nil
		},
		func(cfg *config.Config, store *debugcapture.Store) *debugcapture.Runtime {
			runtime := debugcapture.NewRuntime(cfg.DebugCaptureEnabled, store)
			runtime.SetMaxStorageBytes(cfg.DebugCaptureMaxStorageBytes)
			return runtime
		},
		func(runtime *debugcapture.Runtime) app.DebugCaptureRuntime {
			return runtime
		},
	}
	for _, provider := range providers {
		if err := container.Provide(provider); err != nil {
			return err
		}
	}
	return nil
}

func configureDebugCapture(container *dig.Container) error {
	return container.Invoke(func(
		cfg *config.Config,
		database *debugCaptureDatabase,
		store *debugcapture.Store,
		budget *capturebudget.Budget,
		runtime *debugcapture.Runtime,
		service *control.Service,
		gatewayHandler *gateway.Handler,
		engine *gin.Engine,
	) error {
		if store != nil {
			service.SetDebugCaptureReader(store)
		} else if database != nil && database.noHistory {
			service.SetDebugCaptureReader(emptyCaptureHistory{})
		} else {
			logrus.WithField("event", "debug_capture.degraded").Warn("capture history is unavailable")
		}
		service.SetDebugCaptureHealthReader(runtime)
		gatewayHandler.SetCaptureBudget(budget)
		if cfg.DebugCaptureEnabled {
			if store == nil {
				logrus.WithField("event", "debug_capture.degraded").Warn("capture is unavailable; continuing to forward requests")
				engine.Use(gatewayHandler.CaptureMiddleware())
				return nil
			}
			captureFactory := newDebugCaptureFactory(store, runtime)
			service.SetProbeCaptureFactory(captureFactory)
			gatewayHandler.SetCaptureFactory(captureFactory)
		}
		engine.Use(gatewayHandler.CaptureMiddleware())
		return nil
	})
}
