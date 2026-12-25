package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"

	"github.com/sirupsen/logrus"
	"gpt-load/internal/platform/config"
)

// Only the running gateway opens the live WAL set. A host SQLite reader
// caused SIGBUS in the gateway's mapped WAL index even with mode=ro.
func (a *App) snapshot(ctx context.Context) error {
	path := filepath.Join(a.config.DataDir, ".online-snapshot.db")
	if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("snapshot destination not empty")
	}
	if err := a.db.WithContext(ctx).Exec("VACUUM INTO ?", path).Error; err != nil {
		_ = os.Remove(path)
		return err
	}
	return nil
}

func (a *App) serveSnapshots(ctx context.Context) {
	if a.config.DatabaseMetadata.Source != config.DatabaseSourceManaged {
		return
	}
	path := filepath.Join(a.config.DataDir, ".online-backup.sock")
	if info, err := os.Lstat(path); err == nil && info.Mode()&os.ModeSocket != 0 {
		_ = os.Remove(path)
	}
	listener, err := net.Listen("unix", path)
	if err != nil {
		logrus.WithError(err).Error("cannot listen for SQLite snapshot requests")
		return
	}
	defer func() {
		if err := listener.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
			logrus.WithError(err).Warn("closing SQLite snapshot listener")
		}
	}()
	stop := context.AfterFunc(ctx, func() { _ = listener.Close() })
	defer stop()
	for {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		if err := a.snapshot(ctx); err != nil {
			logrus.WithError(err).Error("SQLite snapshot failed")
		} else {
			if _, err := conn.Write([]byte("ok")); err != nil {
				logrus.WithError(err).Warn("writing SQLite snapshot reply")
			}
		}
		if err := conn.Close(); err != nil {
			logrus.WithError(err).Warn("closing SQLite snapshot connection")
		}
	}
}
