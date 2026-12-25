package app

import (
	"context"
	"github.com/glebarez/sqlite"
	"gorm.io/gorm"
	"gpt-load/internal/platform/config"
	"io"
	"net"
	"path/filepath"
	"testing"
	"time"
)

func TestOnlineSnapshot(t *testing.T) {
	dir := t.TempDir()
	db, err := gorm.Open(sqlite.Open(filepath.Join(dir, "gpt-load.db")), &gorm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, _ := db.DB()
	defer func() {
		if err := sqlDB.Close(); err != nil {
			t.Errorf("closing sqlDB: %v", err)
		}
	}()
	for _, query := range []string{"PRAGMA journal_mode=WAL", "CREATE TABLE items(id INTEGER PRIMARY KEY)", "INSERT INTO items VALUES(42)"} {
		if err := db.Exec(query).Error; err != nil {
			t.Fatal(err)
		}
	}
	a := &App{db: db, config: &config.Config{DataDir: dir}}
	a.config.DatabaseMetadata.Source = config.DatabaseSourceManaged
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go a.serveSnapshots(ctx)
	var conn net.Conn
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); {
		conn, err = net.Dial("unix", filepath.Join(dir, ".online-backup.sock"))
		if err == nil {
			break
		}
		time.Sleep(time.Millisecond * 10)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := conn.Close(); err != nil {
			t.Errorf("closing socket: %v", err)
		}
	}()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
	reply, err := io.ReadAll(conn)
	if err != nil || string(reply) != "ok" {
		t.Fatalf("reply %q: %v", reply, err)
	}
	cancel()
	if err := db.Exec("ATTACH DATABASE ? AS copy", filepath.Join(dir, ".online-snapshot.db")).Error; err != nil {
		t.Fatal(err)
	}
	var id int
	if err := db.Raw("SELECT id FROM copy.items").Scan(&id).Error; err != nil || id != 42 {
		t.Fatalf("id=%d err=%v", id, err)
	}
	if err := a.snapshot(context.Background()); err == nil {
		t.Fatal("overwrote existing snapshot")
	}
}
