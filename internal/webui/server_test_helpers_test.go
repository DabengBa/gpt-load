package webui

import (
	"testing"
	"testing/fstest"
)

func TestNewServerReturnsError(t *testing.T) {
	server, err := newServer(fstest.MapFS{
		"dist/index.html": &fstest.MapFile{Data: []byte("<!doctype html>")},
	}, "dist")
	if err != nil {
		t.Fatalf("newServer() error = %v", err)
	}
	if server == nil {
		t.Fatal("newServer() = nil, want a server")
	}
}
