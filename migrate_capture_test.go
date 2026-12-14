package main

import (
	"bytes"
	"testing"
)

func TestCaptureMigrationCLIRequiresPaths(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := dispatchCommand([]string{"migrate-capture-db"}, &out, &errOut); code == 0 {
		t.Fatal("missing paths accepted")
	}
	if !bytes.Contains(errOut.Bytes(), []byte("--source")) {
		t.Fatalf("missing usage: %s", errOut.String())
	}
}
