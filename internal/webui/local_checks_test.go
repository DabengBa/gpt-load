package webui

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func localCheckCommands(t *testing.T) string {
	t.Helper()
	cmd := exec.Command("make", "-n", "check", "PNPM=pnpm", "GO=go")
	cmd.Dir = filepath.Join("..", "..")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("make -n check: %v\n%s", err, out)
	}
	return string(out)
}

func TestLocalCheckRunsDeploymentGoAndWebTests(t *testing.T) {
	content := localCheckCommands(t)
	for _, command := range []string{
		"scripts/test-release-with-lm-detector.py", "scripts/test-deploy.py",
		"go mod tidy -diff", "go vet ./...", "go test -count=1 . ./internal/...", "git --no-pager diff --check",
		"pnpm --dir web install --frozen-lockfile", "pnpm --dir web run lint", "pnpm --dir web run test", "pnpm --dir web run format", "pnpm --dir web run build",
	} {
		if strings.Count(content, command) != 1 {
			t.Errorf("make check must run %q once", command)
		}
	}
	if strings.Contains(content, "run type-check") {
		t.Fatal("make check duplicates web build type checking")
	}
	packageJSON := readRepositoryFile(t, "web/package.json")
	if !strings.Contains(packageJSON, `"build": "pnpm run type-check && vite build"`) {
		t.Fatal("web build script no longer includes the required type-check")
	}
}

func TestLocalGoFormattingFailsClosed(t *testing.T) {
	var script string
	for line := range strings.SplitSeq(localCheckCommands(t), "\n") {
		if strings.Contains(line, "gofmt") {
			script = line
			break
		}
	}
	if script == "" {
		t.Fatal("missing gofmt in make check")
	}
	root := t.TempDir()
	fakeBin := filepath.Join(root, "bin")
	if err := os.Mkdir(fakeBin, 0700); err != nil {
		t.Fatal(err)
	}
	fakeGofmt := filepath.Join(fakeBin, "gofmt")
	if err := os.WriteFile(fakeGofmt, []byte(`#!/usr/bin/env bash
case "${GOFMT_TEST_MODE}" in
  clean) exit 0 ;;
  unformatted) printf 'unformatted.go\n'; exit 0 ;;
  failed) exit 2 ;;
  *) exit 64 ;;
esac
`), 0o700); err != nil {
		t.Fatalf("write fake gofmt: %v", err)
	}

	for _, test := range []struct {
		name    string
		mode    string
		wantErr bool
	}{
		{name: "clean", mode: "clean"},
		{name: "unformatted", mode: "unformatted", wantErr: true},
		{name: "formatter failure", mode: "failed", wantErr: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			command := exec.Command("sh", "-c", "go() { echo \"$FAKE_ROOT\"; }; "+script)
			command.Env = append(
				os.Environ(),
				"GOFMT_TEST_MODE="+test.mode,
				"FAKE_ROOT="+root,
			)
			output, err := command.CombinedOutput()
			if (err != nil) != test.wantErr {
				t.Fatalf("Go formatting check error = %v, want error %t\n%s", err, test.wantErr, output)
			}
		})
	}
}
