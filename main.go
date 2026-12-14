// Package main provides the GPT-Load 2.0 process entry point.
package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"

	"github.com/sirupsen/logrus"
)

func main() {
	if len(os.Args) > 1 {
		os.Exit(dispatchCommand(os.Args[1:], os.Stdout, os.Stderr))
	}
	if err := runServer(); err != nil {
		logrus.WithError(err).Error("GPT-Load stopped with an error")
		os.Exit(1)
	}
}

// writeCLIOutput writes text to output, logging (not failing) write errors:
// CLI help/diagnostics are best-effort and must not change exit codes.
func writeCLIOutput(output io.Writer, text string) {
	if _, err := io.WriteString(output, text); err != nil {
		logrus.WithError(err).Debug("failed to write CLI output")
	}
}

const cliHelpText = "GPT-Load - self-hosted AI API key gateway\n" +
	"\n" +
	"Usage:\n" +
	"  gpt-load                    Start the gateway\n" +
	"  gpt-load help               Display this help message\n" +
	"  gpt-load convert-legacy-db --source <path> --target <path>\n" +
	"                              Convert a legacy SQLite database into a fresh one\n" +
	"  gpt-load migrate-capture-db --source <dsn> --target <path>\n" +
	"                              Move legacy captures while stopped\n" +
	"\n" +
	"Deferred Commands:\n" +
	"  migrate-keys      Key rotation support will be available in a later release\n"

func dispatchCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printHelp(stdout)
		return 0
	}

	switch args[0] {
	case "help", "-h", "--help":
		printHelp(stdout)
		return 0
	case "convert-legacy-db":
		if err := convertLegacyDatabase(args[1:], stdout, stderr); err != nil {
			writeCLIOutput(stderr, fmt.Sprintf("convert-legacy-db: %v\n", err))
			return 1
		}
		return 0
	case "migrate-capture-db":
		if err := migrateCaptureDatabase(args[1:], stdout, stderr); err != nil {
			writeCLIOutput(stderr, fmt.Sprintf("migrate-capture-db: %v\n", err))
			return 1
		}
		return 0
	case "migrate-keys":
		writeCLIOutput(stderr, "migrate-keys will be available in a later release\n")
		return 1
	default:
		writeCLIOutput(stderr, fmt.Sprintf("Unknown command: %s\nRun 'gpt-load help' for usage.\n", args[0]))
		return 1
	}
}

func printHelp(output io.Writer) {
	writeCLIOutput(output, cliHelpText)
}

func runServer() error {
	runtime, err := buildManagedRuntime()
	if err != nil {
		return err
	}
	quit := make(chan os.Signal, 2)
	signal.Notify(quit, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(quit)

	if err := runtime.start(); err != nil {
		return err
	}

	var serveErr error
	var firstSignal os.Signal
	select {
	case firstSignal = <-quit:
		logrus.WithFields(logrus.Fields{
			"event":  "shutdown.requested",
			"signal": firstSignal.String(),
		}).Info("shutdown requested by signal")
	case serveErr = <-runtime.serveErrors():
	}

	force := make(chan struct{})
	stopResult := make(chan error, 1)
	go func() { stopResult <- runtime.stop(force) }()
	forceReason := "signal_during_shutdown"
	if firstSignal != nil {
		forceReason = "second_signal"
	}
	select {
	case secondSignal := <-quit:
		logrus.WithFields(logrus.Fields{
			"event":  "shutdown.force",
			"signal": secondSignal.String(),
			"reason": forceReason,
		}).Warn("additional shutdown signal received; forcing shutdown")
		close(force)
		if err := <-stopResult; err != nil {
			return errors.Join(serveErr, fmt.Errorf("stop application: %w", err))
		}
		return serveErr
	case err := <-stopResult:
		if err != nil {
			return errors.Join(serveErr, fmt.Errorf("stop application: %w", err))
		}
		return serveErr
	}
}
