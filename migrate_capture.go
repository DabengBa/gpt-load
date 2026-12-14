package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	"gpt-load/internal/storage"
)

func migrateCaptureDatabase(args []string, stdout, stderr io.Writer) error {
	flags := flag.NewFlagSet("migrate-capture-db", flag.ContinueOnError)
	flags.SetOutput(stderr)
	source := flags.String("source", "", "main SQLite database DSN")
	target := flags.String("target", "", "capture SQLite database path")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return fmt.Errorf("unexpected arguments: %v", flags.Args())
	}
	if *source == "" || *target == "" {
		return errors.New("both --source and --target are required")
	}
	if err := storage.MigrateCaptureDatabase(*source, *target); err != nil {
		return err
	}
	writeCLIOutput(stdout, "capture migration complete\n")
	return nil
}
