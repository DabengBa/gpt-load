package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"gpt-load/internal/health"
	"gpt-load/internal/state"
)

const runtimeStateCheckpointFileName = "runtime-state.checkpoint.json"

// RuntimeStateCheckpoint persists best-effort mutable runtime state between
// process runs. Implementations must not become a startup or shutdown blocker.
type RuntimeStateCheckpoint interface {
	Restore(context.Context) error
	Save(context.Context) error
}

// RuntimeStateCheckpointGroup persists runtime state as one lifecycle group.
// It allows native Gemini Interactions bindings to share a single checkpoint
// file without turning them into OpenAI Responses bindings.
type RuntimeStateCheckpointGroup []RuntimeStateCheckpoint

func (group RuntimeStateCheckpointGroup) Restore(ctx context.Context) error {
	for _, checkpoint := range group {
		if checkpoint == nil {
			continue
		}
		if err := checkpoint.Restore(ctx); err != nil {
			return err
		}
	}
	return nil
}

func (group RuntimeStateCheckpointGroup) Save(ctx context.Context) error {
	for _, checkpoint := range group {
		if checkpoint == nil {
			continue
		}
		if err := checkpoint.Save(ctx); err != nil {
			return err
		}
	}
	return nil
}

type runtimeStateCheckpointDocument struct {
	Credentials        []state.CredentialRuntimeCheckpoint `json:"credentials,omitempty"`
	Stats              []health.StatsRuntimeCheckpoint     `json:"stats,omitempty"`
	Responses          []state.ResponseBinding             `json:"responses,omitempty"`
	GeminiInteractions []state.ResponseBinding             `json:"gemini_interactions,omitempty"`
}

// FileRuntimeStateCheckpoint stores the small, disposable runtime checkpoint
// in DATA_DIR. The startup path consumes the file before parsing it so a
// malformed or partially written file cannot be retried on every restart.
type FileRuntimeStateCheckpoint struct {
	path                string
	registry            *state.CredentialRegistry
	stats               *health.StatsStore
	responseBindings    *state.ResponseBindings
	interactionBindings *state.GeminiInteractionBindings
	removeFile          func(string) error
}

func newFileRuntimeStateCheckpointWithBindings(
	dataDir string,
	registry *state.CredentialRegistry,
	stats *health.StatsStore,
	responseBindings *state.ResponseBindings,
	interactionBindings *state.GeminiInteractionBindings,
) *FileRuntimeStateCheckpoint {
	return &FileRuntimeStateCheckpoint{
		path:                filepath.Join(dataDir, runtimeStateCheckpointFileName),
		registry:            registry,
		stats:               stats,
		responseBindings:    responseBindings,
		interactionBindings: interactionBindings,
		removeFile:          os.Remove,
	}
}

// NewFileRuntimeStateCheckpoint is the Responses-only compatibility
// constructor. Native Gemini Interactions bindings have a dedicated
// checkpoint constructor in this package.
func NewFileRuntimeStateCheckpoint(
	dataDir string,
	registry *state.CredentialRegistry,
	stats *health.StatsStore,
	responseBindings *state.ResponseBindings,
) *FileRuntimeStateCheckpoint {
	return newFileRuntimeStateCheckpointWithBindings(dataDir, registry, stats, responseBindings, nil)
}

func NewGeminiInteractionRuntimeStateCheckpoint(
	dataDir string,
	interactionBindings *state.GeminiInteractionBindings,
) *FileRuntimeStateCheckpoint {
	return newFileRuntimeStateCheckpointWithBindings(dataDir, nil, nil, nil, interactionBindings)
}

// Restore consumes the checkpoint file if present. Failures are returned to
// the lifecycle owner, which continues startup with database-backed state.
func (checkpoint *FileRuntimeStateCheckpoint) Restore(ctx context.Context) error {
	if err := contextError(ctx); err != nil {
		return err
	}
	raw, err := os.ReadFile(checkpoint.path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read runtime state checkpoint: %w", err)
	}
	if err := checkpoint.removeFile(checkpoint.path); err != nil {
		return fmt.Errorf("consume runtime state checkpoint: %w", err)
	}

	var document runtimeStateCheckpointDocument
	if err := json.Unmarshal(raw, &document); err != nil {
		return fmt.Errorf("decode runtime state checkpoint: %w", err)
	}
	if checkpoint.registry != nil {
		checkpoint.registry.RestoreRuntimeCheckpoint(document.Credentials)
	}
	if checkpoint.stats != nil {
		checkpoint.stats.RestoreRuntimeCheckpoint(document.Stats)
	}
	if checkpoint.responseBindings != nil {
		if err := checkpoint.responseBindings.RestoreCheckpoint(document.Responses); err != nil {
			return err
		}
	}
	if checkpoint.interactionBindings != nil {
		if err := checkpoint.interactionBindings.RestoreCheckpoint(document.GeminiInteractions); err != nil {
			return err
		}
	}
	return nil
}

// Save serializes the current runtime state and writes it directly to the
// fixed checkpoint file. A failed write is removed best-effort and returned so
// the lifecycle owner can log it without blocking shutdown.
func (checkpoint *FileRuntimeStateCheckpoint) Save(ctx context.Context) error {
	if err := contextError(ctx); err != nil {
		return err
	}
	document := runtimeStateCheckpointDocument{}
	if checkpoint.registry != nil {
		document.Credentials = checkpoint.registry.CaptureRuntimeCheckpoint()
	}
	if checkpoint.stats != nil {
		document.Stats = checkpoint.stats.CaptureRuntimeCheckpoint()
	}
	if checkpoint.responseBindings != nil {
		document.Responses = checkpoint.responseBindings.CaptureCheckpoint()
	}
	if checkpoint.interactionBindings != nil {
		document.GeminiInteractions = checkpoint.interactionBindings.CaptureCheckpoint()
	}
	payload, err := json.Marshal(document)
	if err != nil {
		return err
	}
	if err := os.WriteFile(checkpoint.path, payload, 0o600); err != nil {
		_ = os.Remove(checkpoint.path)
		return err
	}
	return nil
}

func contextError(ctx context.Context) error {
	if ctx == nil {
		return nil
	}
	return ctx.Err()
}
