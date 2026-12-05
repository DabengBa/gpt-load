// Package offlineconvert converts a legacy GPT-Load SQLite database into a
// fresh database for the current schema.
//
// Preconditions:
//   - The legacy gateway process is stopped. The source is only read (through one
//     SQLite read transaction that takes VACUUM INTO), but a source that a live
//     writer is mutating cannot be proven consistent, so the tool surfaces it: any
//     side file created by the read itself or any database byte change is a hard
//     failure, never a silent success.
//   - The target path does not exist. Publication is a single-file no-replace
//     atomic publish, so an existing target is never overwritten or merged.
//
// The source is snapshot with SQLite's own "VACUUM INTO" (read transaction
// semantics, includes committed WAL pages) into a private scratch directory, and
// the snapshot — not the original — is what the copy reads. The published
// database is a single file in journal_mode=DELETE, so there is no sidecar to
// publish inconsistently. Subscriptions and request logs are intentionally not
// migrated; stored subscription material is reported as an explicit refusal
// instead of being discarded.
package offlineconvert

import (
	"context"
	"errors"

	"gorm.io/gorm"
)

// retiredMigrationID is the migration the subscription removal deleted. Every
// database written by the last legacy release carries it.
const retiredMigrationID = "0003_remove_observation_fresh_until"

// requiredMigrationIDs is the pinned ledger a supported source must contain:
// the last legacy release's chain, which is the current active chain plus the
// retired 0003 subscription migration. It is an explicit list and not
// storage.RetiredMigrationIDs() plus the running chain, because deriving it from the running code would
// silently reinterpret every future chain change as "the old chain", and a
// future migration could then be applied to a source that never had it.
var requiredMigrationIDs = []string{
	"0001_initial",
	"0002_access_key_cost_limits",
	retiredMigrationID,
	"0004_usage_stats_group_activity_index",
	"0005_proxy_config",
	"0006_error_decision",
	"0007_access_key_lifecycle",
	"0008_remove_inject_usage_options",
	"0010_single_credential_per_group",
	"0011_usage_latency",
	"0012_debug_captures",
	"0013_usage_attempt_stats",
	"0014_affinity_observability",
	"0015_provider_url",
	"0016_affinity_key",
	"0017_remove_validation_interval",
	"0018_usage_journal_bucket_index",
	"0019_request_log_operation_index",
	"0020_agent_credentials",
	"0021_agent_change_proposals",
	"0022_usage_first_response",
	"0023_billing_failure_category",
	"0024_provider_feedback",
	"0025_affinity_diagnostics",
}

// deletedSubscriptionChannelIDs are the built-in subscription channels that the
// current release no longer defines. A group using one of them is refused even
// when its connection_type was never marked as a subscription.
var deletedSubscriptionChannelIDs = []string{"codex", "antigravity", "grok"}

// deletedSubscriptionConnectionTypes are connection flavours the current
// release can no longer express. Any other unknown flavour is reported with its
// own group and value instead of being guessed.
var deletedSubscriptionConnectionTypes = []string{"subscription", "oauth"}

// Options selects the conversion endpoints. TargetDSN must not exist; it is the
// SQLite file path (or DSN) the application will open inside its DATA_DIR.
type Options struct {
	SourceDSN string
	TargetDSN string
}

// Result reports what the conversion published: copied rows per retained table
// and the retired columns the source declared, which were not migrated.
type Result struct {
	Tables         map[string]int64
	RetiredColumns []string
}

// Convert builds a new database from a legacy source and publishes it under
// the requested target path.
func Convert(ctx context.Context, options Options) (Result, error) {
	if ctx == nil {
		return Result{}, errors.New("offline conversion: context is required")
	}
	plan, err := inspectSource(ctx, options.SourceDSN)
	if err != nil {
		return Result{}, err
	}
	target, err := resolveTarget(options.TargetDSN)
	if err != nil {
		return Result{}, err
	}
	return publish(ctx, target, plan)
}

// stage is the validated copy plan derived from one legacy source.
type stage struct {
	sourcePath     string
	retainedTables []string
	retiredColumns []string
}

// convertibleFlavours are the stored connection types a legacy source may carry
// without describing subscription material. The retired "subscription" flavour
// is deliberately absent.
var convertibleFlavours = []string{"api_key"}

func inspectSource(ctx context.Context, dsn string) (stage, error) {
	sourcePath, err := sqliteFilePath(dsn)
	if err != nil {
		return stage{}, err
	}
	if err := requireRegularSource(sourcePath); err != nil {
		return stage{}, err
	}
	// Refuse before opening anything: an open writer makes the snapshot
	// unprovable, and opening the database at all would itself create the side
	// files that would then hide the difference.
	if err := refuseActiveWriter(sourcePath); err != nil {
		return stage{}, err
	}
	result := stage{sourcePath: sourcePath}
	err = withSourceDatabase(ctx, sourcePath, func(source *gorm.DB) error {
		if err := requireKnownLedger(source); err != nil {
			return err
		}
		// The declared schema is validated before integrity, so a missing table
		// or column is reported as itself instead of as the foreign key damage
		// it causes.
		if result.retiredColumns, err = droppedSourceColumns(source); err != nil {
			return err
		}
		if result.retainedTables, err = classifySourceTables(source); err != nil {
			return err
		}
		if err := requireSourceIntegrity(source); err != nil {
			return err
		}
		if err := requireOrdinaryGroups(source); err != nil {
			return err
		}
		if err := requireNoRetiredSubscriptionData(source); err != nil {
			return err
		}
		if err := requireOrdinaryCredentials(source); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return stage{}, err
	}
	// The snapshot is taken: the reader's own empty side files are allowed, but a
	// writer that appeared mid-snapshot is not.
	if err := refuseActiveWriter(sourcePath); err != nil {
		return stage{}, err
	}
	return result, nil
}

// requireKnownLedger accepts one legacy chain: the pinned required ledger of the
// last legacy release, in ascending order, with no gaps or duplicates, plus
// nothing but retired migration IDs this repository itself removed.
//
// The retired IDs are optional because the running chain skips them instead of
// deleting their ledger rows, so a database that applied one of them before its
// removal keeps it forever. Accepting them is not accepting unknown history: an
// ID that lives in neither the required chain nor the retired set is refused,
// and so is a ledger with a gap in the required chain.
