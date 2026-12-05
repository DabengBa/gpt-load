package control

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/agent"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/state"
	"gpt-load/internal/storage/models"

	"gorm.io/gorm"
)

func normalizeProposalUpdates(
	inputs []agent.ChangeProposalUpdateInput,
) ([]agent.ChangeProposalUpdate, error) {
	if len(inputs) == 0 {
		return nil, app_errors.ErrValidation
	}
	updates := make([]agent.ChangeProposalUpdate, 0, len(inputs))
	seen := make(map[string]struct{}, len(inputs))
	for _, input := range inputs {
		entryID := strings.TrimSpace(input.EntryID)
		if input.GroupID == 0 || entryID == "" ||
			!input.Weight.Set || !input.Priority.Set ||
			!input.ExpectedWeight.Set || !input.ExpectedPriority.Set {
			return nil, app_errors.ErrValidation
		}
		if input.Weight.Value < 0 || input.Weight.Value > state.MaxWeight || input.Priority.Value < 1 ||
			input.ExpectedWeight.Value < 0 || input.ExpectedWeight.Value > state.MaxWeight ||
			input.ExpectedPriority.Value < 1 {
			return nil, app_errors.ErrValidation
		}
		key := fmt.Sprintf("%d\x00%s", input.GroupID, entryID)
		if _, exists := seen[key]; exists {
			return nil, app_errors.ErrValidation
		}
		seen[key] = struct{}{}
		updates = append(updates, agent.ChangeProposalUpdate{
			GroupID:          input.GroupID,
			EntryID:          entryID,
			Weight:           input.Weight.Value,
			Priority:         input.Priority.Value,
			ExpectedWeight:   input.ExpectedWeight.Value,
			ExpectedPriority: input.ExpectedPriority.Value,
		})
	}
	return updates, nil
}

func snapshotHasProposalEntry(snapshot *state.ConfigSnapshot, groupID uint, entryID string) bool {
	if snapshot == nil {
		return false
	}
	catalog, exists := snapshot.GroupCatalog[groupID]
	if exists {
		for _, model := range catalog.Models {
			if model.EntryID == entryID {
				return true
			}
		}
		return false
	}
	if group, exists := snapshot.Groups[groupID]; exists {
		for _, model := range group.Models {
			if model.EntryID == entryID {
				return true
			}
		}
	}
	if group, exists := snapshot.DisabledGroups[groupID]; exists {
		for _, model := range group.Models {
			if model.EntryID == entryID {
				return true
			}
		}
	}
	return false
}

func (s *Service) applyStoredProposalUpdates(tx *gorm.DB, updates []agent.ChangeProposalUpdate) error {
	if len(updates) == 0 {
		return app_errors.ErrValidation
	}
	byGroup := make(map[uint][]modelRouteSchedulePatchUpdate)
	seen := make(map[string]struct{}, len(updates))
	for _, update := range updates {
		if update.GroupID == 0 || strings.TrimSpace(update.EntryID) == "" ||
			update.Weight < 0 || update.Weight > state.MaxWeight || update.Priority < 1 {
			return app_errors.ErrValidation
		}
		key := fmt.Sprintf("%d\x00%s", update.GroupID, update.EntryID)
		if _, exists := seen[key]; exists {
			return app_errors.ErrInternalServer
		}
		seen[key] = struct{}{}
		group, err := loadGroupRow(tx, update.GroupID)
		if err != nil {
			return err
		}
		var entries []groupModelEntry
		if err := decodeGroupDiscoveryJSON(group.Models, &entries); err != nil {
			return app_errors.ErrInternalServer
		}
		found := false
		for _, entry := range entries {
			if entry.EntryID != update.EntryID {
				continue
			}
			found = true
			actualWeight, actualPriority := 1, 1
			if entry.Weight != nil {
				actualWeight = *entry.Weight
			}
			if entry.Priority != nil {
				actualPriority = *entry.Priority
			}
			if actualWeight != update.ExpectedWeight {
				return app_errors.NewAPIErrorWithData(
					errAgentChangeProposalValueConflict,
					proposalValueConflictData{
						GroupID: update.GroupID, EntryID: update.EntryID,
						Field: "weight", Expected: update.ExpectedWeight, Actual: actualWeight,
					},
				)
			}
			if actualPriority != update.ExpectedPriority {
				return app_errors.NewAPIErrorWithData(
					errAgentChangeProposalValueConflict,
					proposalValueConflictData{
						GroupID: update.GroupID, EntryID: update.EntryID,
						Field: "priority", Expected: update.ExpectedPriority, Actual: actualPriority,
					},
				)
			}
			break
		}
		if !found {
			return app_errors.NewAPIErrorWithData(
				app_errors.ErrValidation,
				proposalValueConflictData{GroupID: update.GroupID, EntryID: update.EntryID, Field: "entry"},
			)
		}
		byGroup[update.GroupID] = append(byGroup[update.GroupID], modelRouteSchedulePatchUpdate{
			GroupID:  update.GroupID,
			EntryID:  update.EntryID,
			Weight:   optionalField[int]{Set: true, Value: update.Weight},
			Priority: optionalField[int]{Set: true, Value: update.Priority},
		})
	}
	groupIDs := make([]uint, 0, len(byGroup))
	for groupID := range byGroup {
		groupIDs = append(groupIDs, groupID)
	}
	slices.Sort(groupIDs)
	for _, groupID := range groupIDs {
		if err := s.applyModelRouteScheduleGroupPatch(tx, groupID, byGroup[groupID]); err != nil {
			return err
		}
	}
	return nil
}

func (s *Service) loadChangeProposal(ctx context.Context, proposalID string) (models.AgentChangeProposal, error) {
	var row models.AgentChangeProposal
	if err := s.db.WithContext(ctx).Where("id = ?", proposalID).Take(&row).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return models.AgentChangeProposal{}, errAgentChangeProposalNotFound
		}
		return models.AgentChangeProposal{}, app_errors.ParseDBError(err)
	}
	return row, nil
}

func (s *Service) loadProposalOperation(ctx context.Context, proposalID string) (*models.ControlOperation, error) {
	var operation models.ControlOperation
	err := s.db.WithContext(ctx).Where("proposal_id = ?", proposalID).Take(&operation).Error
	if errors.Is(err, gorm.ErrRecordNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, app_errors.ParseDBError(err)
	}
	return &operation, nil
}

func (s *Service) replayBoundProposalLocked(
	ctx context.Context,
	operation *models.ControlOperation,
) (agent.ChangeProposalView, error) {
	if err := s.enforceOperationRecoveryBarrierLocked(ctx, operation.CommitSequence); err != nil {
		return agent.ChangeProposalView{}, err
	}
	if operation.CompactedAtMS != nil {
		if operation.CompletedAtMS == nil || validateSafeMilliseconds(*operation.CompletedAtMS) != nil {
			return agent.ChangeProposalView{}, app_errors.ErrInternalServer
		}
		return agent.ChangeProposalView{}, app_errors.NewAPIErrorWithData(
			app_errors.ErrIdempotencyResultExpired,
			operationExpiredData{
				OperationID:      operation.OperationID,
				OperationKind:    operationKind(operation.OperationKind),
				ResourceIdentity: operation.ResourceIdentity,
				CompletedAtMS:    *operation.CompletedAtMS,
			},
		)
	}
	if operation.LastCompletedStage != string(operationStageCompleted) {
		if err := s.recoverOperationLocked(ctx, operation); err != nil {
			s.wakeOperationRecovery()
			return agent.ChangeProposalView{}, s.operationIncompleteError(*operation)
		}
	}
	proposalID := ""
	if operation.ProposalID != nil {
		proposalID = *operation.ProposalID
	}
	if !validProposalID(proposalID) {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	proposal, err := s.loadChangeProposal(ctx, proposalID)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	return mapChangeProposalView(proposal, operation)
}

func mapChangeProposalView(
	proposal models.AgentChangeProposal,
	operation *models.ControlOperation,
) (agent.ChangeProposalView, error) {
	var updates []agent.ChangeProposalUpdate
	if err := json.Unmarshal(proposal.Updates, &updates); err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	view := agent.ChangeProposalView{
		SchemaVersion:        agent.SchemaVersion,
		ProposalID:           proposal.ID,
		State:                proposal.State,
		BaseSnapshotRevision: proposal.BaseSnapshotRevision,
		CreatorCredentialID:  proposal.CreatorCredentialID,
		CreatedAtMS:          proposal.CreatedAtMS,
		UpdatedAtMS:          proposal.UpdatedAtMS,
		Updates:              updates,
		ApprovedAtMS:         proposal.ApprovedAtMS,
		ApprovedBy:           proposal.ApprovedBy,
		ApprovedRuntimeEpoch: proposal.ApprovedRuntimeEpoch,
		Execution: agent.ChangeProposalExecution{
			State: agent.ProposalExecutionNotBound,
		},
	}
	if operation == nil {
		return view, nil
	}
	operationID := operation.OperationID
	operationKindValue := operation.OperationKind
	view.Execution = agent.ChangeProposalExecution{
		State:              deriveProposalExecutionState(*operation),
		OperationID:        &operationID,
		OperationKind:      &operationKindValue,
		LastCompletedStage: operation.LastCompletedStage,
		FailedStage:        operation.FailedStage,
		CompletedAtMS:      operation.CompletedAtMS,
		CanReconcile:       operation.CompletedAtMS == nil,
	}
	return view, nil
}

func deriveProposalExecutionState(operation models.ControlOperation) string {
	if operation.CompletedAtMS != nil {
		return agent.ProposalExecutionApplied
	}
	if operation.FailedStage != "" {
		return agent.ProposalExecutionFailed
	}
	switch operation.LastCompletedStage {
	case string(operationStageCompleted):
		return agent.ProposalExecutionApplied
	case string(operationStageDBCommitted), string(operationStageSnapshotPublished):
		return agent.ProposalExecutionExecuting
	default:
		return agent.ProposalExecutionFailed
	}
}

func mapControlOperationView(operation models.ControlOperation) (agent.ControlOperationView, error) {
	var required []operationStage
	if len(operation.RequiredStages) > 0 {
		if err := json.Unmarshal(operation.RequiredStages, &required); err != nil {
			return agent.ControlOperationView{}, app_errors.ErrInternalServer
		}
	}
	requiredStages := make([]string, 0, len(required))
	for _, stage := range required {
		requiredStages = append(requiredStages, string(stage))
	}
	return agent.ControlOperationView{
		SchemaVersion:      agent.SchemaVersion,
		OperationID:        operation.OperationID,
		OperationKind:      operation.OperationKind,
		ResourceIdentity:   operation.ResourceIdentity,
		RequiredStages:     requiredStages,
		LastCompletedStage: operation.LastCompletedStage,
		FailedStage:        operation.FailedStage,
		CompletedAtMS:      operation.CompletedAtMS,
		CanReconcile:       operation.CompletedAtMS == nil,
	}, nil
}

func proposalApplyDigest(credentialID uint, proposalID string) (idempotencyDigestResult, error) {
	body, err := canonicalIdempotencyBody(proposalApplyDigestBody{ProposalID: proposalID})
	if err != nil {
		return idempotencyDigestResult{}, err
	}
	return buildIdempotencyDigest(idempotencyDigestInput{
		Version:         1,
		Method:          "POST",
		OperationKind:   operationKindModelRouteScheduleApply,
		PathTemplate:    "/api/agent/v1/change-proposals/{proposal_id}/apply",
		ResourceLocator: proposalID,
		AuthScopeID:     fmt.Sprintf("agent-credential:%d", credentialID),
		CanonicalBody:   body,
	})
}

func validateProposalOperationComparator(operation *models.ControlOperation, digest [32]byte) error {
	if operation == nil || operation.DigestVersion != 1 || len(operation.RequestDigest) != len(digest) ||
		!operationKind(operation.OperationKind).valid() {
		return app_errors.ErrInternalServer
	}
	if operation.OperationKind != string(operationKindModelRouteScheduleApply) ||
		!strings.HasPrefix(operation.ResourceIdentity, "proposal:") ||
		subtle.ConstantTimeCompare(operation.RequestDigest, digest[:]) != 1 {
		return app_errors.NewAPIErrorWithData(
			app_errors.ErrIdempotencyKeyReused,
			operationErrorData{
				OperationID:   operation.OperationID,
				OperationKind: operationKind(operation.OperationKind),
			},
		)
	}
	return nil
}

func agentPrincipalHasScope(principal agent.Principal, scope agent.Scope) bool {
	if principal.HasScope(scope) {
		return true
	}
	for _, candidate := range principal.Scopes {
		if candidate == scope {
			return true
		}
	}
	return false
}

func validProposalID(value string) bool {
	return validateIdempotencyKey(value) == nil
}

func newProposalID() (string, error) {
	return newOperationID(rand.Reader)
}

func newProposalOperationID(random io.Reader) (string, error) {
	if random == nil {
		random = rand.Reader
	}
	return newOperationID(random)
}

func changeProposalMutationLocator(c *gin.Context) string {
	proposalID := c.Param("proposal_id")
	if !validProposalID(proposalID) {
		return "change-proposal:unknown"
	}
	return "change-proposal:" + proposalID
}
