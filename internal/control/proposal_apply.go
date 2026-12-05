package control

import (
	"context"
	"encoding/json"
	"errors"

	"gorm.io/gorm"

	"gpt-load/internal/agent"
	"gpt-load/internal/platform/canonicaljson"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/state"
	stateloader "gpt-load/internal/state/loader"
	"gpt-load/internal/storage/models"
)

func (s *Service) findReplayableProposalOperation(
	ctx context.Context,
	idempotencyKey, proposalID string,
	digest [32]byte,
) (models.ControlOperation, bool, error) {
	var operation models.ControlOperation
	query := s.db.WithContext(ctx).Where("idempotency_key = ?", idempotencyKey).Take(&operation)
	if query.Error == nil {
		if err := validateProposalOperationComparator(&operation, digest); err != nil {
			return models.ControlOperation{}, true, err
		}
		return operation, true, nil
	}
	if !errors.Is(query.Error, gorm.ErrRecordNotFound) {
		return models.ControlOperation{}, false, app_errors.ParseDBError(query.Error)
	}
	query = s.db.WithContext(ctx).Where("proposal_id = ?", proposalID).Take(&operation)
	if query.Error == nil {
		if operation.OperationKind != string(operationKindModelRouteScheduleApply) {
			return models.ControlOperation{}, false, app_errors.ErrInternalServer
		}
		return operation, true, nil
	}
	if !errors.Is(query.Error, gorm.ErrRecordNotFound) {
		return models.ControlOperation{}, false, app_errors.ParseDBError(query.Error)
	}
	return models.ControlOperation{}, false, nil
}

func (s *Service) validateProposalApplyStateLocked(
	ctx context.Context,
	proposalID string,
) (models.AgentChangeProposal, *state.ConfigSnapshot, error) {
	if err := s.enforceOperationRecoveryBarrierLocked(ctx, 0); err != nil {
		return models.AgentChangeProposal{}, nil, err
	}
	proposal, err := s.loadChangeProposal(ctx, proposalID)
	if err != nil {
		return models.AgentChangeProposal{}, nil, err
	}
	if proposal.State == agent.ProposalStateRevoked {
		return models.AgentChangeProposal{}, nil, errAgentChangeProposalRevoked
	}
	if proposal.State != agent.ProposalStateApproved || proposal.ApprovedRuntimeEpoch == nil {
		return models.AgentChangeProposal{}, nil, errAgentChangeProposalNotApproved
	}
	current := s.manager.Current()
	if current == nil || current.Revision == 0 {
		return models.AgentChangeProposal{}, nil, app_errors.ErrInternalServer
	}
	if proposal.BaseSnapshotRevision != current.Revision {
		return models.AgentChangeProposal{}, nil, errAgentChangeProposalRevisionConflict
	}
	if *proposal.ApprovedRuntimeEpoch != s.manager.RuntimeEpoch() {
		return models.AgentChangeProposal{}, nil, errAgentChangeProposalRuntimeConflict
	}
	return proposal, current, nil
}

func (s *Service) buildProposalApplyOperation(
	ctx context.Context,
	proposalID, idempotencyKey string,
	digest [32]byte,
) (models.ControlOperation, error) {
	operationID, err := newProposalOperationID(s.operationRandom)
	if err != nil {
		return models.ControlOperation{}, app_errors.ErrInternalServer
	}
	requiredStages, err := operationRequiredStages(operationKindModelRouteScheduleApply)
	if err != nil {
		return models.ControlOperation{}, app_errors.ErrInternalServer
	}
	encodedStages, err := json.Marshal(requiredStages)
	if err != nil {
		return models.ControlOperation{}, app_errors.ErrInternalServer
	}
	canonicalResult, err := canonicaljson.Marshal(proposalOperationResult{
		ProposalID: proposalID, OperationID: operationID,
	})
	if err != nil {
		return models.ControlOperation{}, app_errors.ErrInternalServer
	}
	nowMS, err := safeEpochMilliseconds(s.now())
	if err != nil {
		return models.ControlOperation{}, app_errors.ErrInternalServer
	}

	proposalIDCopy := proposalID
	return models.ControlOperation{
		OperationID:        operationID,
		IdempotencyKey:     idempotencyKey,
		DigestVersion:      1,
		RequestDigest:      append([]byte(nil), digest[:]...),
		OperationKind:      string(operationKindModelRouteScheduleApply),
		ResourceIdentity:   "proposal:" + proposalID,
		ProposalID:         &proposalIDCopy,
		CanonicalResult:    canonicalResult,
		RequiredStages:     models.JSON(encodedStages),
		LastCompletedStage: string(operationStageDBCommitted),
		CreatedAtMS:        nowMS,
		UpdatedAtMS:        nowMS,
	}, nil
}

func (s *Service) commitProposalApplyOperation(
	ctx context.Context,
	operation *models.ControlOperation,
	proposalID string,
	current *state.ConfigSnapshot,
) error {
	return s.withControlTransaction(ctx, func(tx *gorm.DB) error {
		var check models.AgentChangeProposal
		if err := tx.First(&check, "id = ?", proposalID).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return errAgentChangeProposalNotFound
			}
			return app_errors.ParseDBError(err)
		}
		if check.State == agent.ProposalStateRevoked {
			return errAgentChangeProposalRevoked
		}
		if check.State != agent.ProposalStateApproved || check.ApprovedRuntimeEpoch == nil {
			return errAgentChangeProposalNotApproved
		}
		if check.BaseSnapshotRevision != current.Revision {
			return errAgentChangeProposalRevisionConflict
		}
		if *check.ApprovedRuntimeEpoch != s.manager.RuntimeEpoch() {
			return errAgentChangeProposalRuntimeConflict
		}
		var updates []agent.ChangeProposalUpdate
		if err := json.Unmarshal(check.Updates, &updates); err != nil {
			return app_errors.ErrInternalServer
		}
		if err := s.applyStoredProposalUpdates(tx, updates); err != nil {
			return err
		}
		compileInput, err := stateloader.BuildCompileInputWithProxy(
			ctx, tx, s.encryption, s.environmentProxy, s.channelRegistry,
		)
		if err != nil {
			return err
		}
		if _, err := state.Compile(compileInput); err != nil {
			return err
		}
		return tx.Create(operation).Error
	})
}
