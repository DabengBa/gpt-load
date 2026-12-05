package control

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"unicode"

	"github.com/gin-gonic/gin"
	"gorm.io/gorm"

	"gpt-load/internal/agent"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/storage/models"
)

// Keep the old local name available to package-level tests and callers while
// using the durable operation kind required by the control-plane contract.

const (
	ProposalStatePending  = agent.ProposalStatePending
	ProposalStateApproved = agent.ProposalStateApproved
	ProposalStateRevoked  = agent.ProposalStateRevoked
)

var (
	errAgentChangeProposalNotFound    = app_errors.ErrResourceNotFound
	errAgentChangeProposalNotApproved = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_NOT_APPROVED",
		Message:    "Change proposal is not approved",
	}
	errAgentChangeProposalRevoked = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_REVOKED",
		Message:    "Change proposal was revoked",
	}
	errAgentChangeProposalRuntimeConflict = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_RUNTIME_CONFLICT",
		Message:    "Change proposal approval is from another runtime epoch",
	}
	errAgentChangeProposalRevisionConflict = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_REVISION_CONFLICT",
		Message:    "Snapshot revision changed since the proposal was created",
	}
	errAgentChangeProposalValueConflict = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_VALUE_CONFLICT",
		Message:    "Route entry value changed since the proposal was created",
	}
	errAgentChangeProposalStateConflict = &app_errors.APIError{
		HTTPStatus: http.StatusConflict,
		Code:       "CHANGE_PROPOSAL_STATE_CONFLICT",
		Message:    "Change proposal is not in the required state",
	}
)

// ApproveChangeProposalInput is the administrator approval request body. The
// request is only reachable through the administrator-authenticated control
// module; Agent credentials cannot call this method or route.
type ApproveChangeProposalInput struct {
	ApprovedBy string `json:"approved_by"`
}

// ApplyChangeProposalResult is retained for control-side callers that need to
// distinguish a first execution from a proposal-bound replay.
type ApplyChangeProposalResult struct {
	View             agent.ChangeProposalView
	Replayed         bool
	OperationID      string
	ResourceIdentity string
}

var _ agent.ChangeProposalService = (*Service)(nil)

type proposalValueConflictData struct {
	GroupID  uint   `json:"group_id"`
	EntryID  string `json:"entry_id"`
	Field    string `json:"field"`
	Expected int    `json:"expected"`
	Actual   int    `json:"actual"`
}

type proposalOperationResult struct {
	ProposalID  string `json:"proposal_id"`
	OperationID string `json:"operation_id"`
}

type proposalApplyDigestBody struct {
	ProposalID string `json:"proposal_id"`
}

// CreateChangeProposal creates an immutable proposal and captures the
// published snapshot revision. It validates the target entries but performs
// no route or runtime mutation.
// Exempt from the recovery barrier: the proposal row is durable metadata
// pinned to a snapshot revision; Approve and Apply revalidate revision,
// runtime epoch and expected values before any committed mutation, so a
// proposal built on an unrecovered snapshot self-corrects downstream.
func (s *Service) CreateChangeProposal(
	ctx context.Context,
	principal agent.Principal,
	request agent.CreateChangeProposalInput,
) (agent.ChangeProposalView, error) {
	if s == nil || s.db == nil || s.manager == nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	if principal.CredentialID == 0 || !agentPrincipalHasScope(principal, agent.ScopeChangesPropose) {
		return agent.ChangeProposalView{}, app_errors.ErrForbidden
	}
	updates, err := normalizeProposalUpdates(request.Updates)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}

	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	current := s.manager.Current()
	if current == nil || current.Revision == 0 {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	for _, update := range updates {
		if !snapshotHasProposalEntry(current, update.GroupID, update.EntryID) {
			return agent.ChangeProposalView{}, app_errors.NewAPIErrorWithData(
				app_errors.ErrValidation,
				proposalValueConflictData{
					GroupID: update.GroupID,
					EntryID: update.EntryID,
					Field:   "entry",
				},
			)
		}
	}
	nowMS, err := safeEpochMilliseconds(s.now())
	if err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	proposalID, err := newProposalID()
	if err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	encodedUpdates, err := json.Marshal(updates)
	if err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}
	row := models.AgentChangeProposal{
		ID:                   proposalID,
		CreatedAtMS:          nowMS,
		UpdatedAtMS:          nowMS,
		BaseSnapshotRevision: current.Revision,
		CreatorCredentialID:  principal.CredentialID,
		State:                agent.ProposalStatePending,
		Updates:              models.JSON(encodedUpdates),
	}
	if err := s.withControlTransaction(ctx, func(tx *gorm.DB) error {
		return tx.Create(&row).Error
	}); err != nil {
		return agent.ChangeProposalView{}, app_errors.ParseDBError(err)
	}
	return mapChangeProposalView(row, nil)
}

// GetChangeProposal returns the proposal and the operation-derived execution
// projection. It is deliberately read-only: it never runs recovery.
func (s *Service) GetChangeProposal(
	ctx context.Context,
	proposalID string,
) (agent.ChangeProposalView, error) {
	if s == nil || s.db == nil || !validProposalID(proposalID) {
		return agent.ChangeProposalView{}, app_errors.ErrBadRequest
	}
	row, err := s.loadChangeProposal(ctx, proposalID)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	operation, err := s.loadProposalOperation(ctx, proposalID)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	return mapChangeProposalView(row, operation)
}

// ApproveChangeProposal stores an administrator approval, runtime epoch and
// approval timestamp. The proposal base revision must still be current.
// Exempt from the recovery barrier for the same reason as create: approval
// only updates proposal metadata; Apply enforces the barrier and revalidates
// revision and runtime epoch before applying.
func (s *Service) ApproveChangeProposal(
	ctx context.Context,
	proposalID string,
	input ApproveChangeProposalInput,
) (models.AgentChangeProposal, error) {
	if s == nil || s.db == nil || s.manager == nil || !validProposalID(proposalID) {
		return models.AgentChangeProposal{}, app_errors.ErrBadRequest
	}
	approvedBy := strings.TrimSpace(input.ApprovedBy)
	if approvedBy == "" || len(approvedBy) > 64 || strings.IndexFunc(approvedBy, unicode.IsSpace) >= 0 {
		return models.AgentChangeProposal{}, app_errors.ErrValidation
	}
	nowMS, err := safeEpochMilliseconds(s.now())
	if err != nil {
		return models.AgentChangeProposal{}, app_errors.ErrInternalServer
	}
	epoch := s.manager.RuntimeEpoch()
	if epoch <= 0 {
		return models.AgentChangeProposal{}, app_errors.ErrInternalServer
	}

	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	current := s.manager.Current()
	if current == nil || current.Revision == 0 {
		return models.AgentChangeProposal{}, app_errors.ErrInternalServer
	}
	var row models.AgentChangeProposal
	err = s.withControlTransaction(ctx, func(tx *gorm.DB) error {
		if err := tx.First(&row, "id = ?", proposalID).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return errAgentChangeProposalNotFound
			}
			return app_errors.ParseDBError(err)
		}
		if row.State != agent.ProposalStatePending {
			return errAgentChangeProposalStateConflict
		}
		if row.BaseSnapshotRevision != current.Revision {
			return errAgentChangeProposalRevisionConflict
		}
		row.State = agent.ProposalStateApproved
		row.ApprovedAtMS = &nowMS
		row.ApprovedBy = &approvedBy
		row.ApprovedRuntimeEpoch = &epoch
		row.UpdatedAtMS = nowMS
		return tx.Save(&row).Error
	})
	if err != nil {
		return models.AgentChangeProposal{}, err
	}
	return row, nil
}

// RevokeChangeProposal revokes a pending or approved proposal that has not yet
// been durably bound to an operation. A committed operation is never detached.
// Exempt from the recovery barrier: it mutates only proposal metadata and
// refuses proposals already bound to an operation, so it cannot interleave
// with a committed mutation.
func (s *Service) RevokeChangeProposal(
	ctx context.Context,
	proposalID string,
) (models.AgentChangeProposal, error) {
	if s == nil || s.db == nil || !validProposalID(proposalID) {
		return models.AgentChangeProposal{}, app_errors.ErrBadRequest
	}
	nowMS, err := safeEpochMilliseconds(s.now())
	if err != nil {
		return models.AgentChangeProposal{}, app_errors.ErrInternalServer
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	var row models.AgentChangeProposal
	err = s.withControlTransaction(ctx, func(tx *gorm.DB) error {
		if err := tx.First(&row, "id = ?", proposalID).Error; err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return errAgentChangeProposalNotFound
			}
			return app_errors.ParseDBError(err)
		}
		if row.State != agent.ProposalStatePending && row.State != agent.ProposalStateApproved {
			return errAgentChangeProposalStateConflict
		}
		var operation models.ControlOperation
		bindingErr := tx.Where("proposal_id = ?", proposalID).Take(&operation).Error
		if bindingErr == nil {
			return errAgentChangeProposalStateConflict
		}
		if !errors.Is(bindingErr, gorm.ErrRecordNotFound) {
			return app_errors.ParseDBError(bindingErr)
		}
		row.State = agent.ProposalStateRevoked
		row.ApprovedAtMS = nil
		row.ApprovedBy = nil
		row.ApprovedRuntimeEpoch = nil
		row.UpdatedAtMS = nowMS
		return tx.Save(&row).Error
	})
	if err != nil {
		return models.AgentChangeProposal{}, err
	}
	return row, nil
}

// ApplyChangeProposal executes an approved proposal with the durable
// proposal->operation binding. Existing bindings are recovered/replayed before
// approval, revision or expected-current checks are considered.
func (s *Service) ApplyChangeProposal(
	ctx context.Context,
	principal agent.Principal,
	proposalID string,
	idempotencyKey string,
) (agent.ChangeProposalView, error) {
	if s == nil || s.db == nil || s.manager == nil || !validProposalID(proposalID) {
		return agent.ChangeProposalView{}, app_errors.ErrBadRequest
	}
	if principal.CredentialID == 0 || !agentPrincipalHasScope(principal, agent.ScopeChangesApply) {
		return agent.ChangeProposalView{}, app_errors.ErrForbidden
	}
	if err := validateIdempotencyKey(idempotencyKey); err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInvalidIdempotencyKey
	}
	digest, err := proposalApplyDigest(principal.CredentialID, proposalID)
	if err != nil {
		return agent.ChangeProposalView{}, app_errors.ErrInternalServer
	}

	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	operation, replay, err := s.findReplayableProposalOperation(ctx, idempotencyKey, proposalID, digest.Digest)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	if replay {
		return s.replayBoundProposalLocked(ctx, &operation)
	}
	proposal, current, err := s.validateProposalApplyStateLocked(ctx, proposalID)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	operation, err = s.buildProposalApplyOperation(ctx, proposalID, idempotencyKey, digest.Digest)
	if err != nil {
		return agent.ChangeProposalView{}, err
	}
	if err := s.commitProposalApplyOperation(ctx, &operation, proposalID, current); err != nil {
		var apiErr *app_errors.APIError
		if errors.As(err, &apiErr) {
			return agent.ChangeProposalView{}, err
		}
		return agent.ChangeProposalView{}, app_errors.ParseDBError(err)
	}
	if err := s.recoverOperationLocked(ctx, &operation); err != nil {
		s.wakeOperationRecovery()
		return agent.ChangeProposalView{}, s.operationIncompleteError(operation)
	}
	return mapChangeProposalView(proposal, &operation)
}

// GetControlOperation returns durable operation metadata without triggering
// recovery or changing any stage.
func (s *Service) GetControlOperation(
	ctx context.Context,
	operationID string,
) (agent.ControlOperationView, error) {
	if s == nil || s.db == nil || !validProposalID(operationID) {
		return agent.ControlOperationView{}, app_errors.ErrBadRequest
	}
	var operation models.ControlOperation
	if err := s.db.WithContext(ctx).Where("operation_id = ?", operationID).Take(&operation).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return agent.ControlOperationView{}, app_errors.ErrResourceNotFound
		}
		return agent.ControlOperationView{}, app_errors.ParseDBError(err)
	}
	if operation.ProposalID == nil || !validProposalID(*operation.ProposalID) {
		return agent.ControlOperationView{}, app_errors.ErrResourceNotFound
	}
	return mapControlOperationView(operation)
}

func (s *Server) handleApproveChangeProposal(c *gin.Context) {
	principal, ok := currentControlPrincipal(c)
	if !ok || principal.Type != controlPrincipalAdmin {
		writeServiceError(c, "approve_change_proposal", app_errors.ErrForbidden)
		return
	}
	proposalID := c.Param("proposal_id")
	if !validProposalID(proposalID) {
		writeServiceError(c, "approve_change_proposal", app_errors.ErrBadRequest)
		return
	}
	var request ApproveChangeProposalInput
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "approve_change_proposal", mapControlJSONError(err))
		return
	}
	if _, err := s.service.ApproveChangeProposal(c.Request.Context(), proposalID, request); err != nil {
		writeServiceError(c, "approve_change_proposal", err)
		return
	}
	result, err := s.service.GetChangeProposal(c.Request.Context(), proposalID)
	if err != nil {
		writeServiceError(c, "approve_change_proposal", err)
		return
	}
	setMutationResourceLocator(c, "change-proposal:"+proposalID)
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleRevokeChangeProposal(c *gin.Context) {
	principal, ok := currentControlPrincipal(c)
	if !ok || principal.Type != controlPrincipalAdmin {
		writeServiceError(c, "revoke_change_proposal", app_errors.ErrForbidden)
		return
	}
	proposalID := c.Param("proposal_id")
	if !validProposalID(proposalID) {
		writeServiceError(c, "revoke_change_proposal", app_errors.ErrBadRequest)
		return
	}
	if _, err := s.service.RevokeChangeProposal(c.Request.Context(), proposalID); err != nil {
		writeServiceError(c, "revoke_change_proposal", err)
		return
	}
	result, err := s.service.GetChangeProposal(c.Request.Context(), proposalID)
	if err != nil {
		writeServiceError(c, "revoke_change_proposal", err)
		return
	}
	setMutationResourceLocator(c, "change-proposal:"+proposalID)
	response.SuccessI18n(c, "common.success", result)
}
