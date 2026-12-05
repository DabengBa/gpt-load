package gateway

import (
	"errors"
	"github.com/sirupsen/logrus"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/scheduler"
)

func (loop *attemptLoop) recordParameterOverrideFailure(selection scheduler.Selection, err error) {
	code := "parameter_override_failed"
	summary := "Parameter override could not be applied."
	if errors.Is(err, errRequestTooLarge) {
		code = "parameter_override_request_too_large"
		summary = "Parameter override produced a request that is too large."
		if loop.parameterOverrideFailure == nil {
			loop.parameterOverrideFailure = &reasonRequestTooLarge
		}
	} else {
		if loop.parameterOverrideFailure == nil {
			loop.parameterOverrideFailure = &reasonParameterOverrideUnavailable
		}
	}
	loop.recordCaptureCandidatePreparationFailure(selection.Group.Name, code, summary)
	if _, logged := loop.loggedOverrideFailures[selection.GroupID]; !logged {
		utils.LogPlaneBestEffort(
			loop.handler.logger,
			logrus.WarnLevel,
			utils.LogPlaneData,
			logrus.Fields{"group_id": selection.GroupID, "reason": "apply_failed"},
			"Parameter override failed for an upstream Group",
		)
		loop.loggedOverrideFailures[selection.GroupID] = struct{}{}
	}
	loop.iterator.SkipGroup(selection.GroupID)
}
