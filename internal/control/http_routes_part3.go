package control

import (
	"net/http"

	"gpt-load/internal/platform/httproute"
)

func (s *Server) controlRoutesPart3() []httproute.Route {
	return append(s.controlRoutesPart3A(), s.controlRoutesPart3B()...)
}

func (s *Server) controlRoutesPart3A() []httproute.Route {
	return append(s.controlRoutesPart3AA(), s.controlRoutesPart3AB()...)
}

func (s *Server) controlRoutesPart3AA() []httproute.Route {
	return []httproute.Route{
		controlRoute(
			"control.group-credentials.reveal",
			http.MethodPost,
			"/groups/:group_id/credential/reveal",
			s.auditMutation(newMutationDescriptor(
				"group_credential_reveal",
				"group_credential",
				groupCredentialMutationLocator,
			)),
			s.resolveGroupCredential,
			s.handleRevealGroupCredential,
		),
		controlRoute(
			"control.group-credentials.update",
			http.MethodPut,
			"/groups/:group_id/credential",
			s.auditMutation(newMutationDescriptor(
				"group_credential_update",
				"group_credential",
				groupCredentialMutationLocator,
			)),
			s.resolveGroupCredential,
			s.handleUpdateGroupCredential,
		),
		controlRoute(
			"control.group-credentials.restore",
			http.MethodPost,
			"/groups/:group_id/credential/restore",
			s.auditMutation(newMutationDescriptor(
				"group_credential_restore",
				"group_credential",
				groupCredentialMutationLocator,
			)),
			s.resolveGroupCredential,
			s.handleRestoreGroupCredential,
		),
		controlRoute(
			"control.group-credentials.test",
			http.MethodPost,
			"/groups/:group_id/credential/test",
			s.resolveGroupCredential,
			s.handleTestGroupCredential,
		),
		controlRoute(
			"control.group-credentials.delete",
			http.MethodDelete,
			"/groups/:group_id/credential",
			s.auditMutation(newMutationDescriptor(
				"group_credential_delete",
				"group_credential",
				groupCredentialMutationLocator,
			)),
			s.resolveGroupCredential,
			s.handleDeleteGroupCredential,
		),
	}
}

func (s *Server) controlRoutesPart3AB() []httproute.Route {
	return []httproute.Route{controlRoute(
		"control.group-credentials.import",
		http.MethodPost,
		"/groups/:group_id/credential",
		s.auditMutation(newMutationDescriptor(
			"group_credential_import",
			"group_credential",
			groupCredentialsMutationLocator,
		)),
		s.handleImportGroupCredentials,
	),

		controlRoute(
			"control.group-models.discover",
			http.MethodPost,
			"/groups/:group_id/models/discover",
			s.handleDiscoverGroupModels,
		),
		controlRoute(
			"control.models.discover",
			http.MethodPost,
			"/models/discover",
			s.handleDiscoverModels,
		),
		controlRoute(
			"control.access-keys.create",
			http.MethodPost,
			"/access-keys",
			s.auditMutation(newMutationDescriptor(
				"access_key_create",
				"access_key",
				staticMutationLocator("new"),
			)),
			s.handleCreateAccessKey,
		),
		controlRoute(
			"control.access-keys.options",
			http.MethodGet,
			"/access-keys/options",
			s.handleListAccessKeyOptions,
		),
		controlRoute(
			"control.access-keys.reveal",
			http.MethodPost,
			"/access-keys/:id/reveal",
			s.auditMutation(newMutationDescriptor(
				"access_key_reveal",
				"access_key",
				accessKeyMutationLocator,
			)),
			s.handleRevealAccessKey,
		),
	}
}

func (s *Server) controlRoutesPart3B() []httproute.Route {
	return append(s.controlRoutesPart3BA(), s.controlRoutesPart3BB()...)
}

func (s *Server) controlRoutesPart3BA() []httproute.Route {
	return []httproute.Route{controlRoute(
		"control.access-keys.rotate",
		http.MethodPost,
		"/access-keys/:id/rotate",
		s.auditMutation(newMutationDescriptor(
			"access_key_rotate",
			"access_key",
			accessKeyMutationLocator,
		)),
		s.handleRotateAccessKey,
	),
		controlRoute(
			"control.access-keys.list",
			http.MethodGet,
			"/access-keys",
			s.handleListAccessKeyCollection,
		),
		controlRoute(
			"control.access-keys.update",
			http.MethodPut,
			"/access-keys/:id",
			s.auditMutation(newMutationDescriptor(
				"access_key_update",
				"access_key",
				accessKeyMutationLocator,
			)),
			s.handleUpdateAccessKey,
		),
		controlRoute(
			"control.access-keys.cost-limits.reset",
			http.MethodPost,
			"/access-keys/:id/cost-limits/reset",
			s.auditMutation(newMutationDescriptor(
				"access_key_cost_limits_reset",
				"access_key",
				accessKeyMutationLocator,
			)),
			s.handleResetAccessKeyCostLimits,
		),
		controlRoute(
			"control.access-keys.delete",
			http.MethodDelete,
			"/access-keys/:id",
			s.auditMutation(newMutationDescriptor(
				"access_key_delete",
				"access_key",
				accessKeyMutationLocator,
			)),
			s.handleDeleteAccessKey,
		),
	}
}

func (s *Server) controlRoutesPart3BB() []httproute.Route {
	return []httproute.Route{controlRoute(
		"control.agent-credentials.create",
		http.MethodPost,
		"/agent-credentials",
		s.auditMutation(newMutationDescriptor(
			"agent_credential_create",
			"agent_credential",
			staticMutationLocator("new"),
		)),
		s.handleCreateAgentCredential,
	),
		controlRoute(
			"control.agent-credentials.list",
			http.MethodGet,
			"/agent-credentials",
			s.handleListAgentCredentials,
		),
		controlRoute(
			"control.agent-credentials.disable",
			http.MethodPost,
			"/agent-credentials/:id/disable",
			s.auditMutation(newMutationDescriptor(
				"agent_credential_disable",
				"agent_credential",
				agentCredentialMutationLocator,
			)),
			s.handleDisableAgentCredential,
		),
		controlRoute(
			"control.agent-change-proposals.approve",
			http.MethodPost,
			"/agent-change-proposals/:proposal_id/approve",
			s.auditMutation(newMutationDescriptor(
				"agent_change_proposal_approve",
				"agent_change_proposal",
				changeProposalMutationLocator,
			)),
			s.handleApproveChangeProposal,
		),
		controlRoute(
			"control.agent-change-proposals.revoke",
			http.MethodPost,
			"/agent-change-proposals/:proposal_id/revoke",
			s.auditMutation(newMutationDescriptor(
				"agent_change_proposal_revoke",
				"agent_change_proposal",
				changeProposalMutationLocator,
			)),
			s.handleRevokeChangeProposal,
		),
	}
}
