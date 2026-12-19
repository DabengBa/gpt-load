package control

import (
	"net/http"

	"gpt-load/internal/platform/httproute"
)

func (s *Server) controlRoutesPart2() []httproute.Route {
	return append(s.controlRoutesPart2A(), s.controlRoutesPart2B()...)
}

func (s *Server) controlRoutesPart2A() []httproute.Route {
	return []httproute.Route{
		controlRoute("control.model-probe.run", http.MethodPost, "/model-probe", s.handleModelProbe),
		controlRoute(
			"control.modeltrace-probe.run",
			http.MethodPost,
			"/modeltrace-probe",
			s.handleModelTraceProbe,
		),
		controlRoute("control.modeltrace-probe.retry", http.MethodPost, "/modeltrace-probe/retry", s.handleModelTraceRetry),
		controlRoute(
			"control.model-route-schedule.index",
			http.MethodGet,
			"/model-route/schedule",
			s.handleModelRouteScheduleIndex,
		),
		controlRoute(
			"control.model-route-schedule.detail",
			http.MethodGet,
			"/model-route/schedule/detail",
			s.handleModelRouteScheduleDetail,
		),
		controlRoute(
			"control.model-route-schedule.update",
			http.MethodPatch,
			"/model-route/schedule",
			s.auditMutation(newMutationDescriptor(
				"model_route_schedule_update",
				"model_route_schedule",
				staticMutationLocator("model-route-schedule:global"),
			)),
			s.handleUpdateModelRouteSchedule,
		),
		controlRoute(
			"control.model-route-schedule.recover",
			http.MethodPost,
			"/model-route/schedule/recover",
			s.auditMutation(newMutationDescriptor(
				"model_route_schedule_recover",
				"model_route_schedule",
				staticMutationLocator("model-route-schedule:global"),
			)),
			s.handleRecoverModelRouteScheduleEntry,
		),
		controlRoute("control.settings.get", http.MethodGet, "/settings", s.handleGetSettings),
		controlRoute(
			"control.settings.update",
			http.MethodPut,
			"/settings",
			s.auditMutation(newMutationDescriptor(
				"settings_update",
				"settings",
				staticMutationLocator("settings:global"),
			)),
			s.handleUpdateSettings,
		),
		controlRoute("control.system.info", http.MethodGet, "/system/info", s.handleSystemInfo),
		controlRoute("control.system.runtime", http.MethodGet, "/system/runtime", s.handleSystemRuntime),
		controlRoute("control.system.update", http.MethodGet, "/system/update", s.handleSystemUpdate),
		controlRoute(
			"control.groups.list",
			http.MethodGet,
			"/groups",
			s.handleListGroupCollection,
		),
		controlRoute(
			"control.groups.options",
			http.MethodGet,
			"/groups/options",
			s.handleListGroupOptions,
		),
		controlRoute("control.groups.get", http.MethodGet, "/groups/:group_id", s.handleGetGroupSummary),
		controlRoute(
			"control.groups.settings.get",
			http.MethodGet,
			"/groups/:group_id/settings",
			s.handleGetGroupSettings,
		),
	}
}

func (s *Server) controlRoutesPart2B() []httproute.Route {
	return []httproute.Route{controlRoute(
		"control.groups.create",
		http.MethodPost,
		"/groups",
		s.auditMutation(newMutationDescriptor(
			"group_create",
			"group",
			staticMutationLocator("new"),
		)),
		s.handleCreateGroup,
	),
		controlRoute(
			"control.groups.copy",
			http.MethodPost,
			"/groups/:group_id/copy",
			s.auditMutation(newMutationDescriptor(
				"group_copy",
				"group",
				groupMutationLocator,
			)),
			s.handleCopyGroup,
		),
		controlRoute(
			"control.groups.settings.update",
			http.MethodPut,
			"/groups/:group_id/settings",
			s.auditMutation(newMutationDescriptor(
				"group_settings_update",
				"group",
				groupMutationLocator,
			)),
			s.handleUpdateGroupSettings,
		),
		controlRoute(
			"control.groups.configuration.update",
			http.MethodPut,
			"/groups/:group_id/configuration",
			s.auditMutation(newMutationDescriptor("group_configuration_update", "group", groupMutationLocator)),
			s.handleUpdateGroupConfiguration,
		),
		controlRoute(
			"control.groups.models.get",
			http.MethodGet,
			"/groups/:group_id/models",
			s.handleGetGroupModels,
		),
		controlRoute(
			"control.groups.models.update",
			http.MethodPut,
			"/groups/:group_id/models",
			s.auditMutation(newMutationDescriptor(
				"group_update_models",
				"group",
				groupMutationLocator,
			)),
			s.handleUpdateGroupModels,
		),
		controlRoute(
			"control.groups.delete",
			http.MethodDelete,
			"/groups/:group_id",
			s.auditMutation(newMutationDescriptor(
				"group_delete",
				"group",
				groupMutationLocator,
			)),
			s.handleDeleteGroup,
		),
		controlRoute(
			"control.group-credentials.detail",
			http.MethodGet,
			"/groups/:group_id/credential",
			s.handleGetGroupCredential,
		),
	}
}
