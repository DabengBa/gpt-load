package control

import (
	"net/http"

	"gpt-load/internal/platform/httproute"
)

func (s *Server) controlRoutesPart1() []httproute.Route {
	routes := []httproute.Route{
		controlRoute("control.auth.session", http.MethodGet, "/auth/session", s.handleAuthSession),
		controlRoute("control.channels.list", http.MethodGet, "/channels", s.handleListChannels),
		controlRoute("control.models.list", http.MethodGet, "/models", s.handleListProjectModels),
		controlRoute(
			"control.model-prices.catalog",
			http.MethodGet,
			"/model-prices/catalog",
			s.handleSearchModelPriceCatalog,
		),
		controlRoute(
			"control.model-prices.detail",
			http.MethodGet,
			"/model-prices/:id",
			s.handleGetUpstreamModelDetail,
		),
		controlRoute(
			"control.model-price-rules.list",
			http.MethodGet,
			"/model-price-rules",
			s.handleListModelPriceRules,
		),
		controlRoute(
			"control.model-price-rules.preview",
			http.MethodPost,
			"/model-price-rules/preview",
			s.handlePreviewModelPriceMatch,
		),
		controlRoute(
			"control.model-price-rules.create",
			http.MethodPost,
			"/model-price-rules",
			s.auditMutation(newMutationDescriptor(
				"model_price_rule_create",
				"model_price_rule",
				staticMutationLocator("new"),
			)),
			s.handleCreateModelPriceRule,
		),
		controlRoute(
			"control.model-price-rules.update",
			http.MethodPut,
			"/model-price-rules/:id",
			s.auditMutation(newMutationDescriptor(
				"model_price_rule_update",
				"model_price_rule",
				modelPriceRuleMutationLocator,
			)),
			s.handleUpdateModelPriceRule,
		),
		controlRoute(
			"control.model-price-rules.delete",
			http.MethodDelete,
			"/model-price-rules/:id",
			s.auditMutation(newMutationDescriptor(
				"model_price_rule_delete",
				"model_price_rule",
				modelPriceRuleMutationLocator,
			)),
			s.handleDeleteModelPriceRule,
		),
	}
	return append(routes, s.controlRoutesPart1Tail()...)
}

func (s *Server) controlRoutesPart1Tail() []httproute.Route {
	routes := []httproute.Route{
		controlRoute(
			"control.model-prices.list",
			http.MethodGet,
			"/model-prices",
			s.handleListModelPrices,
		),
		controlRoute(
			"control.model-prices.sync",
			http.MethodPost,
			"/model-prices/sync",
			s.auditMutation(newMutationDescriptor(
				"model_prices_sync",
				"model_price",
				staticMutationLocator("model-prices:catalog"),
			)),
			s.handleSyncModelPrices,
		),
		controlRoute(
			"control.model-prices.update",
			http.MethodPut,
			"/model-prices/:id",
			s.auditMutation(newMutationDescriptor(
				"model_price_update",
				"model_price",
				modelPriceMutationLocator,
			)),
			s.handleUpdateModelPrice,
		),
		controlRoute(
			"control.model-prices.reset",
			http.MethodPost,
			"/model-prices/:id/reset",
			s.auditMutation(newMutationDescriptor(
				"model_price_reset",
				"model_price",
				modelPriceMutationLocator,
			)),
			s.handleResetModelPrice,
		),
		controlRoute(
			"control.model-prices.delete",
			http.MethodDelete,
			"/model-prices/:id",
			s.auditMutation(newMutationDescriptor(
				"model_price_delete",
				"model_price",
				modelPriceMutationLocator,
			)),
			s.handleDeleteModelPrice,
		),
	}
	return append(routes, s.controlRoutesPart1End()...)
}

func (s *Server) controlRoutesPart1End() []httproute.Route {
	return []httproute.Route{
		controlRoute("control.announcements.list", http.MethodGet, "/announcements", s.handleGetAnnouncements),
		controlRoute(
			"control.groups.site-info.retry",
			http.MethodPost,
			"/groups/:group_id/site-info/retry",
			s.auditMutation(newMutationDescriptor("group_site_info_retry", "group", groupMutationLocator)),
			s.handleRetryGroupSiteInfo,
		),
		controlRoute("control.home", http.MethodGet, "/home", s.handleHome),
		controlRoute(
			"control.home.statistics",
			http.MethodGet,
			"/home/statistics",
			s.handleHomeStatistics,
		),
		controlRoute("control.health", http.MethodGet, "/health", s.handleRuntimeHealth),
		controlRoute("control.sqlite-maintenance.status", http.MethodGet, "/sqlite-maintenance", s.handleSQLiteMaintenanceStatus),
		controlRoute("control.debug-captures.list", http.MethodGet, "/debug-captures", s.handleListDebugCaptures),
		controlRoute("control.debug-captures.detail", http.MethodGet, "/debug-captures/:capture_id", s.handleGetDebugCapture),
		controlRoute("control.debug-captures.download", http.MethodGet, "/debug-captures/:capture_id/download", s.handleDownloadDebugCapture),
		controlRoute("control.logs.list", http.MethodGet, "/logs", s.handleListRequestLogs),
		controlRoute("control.logs.facets", http.MethodGet, "/logs/facets", s.handleRequestLogFacets),
		controlRoute("control.logs.get", http.MethodGet, "/logs/:request_id", s.handleGetRequestLog),
		controlRoute("control.usage", http.MethodGet, "/usage", s.handleUsage),
		controlRoute("control.route.inspect", http.MethodPost, "/route/inspect", s.handleRouteInspect),
	}
}
