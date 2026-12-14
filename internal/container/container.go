// Package container assembles the 2.0 dependency graph with dig.
package container

import (
	"fmt"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
	"go.uber.org/dig"
	"gorm.io/gorm"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/affinity"
	"gpt-load/internal/agent"
	"gpt-load/internal/app"
	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	"gpt-load/internal/control"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	bifrostexecutor "gpt-load/internal/execution/bifrost"
	"gpt-load/internal/gateway"
	"gpt-load/internal/health"
	"gpt-load/internal/httplifecycle"

	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/platform/encryption"
	"gpt-load/internal/platform/httpclient"
	"gpt-load/internal/platform/httproute"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/pricing"
	"gpt-load/internal/provideradapter"
	"gpt-load/internal/ratelimit"
	"gpt-load/internal/releasecheck"
	"gpt-load/internal/requestlog"
	"gpt-load/internal/state"
	stateloader "gpt-load/internal/state/loader"
	"gpt-load/internal/storage"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/webui"

	"github.com/sirupsen/logrus"
)

func coreProviders() []any {
	return []any{
		config.Load,
		func(cfg *config.Config) (encryption.Service, error) {
			return encryption.NewServiceWithKeyFile(cfg.EncryptionKey, cfg.DataDir)
		},
		func(cfg *config.Config) (*gorm.DB, error) {
			db, err := storage.OpenConfigured(cfg)
			if err == nil {
				logrus.WithField("event", "startup.database_open").Info("database opened")
			}
			return db, err
		},
		httplifecycle.NewCoordinator,
		app.NewEngineWithLifecycle,
		app.NewAdminEngineWithLifecycle,
		webui.NewServer,
		state.NewCredentialRegistry,
		state.NewResponseBindings,
		state.NewGeminiInteractionBindings,
		affinity.NewCache,
		storage.NewAffinityStore,
		func(store *storage.AffinityStore) affinity.BindingStore { return store },
		func(store *storage.AffinityStore) affinity.DurableBindingCleaner { return store },
		func(manager *state.Manager) func() affinity.DurablePolicy {
			return func() affinity.DurablePolicy {
				snapshot := manager.Current()
				if snapshot == nil {
					return affinity.DurablePolicy{}
				}
				return affinity.DurablePolicy{
					TTL:      snapshot.Settings.AffinityTTL,
					Capacity: snapshot.Settings.AffinityCapacity,
				}
			}
		},
	}
}

func controlProviders() []any {
	return []any{
		accessquota.NewRuntime,
		channel.CompileRegistry,
		control.NewPriceRuntime,
		control.NewCatalogBootstrap,
		func(bootstrap *control.CatalogBootstrap) *catalog.Runtime { return bootstrap.Runtime },
		health.NewStatsStore,
		health.NewMutationCoordinator,
		ratelimit.NewAccessKeyRPM,
		func(limiter *ratelimit.AccessKeyRPM) gateway.AccessKeyRPMLimiter {
			return limiter
		},
		func(manager *state.Manager) requestlog.RetentionPolicyProvider {
			return retentionSnapshotProvider{manager: manager}
		},
		func(runtime *control.PriceRuntime) gateway.PriceTableProvider {
			return priceRuntimeProvider{runtime: runtime}
		},
		func(
			db *gorm.DB,
			redactor *redact.Redactor,
			retention requestlog.RetentionPolicyProvider,
			quotaRuntime *accessquota.Runtime,
		) *requestlog.Service {
			service := requestlog.NewService(db, redactor, retention, quotaRuntime)
			return service
		},
		func(service *requestlog.Service) telemetry.RequestLogSink {
			return service
		},
		func(service *requestlog.Service) control.RequestLogReader {
			return service
		},
		func(service *requestlog.Service) control.UsageStatReader {
			return service
		},
		func(service *requestlog.Service) control.HomeStatisticsReader {
			return service
		},
		func(service *requestlog.Service) control.RequestLogStatsReader {
			return service
		},
		func(service *requestlog.Service) control.RequestLogCleaner {
			return service
		},
		func(service *requestlog.Service) app.RequestLogRuntime {
			return service
		},
		func(
			cfg *config.Config,
			registry *state.CredentialRegistry,
			stats *health.StatsStore,
			responseBindings *state.ResponseBindings,
			interactionBindings *state.GeminiInteractionBindings,
		) app.RuntimeStateCheckpoint {
			return app.RuntimeStateCheckpointGroup{
				app.NewFileRuntimeStateCheckpoint(cfg.DataDir, registry, stats, responseBindings),
				app.NewGeminiInteractionRuntimeStateCheckpoint(cfg.DataDir, interactionBindings),
			}
		},
		func(
			registry *state.CredentialRegistry,
			requestLogCleaner control.RequestLogCleaner,
			operationRecovery *control.Service,
			catalogSync *control.CatalogSyncCoordinator,
			affinityCleaner affinity.DurableBindingCleaner,
			affinityPolicy func() affinity.DurablePolicy,
			stats *health.StatsStore,
			siteInfoSync *control.SiteInfoSyncCoordinator,
		) *control.Runtime {
			runtime := control.NewRuntime(
				registry,
				requestLogCleaner,
				operationRecovery,
				catalogSync,
				affinityCleaner,
				affinityPolicy,
			)
			runtime.SetHealthStats(stats)
			runtime.SetSiteInfoSync(siteInfoSync)
			return runtime
		},
		func(runtime *control.Runtime) app.ControlRuntime { return runtime },
	}
}

func httpProviders() []any {
	return []any{
		httpclient.NewHTTPClientManager,
		newSystemOutboundProxyProvider,
		releasecheck.NewClient,
		releasecheck.NewChecker,
		func(
			manager *httpclient.HTTPClientManager,
			proxyProvider httpclient.OutboundProxyProvider,
		) *catalog.Client {
			return catalog.NewClient(manager, proxyProvider)
		},
		redact.New,
		func(manager *httpclient.HTTPClientManager) *http.Client {
			return manager.GetClient(&httpclient.Config{
				ConnectTimeout:        15 * time.Second,
				IdleConnTimeout:       90 * time.Second,
				MaxIdleConns:          100,
				MaxIdleConnsPerHost:   20,
				ResponseHeaderTimeout: 120 * time.Second,
				DisableCompression:    true,
				WriteBufferSize:       32 * 1024,
				ReadBufferSize:        32 * 1024,
				ForceAttemptHTTP2:     true,
				TLSHandshakeTimeout:   15 * time.Second,
				ExpectContinueTimeout: time.Second,
			})
		},
	}
}

func executionProviders() []any {
	return []any{
		dialect.NewOpenAI,
		dialect.NewOpenAIResponses,
		dialect.NewOpenAIImages,
		dialect.NewOpenAIEmbeddings,
		dialect.NewRerank,
		dialect.NewAnthropic,
		dialect.NewGemini,
		dialect.NewGeminiEmbeddings,
		dialect.NewGeminiInteractions,
		func(
			openAI *dialect.OpenAI,
			openAIResponses *dialect.OpenAIResponses,
			openAIImages *dialect.OpenAIImages,
			openAIEmbeddings *dialect.OpenAIEmbeddings,
			rerank *dialect.Rerank,
			anthropic *dialect.Anthropic,
			gemini *dialect.Gemini,
			geminiEmbeddings *dialect.GeminiEmbeddings,
			geminiInteractions *dialect.GeminiInteractions,
		) dialect.Set {
			return dialect.NewSet(openAI, openAIResponses, openAIImages, openAIEmbeddings, rerank, anthropic, gemini, geminiEmbeddings, geminiInteractions)
		},
		func(registry *channel.Registry) (*bifrostexecutor.RuntimeManager, error) {
			return bifrostexecutor.NewManagedRuntime(registry)
		},
		func(adapters *provideradapter.Registry, quotaRuntime *accessquota.Runtime) *state.Manager {
			manager := state.NewManager()
			manager.SetSnapshotReconciler(runtimeSnapshotReconciler{
				adapters: adapters, accessQuota: quotaRuntime,
			})
			return manager
		},
		newProviderAdapterRegistry,
		func(registry *provideradapter.Registry) execution.Executor { return registry },
		func(runtime *bifrostexecutor.RuntimeManager) app.ExecutionRuntime { return runtime },
		gateway.NewExecutionForwarder,
		func(forwarder *gateway.ExecutionForwarder) gateway.AttemptForwarder { return forwarder },
		gateway.NewHandlerWithLifecycle,
		control.NewService,
		control.NewCatalogSyncCoordinator,
		control.NewSiteInfoSyncCoordinator,
		func(service *control.Service) app.StartupBootstrap { return service },
		func(service *control.Service) app.StartupRecovery { return service },
		func(
			cfg *config.Config,
			service *control.Service,
			checker *releasecheck.Checker,
		) *control.Server {
			return control.NewServerWithReleaseUpdateChecker(cfg, service, checker)
		},
		newHTTPRegistry,
		func(
			db *gorm.DB,
			manager *state.Manager,
			registry *state.CredentialRegistry,
			channelRegistry *channel.Registry,
			encryptionService encryption.Service,
			quotaRuntime *accessquota.Runtime,
		) app.RuntimeStateLoader {
			return stateloader.NewWithCredentialValidation(
				db,
				manager,
				registry,
				channelRegistry,
				encryptionService,
				quotaRuntime,
			)
		},
		newApplication,
	}
}

func newApplication(
	engine *gin.Engine,
	adminEngine *app.AdminEngine,
	cfg *config.Config,
	db *gorm.DB,
	startupBootstrap app.StartupBootstrap,
	startupRecovery app.StartupRecovery,
	runtimeState app.RuntimeStateLoader,
	runtimeCheckpoint app.RuntimeStateCheckpoint,
	lifecycle *httplifecycle.Coordinator,
	controlRuntime app.ControlRuntime,
	requestLogs app.RequestLogRuntime,
	executionRuntime app.ExecutionRuntime,
	debugCapture app.DebugCaptureRuntime,
) *app.App {
	return app.NewApp(app.AppParams{
		Engine:            engine,
		AdminEngine:       adminEngine,
		Config:            cfg,
		DB:                db,
		StartupBootstrap:  startupBootstrap,
		StartupRecovery:   startupRecovery,
		RuntimeState:      runtimeState,
		RuntimeCheckpoint: runtimeCheckpoint,
		Lifecycle:         lifecycle,
		ControlRuntime:    controlRuntime,
		RequestLogs:       requestLogs,
		ExecutionRuntime:  executionRuntime,
		DebugCapture:      debugCapture,
	})
}

// BuildContainer creates the 2.0 runtime foundation dependency graph.
func BuildContainer() (*dig.Container, error) {
	dependencyContainer := dig.New()
	providers := []any{}
	providers = append(providers, coreProviders()...)
	providers = append(providers, controlProviders()...)
	providers = append(providers, httpProviders()...)
	providers = append(providers, executionProviders()...)

	for _, provider := range providers {
		if err := dependencyContainer.Provide(provider); err != nil {
			return nil, err
		}
	}
	if err := provideDebugCapture(dependencyContainer); err != nil {
		return nil, err
	}
	if err := configureDebugCapture(dependencyContainer); err != nil {
		return nil, err
	}
	if err := provideAgent(dependencyContainer); err != nil {
		return nil, err
	}
	if err := configureAgent(dependencyContainer); err != nil {
		return nil, err
	}
	if err := registerHTTPRoutes(dependencyContainer); err != nil {
		return nil, fmt.Errorf("register HTTP routes: %w", err)
	}
	return dependencyContainer, nil
}

func registerHTTPRoutes(dependencyContainer *dig.Container) error {
	return dependencyContainer.Invoke(func(
		engine *gin.Engine,
		adminEngine *app.AdminEngine,
		cfg *config.Config,
		controlServer *control.Server,
		agentServer *agent.Server,
		webUIServer *webui.Server,
		gatewayHandler *gateway.Handler,
	) error {
		modules := httpModules(gatewayHandler, controlServer, agentServer, webUIServer)
		if cfg.Server.MetricsEnabled {
			modules = append(modules, controlServer.MetricsModule(true))
		}
		return registerHTTPRoutesWithEngines(engine, adminEngine.Engine, cfg, modules, gatewayHandler)
	})
}

func registerHTTPRoutesWithEngines(
	engine *gin.Engine,
	adminEngine *gin.Engine,
	cfg *config.Config,
	modules []httproute.Module,
	gatewayHandler *gateway.Handler,
) error {
	engine.Use(gatewayHandler.DownstreamHeadersMiddleware())
	if cfg.Server.AdminPort == 0 {
		registry, err := httproute.NewRegistry(modules...)
		if err != nil {
			return err
		}
		return registry.Bind(engine)
	}

	dataModules, err := httproute.DataSelfServiceModules(modules)
	if err != nil {
		return err
	}
	dataRegistry, err := httproute.NewRegistry(dataModules...)
	if err != nil {
		return err
	}
	adminRegistry, err := httproute.NewRegistry(modules...)
	if err != nil {
		return err
	}
	adminEngine.Use(gatewayHandler.DownstreamHeadersMiddleware())
	if err := dataRegistry.Bind(engine); err != nil {
		return err
	}
	return adminRegistry.Bind(adminEngine)
}

func newSystemOutboundProxyProvider(manager *state.Manager) httpclient.OutboundProxyProvider {
	fallback, err := outboundproxy.Resolve(nil, nil, nil, outboundproxy.Environment())
	if err != nil {
		fallback = outboundproxy.Effective{
			Config: outboundproxy.Config{Mode: outboundproxy.ModeDirect},
			Source: outboundproxy.SourceDefault,
		}
	}
	return func() outboundproxy.Effective {
		if manager != nil {
			if snapshot := manager.Current(); snapshot != nil {
				return snapshot.GlobalProxy
			}
		}
		return fallback
	}
}

type runtimeSnapshotReconciler struct {
	adapters    *provideradapter.Registry
	accessQuota *accessquota.Runtime
}

func newProviderAdapterRegistry(
	channels *channel.Registry,
	bifrost *bifrostexecutor.RuntimeManager,
) (*provideradapter.Registry, error) {
	bindings := []provideradapter.Binding{
		{ProviderKind: channel.ProviderOpenAI, Adapter: bifrost},
		{ProviderKind: channel.ProviderAnthropic, Adapter: bifrost},
		{ProviderKind: channel.ProviderGemini, Adapter: bifrost},
		{ProviderKind: channel.ProviderMultiProtocolGateway, Adapter: bifrost},
		{ProviderKind: channel.ProviderOpenAICompatible, Adapter: bifrost},
		{ProviderKind: channel.ProviderAzureOpenAI, Adapter: bifrost},
		{ProviderKind: channel.ProviderAWSBedrock, Adapter: bifrost},
		{ProviderKind: channel.ProviderGoogleVertex, Adapter: bifrost},
		{ProviderKind: channel.ProviderDeepSeek, Adapter: bifrost},
		{ProviderKind: channel.ProviderOpenRouter, Adapter: bifrost},
		{ProviderKind: channel.ProviderGroq, Adapter: bifrost},
		{ProviderKind: channel.ProviderXAI, Adapter: bifrost},
	}
	return provideradapter.NewRegistry(channels, bindings)
}

func (reconciler runtimeSnapshotReconciler) ReconcileConfigSnapshot(snapshot *state.ConfigSnapshot) error {
	if reconciler.adapters == nil {
		return fmt.Errorf("reconcile provider runtimes: adapter registry is unavailable")
	}
	if reconciler.accessQuota == nil {
		return fmt.Errorf("reconcile access key cost limits: runtime is unavailable")
	}
	targets := make([]provideradapter.RuntimeTarget, 0)
	if snapshot != nil {
		targets = make([]provideradapter.RuntimeTarget, 0, len(snapshot.Groups))
		for _, group := range snapshot.Groups {
			targets = append(targets, provideradapter.RuntimeTarget{
				Target: group.ResolvedTarget,
				Proxy:  group.Proxy,
			})
		}
	}
	if err := reconciler.adapters.ReconcileTargets(targets); err != nil {
		return err
	}
	return reconciler.accessQuota.Reconcile(snapshot.AccessQuotaDefinitions())
}

func httpModules(
	gatewayHandler *gateway.Handler,
	controlServer *control.Server,
	agentServer *agent.Server,
	webUIServer *webui.Server,
) []httproute.Module {
	return []httproute.Module{
		app.HTTPModule(),
		controlServer.HTTPModule(),
		agentServer.Module(),
		gatewayHandler.HTTPModule(),
		webUIServer.HTTPModule(),
	}
}

func newHTTPRegistry(
	gatewayHandler *gateway.Handler,
	controlServer *control.Server,
	agentServer *agent.Server,
	webUIServer *webui.Server,
) (*httproute.Registry, error) {
	return httproute.NewRegistry(httpModules(gatewayHandler, controlServer, agentServer, webUIServer)...)
}

type priceRuntimeProvider struct {
	runtime *control.PriceRuntime
}

func (provider priceRuntimeProvider) Load() *pricing.Table {
	return provider.runtime.Load()
}
