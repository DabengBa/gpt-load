package channel

import (
	"encoding/json"
	"fmt"
	"strings"

	"gpt-load/internal/channel/spec"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func compileModule(source spec.Definition, extensions compiledExtensions) (definition, error) {
	id := string(source.ID)
	if id == "" || strings.Trim(id, "abcdefghijklmnopqrstuvwxyz0123456789_-") != "" ||
		strings.HasPrefix(id, "_") || strings.HasSuffix(id, "_") {
		return definition{}, fmt.Errorf("invalid channel ID %q", id)
	}
	if strings.TrimSpace(source.Name) == "" || strings.TrimSpace(source.Mark) == "" {
		return definition{}, fmt.Errorf("channel %q has incomplete metadata", id)
	}
	icon := strings.TrimSpace(source.Icon)
	if icon == "" {
		icon = id
	}
	if !source.Provider.ProviderKind.Valid() {
		return definition{}, fmt.Errorf("channel %q has invalid provider kind %q", id, source.Provider.ProviderKind)
	}
	if err := validateConnection(source); err != nil {
		return definition{}, err
	}
	compiled, err := compileModuleParts(id, source, extensions)
	if err != nil {
		return definition{}, err
	}
	return buildModuleDefinition(source, icon, compiled), nil
}

type compiledModuleParts struct {
	params                  objectSchema
	credentials             objectSchema
	validateParams          spec.ParamsNormalizer
	validateCredential      spec.CredentialValidator
	modes                   map[protocol.Protocol]map[execution.Operation]RouteMode
	resolvers               map[routeKey]spec.RouteResolver
	responsesStoreHandlings map[routeKey]ResponsesStoreHandling
	publicRoutes            []RouteDescriptor
	fixedBaseURL            string
	fixedTargetConfig       json.RawMessage
}

func compileModuleParts(id string, source spec.Definition, extensions compiledExtensions) (compiledModuleParts, error) {
	result := compiledModuleParts{}
	var err error
	result.params, err = compileSchema(id, "params", source.Params)
	if err != nil {
		return compiledModuleParts{}, err
	}
	result.credentials, err = compileSchema(id, "credential", source.Credentials)
	if err != nil {
		return compiledModuleParts{}, err
	}
	result.validateParams, err = resolveParamsNormalizer(id, source.ParamsNormalizer, extensions)
	if err != nil {
		return compiledModuleParts{}, err
	}
	result.validateCredential, err = resolveCredentialValidator(id, source.CredentialValidator, extensions)
	if err != nil {
		return compiledModuleParts{}, err
	}
	result.modes, result.resolvers, result.responsesStoreHandlings, result.publicRoutes, err = compileRoutes(
		id,
		source.Routes,
		extensions,
	)
	if err != nil {
		return compiledModuleParts{}, err
	}
	if err := validateProbeContract(source, result.modes); err != nil {
		return compiledModuleParts{}, err
	}
	if err := validateTargetPolicy(source, result.params); err != nil {
		return compiledModuleParts{}, err
	}
	if source.Provider.FixedBaseURL != "" {
		result.fixedBaseURL, err = normalizeBaseURL(source.Provider.FixedBaseURL)
		if err != nil {
			return compiledModuleParts{}, fmt.Errorf("channel %q has invalid fixed base URL: %w", id, err)
		}
		result.fixedTargetConfig = canonicalJSON(map[string]string{"base_url": result.fixedBaseURL})
	}
	return result, nil
}

func buildModuleDefinition(source spec.Definition, icon string, compiled compiledModuleParts) definition {
	return definition{
		responsesWebsocket: source.ResponsesWebsocket,
		descriptor: Descriptor{
			ID:               source.ID,
			Name:             source.Name,
			Mark:             source.Mark,
			Icon:             icon,
			SearchTerms:      append([]string(nil), source.SearchTerms...),
			Description:      source.Description,
			ParamFields:      compiled.params.descriptors(),
			CredentialFields: compiled.credentials.descriptors(),
			Connection: ConnectionDescriptor{
				CredentialInput: source.Connection.CredentialInput,
			},
			Capabilities: publicCapabilities(
				source.Routes,
				source.Provider.ProviderKind,
			),
			Routes:          compiled.publicRoutes,
			ClientProtocols: orderedProtocols(compiled.modes),
		},
		params:                  compiled.params,
		validateParams:          compiled.validateParams,
		credentials:             compiled.credentials,
		validateCredential:      compiled.validateCredential,
		catalogProviderID:       source.Provider.CatalogProviderID,
		providerKind:            source.Provider.ProviderKind,
		probeContract:           source.Provider.ProbeContract,
		connection:              cloneConnection(source.Connection),
		endpointPolicy:          source.Provider.EndpointPolicy,
		fixedBaseURL:            compiled.fixedBaseURL,
		fixedTargetConfig:       compiled.fixedTargetConfig,
		modes:                   compiled.modes,
		resolvers:               compiled.resolvers,
		responsesStoreHandlings: compiled.responsesStoreHandlings,
	}
}
