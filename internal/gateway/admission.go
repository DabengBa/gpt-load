package gateway

import (
	"context"
	"errors"
	"gpt-load/internal/metrics"
	"net/http"
	"slices"
	"strings"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/contentcoding"
	platformheader "gpt-load/internal/platform/httpheader"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

// admissionInput carries the authenticated request context into admission.
// It is deliberately gin-free so the whole admission decision can be tested
// without HTTP plumbing.
type admissionInput struct {
	body      *requestBody
	request   *http.Request
	route     route
	snapshot  *state.ConfigSnapshot
	accessKey state.AccessKeyView
	recorder  *requestRecorder
}

// admissionRejection is a rejection expressed as a value. The handler maps it
// onto the wire; the reason catalog itself is the frozen HTTP contract.
type admissionRejection struct {
	reason        reason
	retryAfter    *int
	headers       http.Header
	quotaDecision *accessquota.Decision
	// affinity carries the observation the recorder needs when the rejection
	// happens after affinity resolution (matching the original ordering where
	// setAffinityKey/setAffinityObservations ran before the err check).
	affinity *requestAffinity
}

// requestDispatch is the frozen admission outcome consumed by the attempt
// loop: everything needed to forward, nothing about how it was decided.
type requestDispatch struct {
	snapshot              *state.ConfigSnapshot
	dialect               dialect.Dialect
	parsed                *dialect.ParsedRequest
	metadata              dialect.RequestMetadata
	model                 string
	originalModel         string
	streamMode            streamDelivery
	query                 scheduler.Query
	allowedCredentialRefs map[uint]state.CredentialRef
	affinity              requestAffinity
	quotaAdmission        *requestAccessQuotaAdmission
	modelsOnly            bool
}

type admissionOutcome struct {
	dispatch  *requestDispatch
	rejection *admissionRejection
	cancelled bool
	// inspected carries the parsed request metadata once InspectRequest has
	// succeeded, even when the outcome is a rejection or cancellation, so the
	// handler can keep the capture operation observation identical to the
	// original ordering.
	inspected *dialect.RequestMetadata
}

func (outcome admissionOutcome) withInspected(
	metadata *dialect.RequestMetadata,
) admissionOutcome {
	outcome.inspected = metadata
	return outcome
}

func rejectAdmission(value reason) admissionOutcome {
	return admissionOutcome{rejection: &admissionRejection{reason: value}}
}

func rejectAdmissionRetryAfter(value reason, retryAfterSeconds int) admissionOutcome {
	return admissionOutcome{rejection: &admissionRejection{
		reason:     value,
		retryAfter: &retryAfterSeconds,
	}}
}

// admitRequest owns the whole "may this request run, and where" decision:
// quota, rate limit, protocol decode, route resolution, and affinity. It never
// writes to the client; rejections and cancellations are reported as values.
func (handler *Handler) admitRequest(
	ctx context.Context,
	in admissionInput,
) admissionOutcome {
	accessKey := in.accessKey
	snapshot := in.snapshot
	selectedRoute := in.route
	recorder := in.recorder

	quotaAdmission := &requestAccessQuotaAdmission{accessKeyID: accessKey.ID, concurrencyLimit: accessKey.ConcurrencyLimit}
	if handler.accessQuota != nil {
		quotaAdmission.snapshot = snapshot
	}
	if quotaAdmission != nil && handler.accessQuota != nil {
		quotaDecision := accessquota.Decision{}
		if quotaAdmission.snapshot == nil {
			quotaDecision = handler.accessQuota.Check(accessKey.ID, handler.quotaNow())
		} else {
			var current bool
			quotaDecision, current = handler.checkAccessQuotaForSnapshot(
				quotaAdmission.snapshot,
				accessKey.ID,
				handler.quotaNow(),
			)
			if !current {
				return rejectAdmissionRetryAfter(reasonConfigurationChanged, 1)
			}
		}
		if !quotaDecision.Allowed {
			metrics.IncQuotaRejection("budget")
			return admissionOutcome{rejection: &admissionRejection{
				reason:        reasonAccessKeyCostLimitExceeded,
				quotaDecision: &quotaDecision,
			}}
		}
	}
	limitDecision := handler.limiter.Allow(accessKey.ID, accessKey.RPMLimit)
	if !limitDecision.Allowed {
		return rejectAdmissionRetryAfter(
			reasonAccessKeyRateLimited,
			retryAfterSeconds(limitDecision.RetryAfter),
		)
	}
	if selectedRoute.Kind == endpointModels {
		if !contentcoding.IdentityAcceptable(
			headerFieldValues(in.request.Header, "Accept-Encoding"),
		) {
			return rejectAdmission(reasonNotAcceptable)
		}
		return admissionOutcome{dispatch: &requestDispatch{modelsOnly: true}}
	}

	selectedDialect, dialectReady := handler.dialects[selectedRoute.Protocol]
	if !dialectReady || selectedRoute.Kind != endpointForward {
		handler.logDataPlaneRouteNotFound(in.request, accessKey.ID)
		return rejectAdmission(reasonEndpointNotFound)
	}
	encoding, err := contentcoding.ParseContentEncoding(
		headerFieldValues(in.request.Header, "Content-Encoding"),
	)
	if err != nil {
		return admissionOutcome{rejection: &admissionRejection{
			reason: reasonUnsupportedContentEncoding,
			headers: http.Header{
				"Accept-Encoding": {contentcoding.SupportedRequestEncodings},
			},
		}}
	}
	if !contentcoding.IdentityAcceptable(
		headerFieldValues(in.request.Header, "Accept-Encoding"),
	) {
		return rejectAdmission(reasonNotAcceptable)
	}

	body, err := in.body.read(
		in.request,
		encoding,
		maxRequestBodyBytes,
		maxRequestBodyBytes,
	)
	if err != nil {
		if errors.Is(err, errRequestBodyReadTimeout) {
			return rejectAdmission(reasonRequestBodyReadTimeout)
		}
		if ctx.Err() != nil {
			recorder.completeCanceled(ctx, 0, -1)
			return admissionOutcome{cancelled: true}
		}
		switch {
		case errors.Is(err, errBodyStorage):
			return rejectAdmission(reasonBodyStorage)
		case errors.Is(err, errRequestTooLarge):
			return rejectAdmission(reasonRequestTooLarge)
		case errors.Is(err, contentcoding.ErrInvalidContentEncoding):
			return rejectAdmission(reasonInvalidContentEncoding)
		default:
			return rejectAdmission(reasonInvalidProtocolRequest)
		}
	}
	requestHeaders := in.request.Header.Clone()
	platformheader.StripRepresentationMetadata(requestHeaders)
	parsed := &dialect.ParsedRequest{
		Method:   in.request.Method,
		Path:     in.request.URL.Path,
		RawQuery: in.request.URL.RawQuery,
		Header:   requestHeaders,
		Body:     body,
	}
	metadata, err := selectedDialect.InspectRequest(parsed)
	if err != nil {
		if ctx.Err() != nil {
			recorder.completeCanceled(ctx, 0, -1)
			return admissionOutcome{cancelled: true}
		}
		return rejectAdmission(reasonInvalidProtocolRequest)
	}
	inspected := &metadata
	model := ""
	if metadata.Model != nil {
		model = *metadata.Model
	}
	if len(model) > maxDataPlaneModelBytes {
		return rejectAdmission(reasonInvalidProtocolRequest).withInspected(inspected)
	}
	if ctx.Err() != nil {
		recorder.completeCanceled(ctx, 0, -1)
		return admissionOutcome{cancelled: true}.withInspected(inspected)
	}
	streamMode, streamRejectReason := evaluateStreamDelivery(
		selectedRoute.Protocol,
		metadata.Operation,
		metadata.Stream,
	)
	if streamMode == streamDeliveryReject {
		return rejectAdmission(*streamRejectReason).withInspected(inspected)
	}
	query := scheduler.Query{
		ClientProtocol:           selectedRoute.Protocol,
		Operation:                metadata.Operation,
		RouteRequirement:         metadata.RouteRequirement,
		ResponsesStorePreference: metadata.ResponsesStorePreference,
		ExternalModel:            metadata.Model,
		AccessKey:                accessKey,
	}
	isNativeInteraction := selectedRoute.Protocol == protocol.GeminiInteractions
	originalModel := model
	var binding state.ResponseBinding
	boundID := metadata.ResponseResourceID
	boundFailure := reasonResponseResourceNotFound
	if boundID == "" {
		boundID = metadata.PreviousResponseID
		boundFailure = reasonResponseBindingNotFound
	}
	if boundID != "" {
		var found bool
		if isNativeInteraction {
			binding, found = handler.interactionBindings.Lookup(accessKey.ID, boundID)
		} else {
			binding, found = handler.responseBindings.Lookup(accessKey.ID, boundID)
		}
		if !found {
			return rejectAdmission(boundFailure).withInspected(inspected)
		}
		converted := !isNativeInteraction && binding.Protocol == string(protocol.OpenAIResponses)
		group := snapshot.Groups[binding.GroupID]
		if (group.ChannelID == channel.GeminiInteractions) != (isNativeInteraction || converted) {
			return rejectAdmission(boundFailure).withInspected(inspected)
		}
		if isNativeInteraction || converted {
			if (isNativeInteraction && binding.Protocol != string(protocol.GeminiInteractions)) ||
				binding.Model == "" || binding.EntryID == "" || binding.UpstreamModelID == "" {
				return rejectAdmission(boundFailure).withInspected(inspected)
			}
			originalModel = binding.Model
			if metadata.Model != nil && strings.TrimSpace(*metadata.Model) != originalModel {
				return rejectAdmission(reasonModelFiltered).withInspected(inspected)
			}
			if len(accessKey.Filters.Models) > 0 {
				if _, allowed := accessKey.Filters.Models[originalModel]; !allowed {
					return rejectAdmission(reasonModelFiltered).withInspected(inspected)
				}
			}
			// Permissions are checked against the original model-bearing create
			// route, separately from the model-less lifecycle endpoint.
			create := query
			create.ExternalModel = &originalModel
			create.Operation = execution.OperationInteractionsCreate
			create.RouteRequirement = execution.RouteRequirementNative
			if converted {
				create.Operation = execution.OperationResponsesCreate
				create.ResponsesStorePreference = execution.ResponsesStorePreferenceRequireStored
			}
			create.RequiredEntryID = binding.EntryID
			create.RequiredUpstreamModel = binding.UpstreamModelID
			if !slices.Contains(scheduler.CandidateGroupIDsForQuery(snapshot, create), binding.GroupID) {
				return rejectAdmission(boundFailure).withInspected(inspected)
			}
			if metadata.ResponseResourceID != "" {
				query.ExternalModel = nil
				query.PermissionModel = &originalModel
			} else {
				query.ExternalModel = &originalModel
				query.RequiredEntryID = binding.EntryID
				query.RequiredUpstreamModel = binding.UpstreamModelID
			}
		}
		query.PreferredCredentialID = binding.CredentialID
		query.PreferredGroupID = binding.GroupID
		query.PreferredIdentityGeneration = binding.IdentityGeneration
	}
	candidateGroupIDs := scheduler.CandidateGroupIDsForQuery(snapshot, query)
	capturedRefs := handler.registry.CaptureActiveCredentialRefs(candidateGroupIDs)
	allowedCredentialRefs := make(map[uint]state.CredentialRef, len(capturedRefs))
	allowedCredentialIDs := make(map[uint]struct{}, len(capturedRefs))
	for _, ref := range capturedRefs {
		allowedCredentialRefs[ref.ID] = ref
		allowedCredentialIDs[ref.ID] = struct{}{}
	}
	query.AllowedCredentialIDs = allowedCredentialIDs
	var requestAff requestAffinity
	if boundID != "" {
		clear(allowedCredentialIDs)
		if owner, exists := allowedCredentialRefs[binding.CredentialID]; exists &&
			owner.GroupID == binding.GroupID && owner.IdentityGeneration == binding.IdentityGeneration {
			allowedCredentialIDs[owner.ID] = struct{}{}
		}
	} else {
		requestID := ""
		if recorder != nil {
			requestID = recorder.requestID
		}
		requestAff = handler.resolveRequestAffinity(
			ctx,
			snapshot, requestID, accessKey.ID, selectedRoute.Protocol, model, metadata.Operation,
			metadata, allowedCredentialRefs,
		)
		query.PreferredCredentialID = requestAff.preferredCredentialID
		query.PreferredIdentityGeneration = requestAff.preferredIdentityGeneration
		query.PreferredGroupID = requestAff.boundTarget.GroupID
		query.PreferredEntryID = requestAff.boundTarget.EntryID
		query.PreferredUpstreamModel = requestAff.boundTarget.UpstreamModelID
	}
	if requestAff.err != nil {
		outcome := rejectAdmissionRetryAfter(reasonAffinityUnavailable, 1).withInspected(inspected)
		outcome.rejection.affinity = &requestAff
		return outcome
	}
	return admissionOutcome{inspected: inspected, dispatch: &requestDispatch{
		snapshot:              snapshot,
		dialect:               selectedDialect,
		parsed:                parsed,
		metadata:              metadata,
		model:                 model,
		originalModel:         originalModel,
		streamMode:            streamMode,
		query:                 query,
		allowedCredentialRefs: allowedCredentialRefs,
		affinity:              requestAff,
		quotaAdmission:        quotaAdmission,
	}}
}
