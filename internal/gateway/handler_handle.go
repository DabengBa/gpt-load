package gateway

import (
	"github.com/gin-gonic/gin"
	"github.com/sirupsen/logrus"

	"gpt-load/internal/platform/utils"
	"gpt-load/internal/scheduler"
)

func (handler *Handler) Handle(ginContext *gin.Context) {
	requestContext, ok := dataPlaneRequestContextFrom(ginContext)
	if !ok ||
		!requestContext.authenticated ||
		requestContext.snapshot == nil {
		handler.dataPlaneRouteNotFound(ginContext)
		return
	}
	if requestContext.locallyRejected {
		handler.dataPlaneRouteNotFound(ginContext)
		return
	}
	if websocketIntent(ginContext.Request) {
		handler.handleWebsocket(ginContext, requestContext)
		return
	}
	requestStarted := requestContext.requestStarted
	snapshot := requestContext.snapshot
	accessKey := requestContext.accessKey
	selectedRoute := requestContext.selectedRoute

	requestID := handler.requestIDForTelemetry(ginContext)
	if capture := captureFromContext(ginContext); capture != nil {
		capture.updateMetadata(CaptureSessionMetadata{
			RequestID:   requestID,
			AccessKeyID: accessKey.ID,
			Protocol:    string(selectedRoute.Protocol),
		})
	}

	var recorder *requestRecorder
	var dispatch *requestDispatch
	if selectedRoute.Kind == endpointForward {
		recorder = newRequestRecorder(
			handler.requestLogSink,
			requestID,
			requestStarted,
			accessKey.ID,
			selectedRoute.Protocol,
			handler.requestNow,
		)
		defer handler.completeRequestRecording(ginContext, recorder, &dispatch, accessKey.ID)
	}

	outcome := handler.admitRequest(ginContext.Request.Context(), admissionInput{
		request:   ginContext.Request,
		route:     selectedRoute,
		snapshot:  snapshot,
		accessKey: accessKey,
		recorder:  recorder,
	})
	if outcome.inspected != nil {
		if capture := captureFromContext(ginContext); capture != nil {
			capture.updateMetadata(CaptureSessionMetadata{
				Operation: string(outcome.inspected.Operation),
			})
		}
	}
	if outcome.cancelled {
		return
	}
	if outcome.rejection != nil {
		handler.completeAdmissionRejection(ginContext, recorder, outcome.rejection)
		return
	}
	dispatch = outcome.dispatch
	if dispatch.modelsOnly {
		handler.writeVisibleModelList(ginContext, snapshot, accessKey, selectedRoute.Protocol)
		return
	}
	recorder.observeDispatch(dispatch)
	iterator := scheduler.NewRecovering(snapshot, handler.registry, dispatch.query, handler.newRandom(), handler.manager, handler.now())
	handler.executeAttempts(
		ginContext,
		iterator,
		retryAttemptLimit(snapshot.Settings.RetryCount),
		snapshot.Settings.FirstProviderAttempts,
		dispatch,
		recorder,
	)
}

func (handler *Handler) requestIDForTelemetry(ginContext *gin.Context) string {
	requestID, err := handler.newRequestID()
	if err != nil {
		utils.LogPlaneBestEffort(
			logrus.StandardLogger(),
			logrus.WarnLevel,
			utils.LogPlaneData,
			logrus.Fields{"error": err},
			"Request telemetry disabled",
		)
		requestID = ""
	} else {
		ginContext.Writer.Header().Set(requestIDHeader, requestID)
	}
	return requestID
}

func (handler *Handler) completeRequestRecording(ginContext *gin.Context, recorder *requestRecorder, dispatch **requestDispatch, accessKeyID uint) {
	recorder.completeMissingOutcome(ginContext.Writer.Written(), ginContext.Writer.Status())
	if *dispatch != nil && (*dispatch).quotaAdmission != nil && (*dispatch).quotaAdmission.admitted && handler.accessQuota != nil {
		completion := handler.accessQuota.Complete((*dispatch).quotaAdmission.ticket, recorder.estimatedCostNanoUSD())
		handler.logAccessQuotaCompletionFault(accessKeyID, completion)
	}
	recorder.emit()
}
